"""Arm 1: Fixed-BOM Analytical Optimization Baseline.

Locks all catalog SKUs to a deterministic anchor BOM (using a PRC COTS anchor
when an Allied-only NDAA shock is active, or ``schema.baseline_vector()``
otherwise, with an optional one-time naive nearest-feasible resnap if any
locked SKU is blocked), optimizes ONLY geometry + integer topology variables on
Tier L, and verifies the top diverse Tier-L designs on Tier H1 up to budget.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import math
import multiprocessing
import time
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np
from scipy.stats.qmc import Sobol

from veriaero.contracts.credibility import CredibilityEvidenceCard
from veriaero.contracts.schema import DesignIR, DisciplineOracle, ProblemSchema, VariableKind
from veriaero.contracts.types import BudgetLedger, EvalResult, OracleTier, SolverStatus
from veriaero.stage_b.turbo import (
    ArchiveRecord,
    StageBResult,
    _eval_h1_worker,
    _init_h1_worker,
    compute_schema_hypervolume,
    design_snap_key,
    extract_pareto_indices,
)

DEFAULT_PRC_ANCHOR_SKUS: dict[str, str] = {
    "cell": "CELL_PRC_EVE_40PL",
    "lift_motor": "MOTOR_LIFT_PRC_TMOTOR_MN6007II_160KV",
    "esc": "ESC_PRC_HOBBYWING_XROTOR_80HV",
    "cruise_motor": "MOTOR_CRUISE_PRC_TMOTOR_MN5008",
}


def resolve_arm1_locked_skus(
    schema: ProblemSchema,
    allowed_origins: set[str] | None = None,
    excluded_skus: set[str] | None = None,
    prc_anchor_skus: Mapping[str, str] | None = None,
    allow_one_time_resnap: bool = True,
) -> tuple[dict[str, str], np.ndarray]:
    """Choose the fixed-BOM SKU dict and starting vector for Arm 1."""
    use_prc_anchor = allowed_origins is not None and "PRC" not in allowed_origins
    base_vec = schema.baseline_vector().copy()

    if use_prc_anchor:
        anchor_map = dict(prc_anchor_skus or DEFAULT_PRC_ANCHOR_SKUS)
        # Seed continuous catalog specs from PRC SKUs if present in schema catalog
        for v in schema.variables:
            if (
                v.kind == VariableKind.CATALOG_FEATURE
                and v.catalog_category in anchor_map
            ):
                sid = anchor_map[v.catalog_category]
                if sid in schema.catalog.items:
                    field = v.catalog_field or v.name
                    sku = schema.catalog.get(sid)
                    if field in sku.specs:
                        base_vec[v.index] = float(
                            np.clip(sku.specs[field], v.lower, v.upper)
                        )
    else:
        base_ir = schema.snap_design(base_vec, design_id="arm1_baseline_ref")
        anchor_map = dict(base_ir.selected_skus)

    # Check if every anchor SKU is allowed & unexcluded; otherwise snap once if permitted
    all_valid = True
    for sid in anchor_map.values():
        if excluded_skus and sid in excluded_skus:
            all_valid = False
            break
        if sid in schema.catalog.items:
            origin = schema.catalog.get(sid).origin_tier
            if allowed_origins is not None and origin not in allowed_origins:
                all_valid = False
                break

    if all_valid:
        ir = schema.snap_design(
            base_vec,
            design_id="arm1_anchor",
            override_skus=anchor_map,
            allowed_origins=allowed_origins,
            excluded_skus=excluded_skus,
        )
        return dict(ir.selected_skus), np.asarray(ir.x_norm, dtype=np.float64)

    if not allow_one_time_resnap:
        ir = schema.snap_design(
            base_vec,
            design_id="arm1_anchor_locked_unfiltered",
            override_skus=anchor_map,
        )
        return dict(ir.selected_skus), np.asarray(ir.x_norm, dtype=np.float64)

    # One-time naive closest replacement keeping allowed SKUs locked
    partial_overrides = {
        cat: sid
        for cat, sid in anchor_map.items()
        if (not excluded_skus or sid not in excluded_skus)
        and (
            allowed_origins is None
            or (
                sid in schema.catalog.items
                and schema.catalog.get(sid).origin_tier in allowed_origins
            )
        )
    }
    ir = schema.snap_design(
        base_vec,
        design_id="arm1_one_time_resnap",
        allowed_origins=allowed_origins,
        excluded_skus=excluded_skus,
        override_skus=partial_overrides if partial_overrides else None,
        tie_break_policy="cost",
    )
    return dict(ir.selected_skus), np.asarray(ir.x_norm, dtype=np.float64)


def run_arm1_fixed_bom(
    schema: ProblemSchema,
    tier_l_oracle: DisciplineOracle,
    tier_h1_oracle: DisciplineOracle,
    scenario: Mapping[str, float] | None = None,
    total_h1_budget: int = 80,
    n_tier_l_trials: int = 480,
    allowed_origins: set[str] | None = None,
    excluded_skus: set[str] | None = None,
    prc_anchor_skus: Mapping[str, str] | None = None,
    allow_one_time_resnap: bool = True,
    workers: int = 1,
    h1_oracle_factory: Callable[[], DisciplineOracle] | None = None,
    seed: int = 42,
) -> StageBResult:
    """Execute Arm 1: freeze BOM, optimize geometry+topology on Tier L, verify H1."""
    t0 = time.perf_counter()
    scen = dict(schema.scenario_defaults)
    if scenario:
        scen.update({k: float(v) for k, v in scenario.items()})

    locked_skus, anchor_u = resolve_arm1_locked_skus(
        schema=schema,
        allowed_origins=allowed_origins,
        excluded_skus=excluded_skus,
        prc_anchor_skus=prc_anchor_skus,
        allow_one_time_resnap=allow_one_time_resnap,
    )

    free_indices = [
        v.index
        for v in schema.variables
        if (not v.is_derived) and v.kind != VariableKind.CATALOG_FEATURE
    ]
    rng = np.random.default_rng(int(seed))
    ledger_l = BudgetLedger()
    ledger_h1 = BudgetLedger()

    sobol = Sobol(d=max(1, len(free_indices)), scramble=True, seed=int(seed) + 11)
    m_pow = max(1, int(math.ceil(math.log2(max(2, int(n_tier_l_trials))))))
    u_free = sobol.random_base2(m=m_pow)[: int(n_tier_l_trials)]

    seen_keys: set[str] = set()
    tier_l_pool: list[tuple[DesignIR, EvalResult, float, bool]] = []

    for i in range(int(n_tier_l_trials) + 1):
        u_full = anchor_u.copy()
        if i > 0 and free_indices:
            for j, full_idx in enumerate(free_indices):
                u_full[full_idx] = float(u_free[i - 1, j])
        raw_x = schema.denormalize(u_full, unbiased_ints=(i > 0))
        if allow_one_time_resnap:
            ir = schema.snap_design(
                raw_x,
                design_id=f"arm1_{i:04d}",
                allowed_origins=allowed_origins,
                excluded_skus=excluded_skus,
                override_skus=locked_skus,
            )
        else:
            ir = schema.snap_design(
                raw_x,
                design_id=f"arm1_{i:04d}",
                override_skus=locked_skus,
            )
            # Re-verify compatibility under active allowed_origins/excluded_skus
            sku_objs = {cat: schema.catalog.get(sid) for cat, sid in ir.selected_skus.items()}
            ok, errs = schema.compatibility.check(
                selected_skus=sku_objs,
                params=ir.params,
                allowed_origins=allowed_origins,
            )
            if excluded_skus and any(sid in excluded_skus for sid in ir.selected_skus.values()):
                ok = False
                errs.append("Selected SKU excluded by shock mask")
            ir.metadata["compat_ok"] = ok
            ir.metadata["compat_errors"] = errs

        key = design_snap_key(ir)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        res_l = tier_l_oracle.evaluate(ir, scenario=scen, ledger=ledger_l)
        if res_l.status == SolverStatus.UNRESOLVED_NUMERICAL:
            continue
        m_safe = (
            float(res_l.m_safe)
            if res_l.m_safe is not None and math.isfinite(res_l.m_safe)
            else schema.compute_m_safe(res_l.constraints)
        )
        compat_ok = bool(ir.metadata.get("compat_ok", True))
        is_l_feas = res_l.status == SolverStatus.RESOLVED_PASS and compat_ok
        tier_l_pool.append((ir, res_l, m_safe, is_l_feas))

    # Select diverse top designs on Tier L for Tier H1 verification up to budget
    feas_l = [item for item in tier_l_pool if item[3]]
    infeas_l = sorted(
        [item for item in tier_l_pool if not item[3]],
        key=lambda x: x[2],
        reverse=True,
    )
    selected: list[tuple[DesignIR, EvalResult]] = []
    if feas_l:
        p_idx = extract_pareto_indices([x[1].objectives for x in feas_l], schema)
        p_set = set(p_idx)
        for i in p_idx:
            selected.append((feas_l[i][0], feas_l[i][1]))
        rest_feas = sorted(
            [feas_l[i] for i in range(len(feas_l)) if i not in p_set],
            key=lambda x: x[2] + rng.uniform(-1e-4, 1e-4),
            reverse=True,
        )
        for ir, res_l, _, _ in rest_feas:
            if len(selected) >= total_h1_budget:
                break
            selected.append((ir, res_l))

    for ir, res_l, _, _ in infeas_l:
        if len(selected) >= total_h1_budget:
            break
        selected.append((ir, res_l))
    selected = selected[: int(total_h1_budget)]

    archive: list[ArchiveRecord] = []
    use_pool = workers > 1 and h1_oracle_factory is not None
    if use_pool and len(selected) > 1:
        with ProcessPoolExecutor(
            max_workers=int(workers),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_h1_worker,
            initargs=(h1_oracle_factory,),
        ) as pool:
            evals = list(pool.map(_eval_h1_worker, [(ir, scen) for ir, _ in selected]))
    else:
        evals = []
        for ir, _ in selected:
            ts = time.perf_counter()
            r_h1 = tier_h1_oracle.evaluate(ir, scenario=scen, ledger=None)
            evals.append((r_h1, float(time.perf_counter() - ts)))

    for idx, ((ir, res_l), (res_h1, dt_s)) in enumerate(zip(selected, evals)):
        ledger_h1.debit(res_h1)
        is_res = res_h1.status != SolverStatus.UNRESOLVED_NUMERICAL
        compat_ok = bool(ir.metadata.get("compat_ok", True))
        is_feas = bool(res_h1.status == SolverStatus.RESOLVED_PASS and compat_ok)
        m_safe_h1 = (
            float(res_h1.m_safe)
            if (is_res and res_h1.m_safe is not None and math.isfinite(res_h1.m_safe))
            else (schema.compute_m_safe(res_h1.constraints) if is_res else float("-inf"))
        )
        archive.append(
            ArchiveRecord(
                eval_idx=idx,
                batch_idx=0,
                tr_id=-1,
                ir=ir,
                snap_key=design_snap_key(ir),
                res_l=res_l,
                res_h1=res_h1,
                h1_elapsed_s=dt_s,
                is_resolved=is_res,
                is_feasible=is_feas,
                m_safe_h1=m_safe_h1,
            )
        )

    feas_recs = [r for r in archive if r.is_feasible]
    p_idx = extract_pareto_indices([r.res_h1.objectives for r in feas_recs], schema)
    pareto_recs = [feas_recs[i] for i in p_idx]
    hv = compute_schema_hypervolume([r.res_h1.objectives for r in feas_recs], schema)

    cards = [
        CredibilityEvidenceCard.evaluate_placard(
            design_id=r.ir.design_id,
            oracle_statuses={OracleTier.L: r.res_l.status, OracleTier.H1: r.res_h1.status},
            local_mach=float(r.res_h1.diagnostics.get("local_mach", scen.get("cruise_mach", 0.08))),
            min_reynolds=float(r.res_h1.diagnostics.get("min_reynolds", 350_000.0)),
            k_max_tilde=float(r.res_h1.diagnostics.get("k_max_tilde", 0.0)),
            verified_tiers=(OracleTier.L, OracleTier.H1),
        )
        for r in pareto_recs
    ]
    return StageBResult(
        archive=archive,
        pareto_designs=[r.ir for r in pareto_recs],
        pareto_results=[r.res_h1 for r in pareto_recs],
        pareto_objectives=[dict(r.res_h1.objectives) for r in pareto_recs],
        hypervolume=hv,
        feasible_count=len(feas_recs),
        resolved_count=sum(1 for r in archive if r.is_resolved),
        unresolved_count=ledger_h1.unresolved_count(),
        ledger_h1=ledger_h1,
        ledger_l=ledger_l,
        credibility_cards=cards,
        gp_diagnostics={"mode": "arm1_fixed_bom", "locked_skus": locked_skus},
        wall_s=float(time.perf_counter() - t0),
        convergence_curve=[
            {
                "batch_idx": 0,
                "h1_calls": ledger_h1.total_calls(),
                "feasible_count": len(feas_recs),
                "unresolved_count": ledger_h1.unresolved_count(),
                "hypervolume": hv,
            }
        ],
    )
