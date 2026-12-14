"""Arm 2: Stage C Generative Only (Zero-Shot + Tier-L Screening + H1 Verify).

Draws a burst of Stage C conditional flow designs, screens/ranks them with
``tier_l_oracle`` on diversity + Pareto optimality + safety margin, and spends
the entire H1 budget directly verifying the top Tier-L candidates with NO BO loop.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import math
import multiprocessing
import time
from typing import Any, Callable, Mapping

from veriaero.contracts.credibility import CredibilityEvidenceCard
from veriaero.contracts.schema import DesignIR, DisciplineOracle, ProblemSchema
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


def run_arm2_stage_c_only(
    schema: ProblemSchema,
    stage_c_sampler: Any,
    tier_l_oracle: DisciplineOracle,
    tier_h1_oracle: DisciplineOracle,
    scenario: Mapping[str, float] | None = None,
    total_h1_budget: int = 80,
    n_stage_c_samples: int = 200,
    allowed_origins: set[str] | None = None,
    excluded_skus: set[str] | None = None,
    workers: int = 1,
    h1_oracle_factory: Callable[[], DisciplineOracle] | None = None,
    seed: int = 42,
) -> StageBResult:
    """Execute Arm 2: zero-shot Stage C sampling verified against Tier H1."""
    t0 = time.perf_counter()
    scen = dict(schema.scenario_defaults)
    if scenario:
        scen.update({k: float(v) for k, v in scenario.items()})

    ledger_l = BudgetLedger()
    ledger_h1 = BudgetLedger()

    n_gen = max(int(n_stage_c_samples), int(total_h1_budget))
    designs, sample_stats = stage_c_sampler.sample_designs(
        schema=schema,
        scenario=scen,
        n_samples=n_gen,
        allowed_origins=allowed_origins,
        excluded_skus=excluded_skus,
        rotate_tie_policies=True,
        seed=int(seed),
        design_prefix="arm2_c",
    )

    seen_keys: set[str] = set()
    feas_l: list[tuple[DesignIR, EvalResult, float]] = []
    infeas_l: list[tuple[DesignIR, EvalResult, float]] = []

    for ir in designs:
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
        if res_l.status == SolverStatus.RESOLVED_PASS and compat_ok:
            feas_l.append((ir, res_l, m_safe))
        else:
            infeas_l.append((ir, res_l, m_safe))

    selected: list[tuple[DesignIR, EvalResult]] = []
    if feas_l:
        p_idx = extract_pareto_indices([x[1].objectives for x in feas_l], schema)
        p_set = set(p_idx)
        for i in p_idx:
            if len(selected) < total_h1_budget:
                selected.append((feas_l[i][0], feas_l[i][1]))
        rest = sorted(
            [feas_l[i] for i in range(len(feas_l)) if i not in p_set],
            key=lambda x: x[2],
            reverse=True,
        )
        for ir, res_l, _ in rest:
            if len(selected) >= total_h1_budget:
                break
            selected.append((ir, res_l))

    infeas_l.sort(key=lambda x: x[2], reverse=True)
    for ir, res_l, _ in infeas_l:
        if len(selected) >= total_h1_budget:
            break
        selected.append((ir, res_l))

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
        gp_diagnostics={"mode": "arm2_stage_c_only", "sample_stats": sample_stats},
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
