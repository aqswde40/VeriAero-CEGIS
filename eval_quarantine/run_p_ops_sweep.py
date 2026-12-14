"""100-Scenario Operational Feasibility (P_ops) Sweep on C2-WSL2.

Evaluates 100 stratified operational scenarios (25 per family: nominal_full,
ndaa_allied, random_catalog_hole, combined_stress_eol_allied) across:
  - arm1_fixed_bom
  - arm2_stage_c_only
  - arm3b_corpus_ret
  - arm4_veriaero
reporting both Tier-L P_ops and live coupled Tier-H1 P_ops with Wilson 95% CIs,
tri-state H1 call accounting, per-family breakdown, incremental checkpointing,
and ``--resume`` support.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from eval_quarantine.scenarios import (  # noqa: E402
    ScenarioSpec,
    apply_scenario_spec,
    generate_100_p_ops_scenarios,
)
from veriaero.baselines.arm1_fixed_bom import resolve_arm1_locked_skus  # noqa: E402
from veriaero.baselines.arm3b_corpus_retrieval import retrieve_train_corpus_seeds  # noqa: E402
from veriaero.contracts.schema import DesignIR, ProblemSchema, VariableKind  # noqa: E402
from veriaero.contracts.types import EvalResult, HostProvenance, SolverStatus  # noqa: E402
from veriaero.physics.tier_h1_uav import TierH1UAVOracle  # noqa: E402
from veriaero.physics.tier_l_uav import TierLUAVOracle  # noqa: E402
from veriaero.stage_b.turbo import design_snap_key, extract_pareto_indices  # noqa: E402
from veriaero.stage_c.sampler import StageCSampler  # noqa: E402
from scipy.stats.qmc import Sobol  # noqa: E402

POPS_ARM_IDS: tuple[str, ...] = (
    "arm1_fixed_bom",
    "arm2_stage_c_only",
    "arm3b_corpus_ret",
    "arm4_veriaero",
)

_WORKER_SCHEMA_CACHE: dict[str, TierH1UAVOracle] = {}
_WORKER_XFOIL_THREADS = 2


def _init_pops_h1_worker(xfoil_workers: int) -> None:
    global _WORKER_XFOIL_THREADS
    _WORKER_XFOIL_THREADS = max(1, int(xfoil_workers))


def _eval_pops_h1_task(
    task: tuple[str, str, DesignIR, dict[str, float]],
) -> EvalResult:
    schema_key, schema_json, ir, scen = task
    oracle = _WORKER_SCHEMA_CACHE.get(schema_key)
    if oracle is None:
        if len(_WORKER_SCHEMA_CACHE) >= 8:
            _WORKER_SCHEMA_CACHE.clear()
        s_obj = ProblemSchema.model_validate_json(schema_json)
        oracle = TierH1UAVOracle(schema=s_obj, xfoil_workers=_WORKER_XFOIL_THREADS)
        _WORKER_SCHEMA_CACHE[schema_key] = oracle
    return oracle.evaluate(ir, scenario=scen, ledger=None)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(path)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def wilson_ci95(k: int, n: int) -> list[float]:
    """Exact Wilson score 95% confidence interval for binomial proportion k / n."""
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = float(k) / float(n)
    denom = 1.0 + (z * z) / float(n)
    center = (p + (z * z) / (2.0 * float(n))) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * float(n))) / float(n))) / denom
    return [float(max(0.0, center - half)), float(min(1.0, center + half))]


def _select_top_k_for_h1(
    schema: ProblemSchema,
    pool: Sequence[tuple[DesignIR, EvalResult, float, bool]],
    top_k: int,
) -> list[tuple[DesignIR, EvalResult, float, bool]]:
    """Select up to ``top_k`` diverse designs (Pareto Tier-L feasible first, then best m_safe)."""
    seen: set[str] = set()
    dedup: list[tuple[DesignIR, EvalResult, float, bool]] = []
    for item in pool:
        key = design_snap_key(item[0])
        if key not in seen:
            seen.add(key)
            dedup.append(item)

    feas = [it for it in dedup if it[3]]
    infeas = sorted([it for it in dedup if not it[3]], key=lambda x: x[2], reverse=True)

    selected: list[tuple[DesignIR, EvalResult, float, bool]] = []
    if feas:
        p_idx = extract_pareto_indices([x[1].objectives for x in feas], schema)
        p_set = set(p_idx)
        p_items = sorted([feas[i] for i in p_idx], key=lambda x: x[2], reverse=True)
        for it in p_items:
            if len(selected) >= top_k:
                break
            selected.append(it)
        rest_feas = sorted(
            [feas[i] for i in range(len(feas)) if i not in p_set],
            key=lambda x: x[2],
            reverse=True,
        )
        for it in rest_feas:
            if len(selected) >= top_k:
                break
            selected.append(it)

    for it in infeas:
        if len(selected) >= top_k:
            break
        selected.append(it)
    return selected[:top_k]


def _eval_tier_l_pool(
    schema: ProblemSchema,
    tier_l: TierLUAVOracle,
    designs: Sequence[DesignIR],
    scen: dict[str, float],
) -> tuple[list[tuple[DesignIR, EvalResult, float, bool]], float, float]:
    pool: list[tuple[DesignIR, EvalResult, float, bool]] = []
    n_pass = 0
    n_compat = 0
    for ir in designs:
        compat_ok = bool(ir.metadata.get("compat_ok", True))
        if compat_ok:
            n_compat += 1
        res_l = tier_l.evaluate(ir, scenario=scen, ledger=None)
        if res_l.status == SolverStatus.UNRESOLVED_NUMERICAL:
            continue
        m_safe = (
            float(res_l.m_safe)
            if res_l.m_safe is not None and math.isfinite(res_l.m_safe)
            else schema.compute_m_safe(res_l.constraints)
        )
        is_feas = bool(res_l.status == SolverStatus.RESOLVED_PASS and compat_ok)
        if is_feas:
            n_pass += 1
        pool.append((ir, res_l, m_safe, is_feas))
    n_tot = max(len(designs), 1)
    return pool, float(n_pass / n_tot), float(n_compat / n_tot)


def _run_arm1_candidates(
    schema: ProblemSchema,
    tier_l: TierLUAVOracle,
    scen: dict[str, float],
    allowed_org: set[str] | None,
    excl_skus: set[str] | None,
    n_trials: int,
    seed: int,
) -> tuple[list[tuple[DesignIR, EvalResult, float, bool]], float, float]:
    locked_skus, anchor_u = resolve_arm1_locked_skus(
        schema=schema,
        allowed_origins=allowed_org,
        excluded_skus=excl_skus,
        allow_one_time_resnap=True,
    )
    free_indices = [
        v.index
        for v in schema.variables
        if (not v.is_derived) and v.kind != VariableKind.CATALOG_FEATURE
    ]
    sobol = Sobol(d=max(1, len(free_indices)), scramble=True, seed=int(seed) + 11)
    m_pow = max(1, int(math.ceil(math.log2(max(2, int(n_trials))))))
    u_free = sobol.random_base2(m=m_pow)[: int(n_trials)]

    designs: list[DesignIR] = []
    seen: set[str] = set()
    for i in range(int(n_trials) + 1):
        u_full = anchor_u.copy()
        if i > 0 and free_indices:
            for j, full_idx in enumerate(free_indices):
                u_full[full_idx] = float(u_free[i - 1, j])
        raw_x = schema.denormalize(u_full, unbiased_ints=(i > 0))
        ir = schema.snap_design(
            raw_x,
            design_id=f"pops_arm1_{i:04d}",
            allowed_origins=allowed_org,
            excluded_skus=excl_skus,
            override_skus=locked_skus,
        )
        k = design_snap_key(ir)
        if k in seen:
            continue
        seen.add(k)
        designs.append(ir)

    return _eval_tier_l_pool(schema, tier_l, designs, scen)


def _run_arm4_local_tr_refine(
    schema: ProblemSchema,
    tier_l: TierLUAVOracle,
    scen: dict[str, float],
    seed_pool: Sequence[tuple[DesignIR, EvalResult, float, bool]],
    allowed_org: set[str] | None,
    excl_skus: set[str] | None,
    n_local_trials: int,
    seed: int,
) -> list[tuple[DesignIR, EvalResult, float, bool]]:
    """Fast domain-agnostic local trust-region refinement around top Stage C seeds."""
    if not seed_pool or n_local_trials <= 0:
        return list(seed_pool)

    rng = np.random.default_rng(int(seed) + 77)
    active_idx = schema.active_variable_indices()
    tie_policies = ("cost", "headroom", "mass", "sku_id")

    ranked = sorted(seed_pool, key=lambda x: x[2], reverse=True)
    centers = [np.asarray(it[0].x_norm, dtype=np.float64) for it in ranked[:4]]
    seen = {design_snap_key(it[0]) for it in seed_pool}

    extra_designs: list[DesignIR] = []
    radius = 0.22
    for j in range(int(n_local_trials)):
        c_norm = centers[j % len(centers)].copy()
        delta = rng.uniform(-radius, radius, size=len(active_idx))
        for a_pos, full_idx in enumerate(active_idx):
            c_norm[full_idx] = float(np.clip(c_norm[full_idx] + delta[a_pos], 0.0, 1.0))
        raw_x = schema.denormalize(c_norm, unbiased_ints=False)
        ir = schema.snap_design(
            raw_x,
            design_id=f"pops_arm4_tr_{j:04d}",
            allowed_origins=allowed_org,
            excluded_skus=excl_skus,
            tie_break_policy=tie_policies[j % len(tie_policies)],
        )
        key = design_snap_key(ir)
        if key in seen:
            continue
        seen.add(key)
        extra_designs.append(ir)

    extra_pool, _, _ = _eval_tier_l_pool(schema, tier_l, extra_designs, scen)
    return list(seed_pool) + extra_pool


def _evaluate_h1_batch(
    pool_exec: ProcessPoolExecutor | None,
    fallback_h1: TierH1UAVOracle | None,
    schema_key: str,
    schema_json: str,
    selected: Sequence[tuple[DesignIR, EvalResult, float, bool]],
    scen: dict[str, float],
    allowed_org: set[str] | None,
    excl_skus: set[str] | None,
) -> list[tuple[DesignIR, EvalResult]]:
    if not selected:
        return []
    irs = [it[0] for it in selected]
    if pool_exec is not None and len(irs) > 1:
        tasks = [(schema_key, schema_json, ir, scen) for ir in irs]
        h1_results = list(pool_exec.map(_eval_pops_h1_task, tasks))
    else:
        assert fallback_h1 is not None
        h1_results = [fallback_h1.evaluate(ir, scenario=scen, ledger=None) for ir in irs]

    # Ensure active origin/exclusion compatibility is respected identically to Stage B
    out: list[tuple[DesignIR, EvalResult]] = []
    for ir, res_h1 in zip(irs, h1_results):
        if excl_skus and any(sid in excl_skus for sid in ir.selected_skus.values()):
            ir.metadata["compat_ok"] = False
        out.append((ir, res_h1))
    return out


def _aggregate_summary(
    per_scenario: Sequence[dict[str, Any]],
    specs: Sequence[ScenarioSpec],
) -> tuple[dict[str, Any], dict[str, Any]]:
    summary_by_arm: dict[str, Any] = {}
    for arm_id in POPS_ARM_IDS:
        n_scen = len(per_scenario)
        l_pass = sum(1 for row in per_scenario if row["arms"][arm_id]["tier_l_feasible_any"])
        h1_pass = sum(1 for row in per_scenario if row["arms"][arm_id]["tier_h1_feasible_any"])
        zs_rates = [float(row["arms"][arm_id]["zero_shot_tier_l_rate"]) for row in per_scenario]
        comp_rates = [float(row["arms"][arm_id]["compat_ok_rate"]) for row in per_scenario]
        wall_ms_list = [float(row["arms"][arm_id]["wall_ms"]) for row in per_scenario]

        h1_total = 0
        h1_res_pass = 0
        h1_res_viol = 0
        h1_unres = 0
        for row in per_scenario:
            for st in row["arms"][arm_id]["tier_h1_statuses"]:
                h1_total += 1
                if st == SolverStatus.RESOLVED_PASS.value:
                    h1_res_pass += 1
                elif st == SolverStatus.RESOLVED_VIOLATION.value:
                    h1_res_viol += 1
                else:
                    h1_unres += 1

        summary_by_arm[arm_id] = {
            "p_ops_tier_l": float(l_pass / max(n_scen, 1)),
            "p_ops_tier_l_ci95": wilson_ci95(l_pass, n_scen),
            "p_ops_tier_h1": float(h1_pass / max(n_scen, 1)),
            "p_ops_tier_h1_ci95": wilson_ci95(h1_pass, n_scen),
            "mean_zero_shot_tier_l_rate": float(np.mean(zs_rates)) if zs_rates else 0.0,
            "mean_compat_ok_rate": float(np.mean(comp_rates)) if comp_rates else 0.0,
            "h1_total_calls": int(h1_total),
            "h1_resolved_pass": int(h1_res_pass),
            "h1_resolved_violation": int(h1_res_viol),
            "h1_unresolved_numerical": int(h1_unres),
            "median_wall_ms": float(np.median(wall_ms_list)) if wall_ms_list else 0.0,
        }

    families = sorted({s.family for s in specs})
    by_family: dict[str, Any] = {}
    for fam in families:
        fam_rows = [row for row in per_scenario if row["family"] == fam]
        n_fam = len(fam_rows)
        by_family[fam] = {}
        for arm_id in POPS_ARM_IDS:
            l_ok = sum(1 for r in fam_rows if r["arms"][arm_id]["tier_l_feasible_any"])
            h1_ok = sum(1 for r in fam_rows if r["arms"][arm_id]["tier_h1_feasible_any"])
            by_family[fam][arm_id] = {
                "n": int(n_fam),
                "p_ops_tier_l": float(l_ok / max(n_fam, 1)),
                "p_ops_tier_h1": float(h1_ok / max(n_fam, 1)),
            }

    return summary_by_arm, by_family


def run_p_ops_sweep(args: argparse.Namespace) -> dict[str, Any]:
    t_all = time.perf_counter()
    base_schema = ProblemSchema.from_json_file(REPO_ROOT / "configs" / "uav25kg_schema.json")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sampler = StageCSampler.from_checkpoint(args.ckpt, device=device)
    _ = sampler.sample_designs(
        schema=base_schema,
        scenario=base_schema.scenario_defaults,
        n_samples=16,
        seed=0,
    )
    corpus_df = pd.read_parquet(args.corpus)
    specs = generate_100_p_ops_scenarios(base_schema, seed=int(args.seed))[: int(args.n_scenarios)]
    provenance = HostProvenance.capture(worker_count=args.workers)
    ckpt_sha256 = _sha256_file(args.ckpt)

    print(
        f"[P_ops Sweep] host={provenance.host_id} | git={provenance.git_commit} "
        f"| n_scenarios={len(specs)} | samples={args.n_samples_per_scenario} "
        f"| top_k_h1={args.top_k_h1_verify} | workers={args.workers}x{args.xfoil_workers}",
        flush=True,
    )

    completed_by_id: dict[str, dict[str, Any]] = {}
    prior_wall_s = 0.0
    if args.resume and args.out_json.is_file():
        prev = json.loads(args.out_json.read_text(encoding="utf-8"))
        for row in prev.get("per_scenario", []):
            completed_by_id[row["scenario_id"]] = row
        prior_wall_s = float(prev.get("config", {}).get("total_wall_s", 0.0))
        print(f"[Resume] Loaded {len(completed_by_id)} completed scenarios from {args.out_json}", flush=True)

    schema_cache: dict[str, tuple[str, str]] = {}

    def _schema_wire(s_obj: ProblemSchema, spec: ScenarioSpec) -> tuple[str, str]:
        sig = f"{spec.eol_dcir_mult:.4f}|{spec.eol_cap_mult:.4f}"
        if sig not in schema_cache:
            schema_cache[sig] = (sig, s_obj.model_dump_json())
        return schema_cache[sig]

    pool_exec: ProcessPoolExecutor | None = None
    if int(args.workers) > 1:
        pool_exec = ProcessPoolExecutor(
            max_workers=int(args.workers),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_pops_h1_worker,
            initargs=(int(args.xfoil_workers),),
        )

    try:
        for idx, spec in enumerate(specs):
            if args.resume and spec.scenario_id in completed_by_id:
                continue

            s_schema, scen, allowed_org, excl_skus = apply_scenario_spec(base_schema, spec)
            schema_key, schema_json = _schema_wire(s_schema, spec)
            tl = TierLUAVOracle(schema=s_schema)
            fallback_h1 = (
                TierH1UAVOracle(schema=s_schema, xfoil_workers=args.xfoil_workers)
                if pool_exec is None
                else None
            )

            arms_out: dict[str, Any] = {}

            # Arm 1: Fixed BOM
            t0 = time.perf_counter()
            pool_1, zs_1, comp_1 = _run_arm1_candidates(
                s_schema,
                tl,
                scen,
                allowed_org,
                excl_skus,
                n_trials=int(args.n_tier_l_trials_arm1),
                seed=int(args.seed) + idx * 17,
            )
            sel_1 = _select_top_k_for_h1(s_schema, pool_1, int(args.top_k_h1_verify))
            h1_1 = _evaluate_h1_batch(
                pool_exec, fallback_h1, schema_key, schema_json, sel_1, scen, allowed_org, excl_skus
            )
            wall_1_ms = (time.perf_counter() - t0) * 1000.0
            arms_out["arm1_fixed_bom"] = _summarize_scenario_arm(
                s_schema, pool_1, h1_1, zs_1, comp_1, wall_1_ms
            )

            # Arm 2: Stage C Only (zero-shot n=50)
            t0 = time.perf_counter()
            designs_2, tel_2 = sampler.sample_designs(
                schema=s_schema,
                scenario=scen,
                n_samples=int(args.n_samples_per_scenario),
                allowed_origins=allowed_org,
                excluded_skus=excl_skus,
                rotate_tie_policies=True,
                seed=int(args.seed) + 1000 + idx,
                design_prefix=f"pops_{idx:03d}_arm2",
            )
            pool_2, zs_2, comp_2 = _eval_tier_l_pool(s_schema, tl, designs_2, scen)
            sel_2 = _select_top_k_for_h1(s_schema, pool_2, int(args.top_k_h1_verify))
            h1_2 = _evaluate_h1_batch(
                pool_exec, fallback_h1, schema_key, schema_json, sel_2, scen, allowed_org, excl_skus
            )
            wall_2_ms = (time.perf_counter() - t0) * 1000.0
            arms_out["arm2_stage_c_only"] = _summarize_scenario_arm(
                s_schema, pool_2, h1_2, zs_2, float(tel_2.get("compat_ok_rate", comp_2)), wall_2_ms
            )

            # Arm 3b: Corpus Retrieval (train split only)
            t0 = time.perf_counter()
            seeds_3b = retrieve_train_corpus_seeds(
                schema=s_schema,
                corpus_df=corpus_df,
                scenario=scen,
                mission_bounds=sampler.mission_bounds,
                top_k=int(args.n_samples_per_scenario),
                allowed_origins=allowed_org,
                excluded_skus=excl_skus,
            )
            pool_3b, zs_3b, comp_3b = _eval_tier_l_pool(s_schema, tl, seeds_3b, scen)
            sel_3b = _select_top_k_for_h1(s_schema, pool_3b, int(args.top_k_h1_verify))
            h1_3b = _evaluate_h1_batch(
                pool_exec, fallback_h1, schema_key, schema_json, sel_3b, scen, allowed_org, excl_skus
            )
            wall_3b_ms = (time.perf_counter() - t0) * 1000.0
            arms_out["arm3b_corpus_ret"] = _summarize_scenario_arm(
                s_schema, pool_3b, h1_3b, zs_3b, comp_3b, wall_3b_ms
            )

            # Arm 4: Stage C CEGIS + local Tier-L trust-region refinement + top-3 H1 verify
            t0 = time.perf_counter()
            designs_4, tel_4 = sampler.sample_designs(
                schema=s_schema,
                scenario=scen,
                n_samples=int(args.n_samples_per_scenario),
                allowed_origins=allowed_org,
                excluded_skus=excl_skus,
                rotate_tie_policies=True,
                seed=int(args.seed) + 2000 + idx,
                design_prefix=f"pops_{idx:03d}_arm4",
            )
            pool_4_init, zs_4, comp_4 = _eval_tier_l_pool(s_schema, tl, designs_4, scen)
            pool_4 = _run_arm4_local_tr_refine(
                s_schema,
                tl,
                scen,
                pool_4_init,
                allowed_org,
                excl_skus,
                n_local_trials=int(args.n_local_refine_arm4),
                seed=int(args.seed) + 3000 + idx,
            )
            sel_4 = _select_top_k_for_h1(s_schema, pool_4, int(args.top_k_h1_verify))
            h1_4 = _evaluate_h1_batch(
                pool_exec, fallback_h1, schema_key, schema_json, sel_4, scen, allowed_org, excl_skus
            )
            wall_4_ms = (time.perf_counter() - t0) * 1000.0
            arms_out["arm4_veriaero"] = _summarize_scenario_arm(
                s_schema, pool_4, h1_4, zs_4, float(tel_4.get("compat_ok_rate", comp_4)), wall_4_ms
            )

            completed_by_id[spec.scenario_id] = {
                "scenario_id": spec.scenario_id,
                "family": spec.family,
                "arms": arms_out,
            }

            if (idx + 1) % 5 == 0 or (idx + 1) == len(specs):
                ordered_rows = [
                    completed_by_id[s.scenario_id]
                    for s in specs
                    if s.scenario_id in completed_by_id
                ]
                done_specs = [s for s in specs if s.scenario_id in completed_by_id]
                summary_by_arm, by_family = _aggregate_summary(ordered_rows, done_specs)
                payload = _build_payload(
                    args,
                    provenance,
                    ckpt_sha256,
                    prior_wall_s + (time.perf_counter() - t_all),
                    summary_by_arm,
                    by_family,
                    ordered_rows,
                    len(specs),
                )
                _atomic_write_json(args.out_json, payload)
                a4 = summary_by_arm["arm4_veriaero"]
                a2 = summary_by_arm["arm2_stage_c_only"]
                a1 = summary_by_arm["arm1_fixed_bom"]
                print(
                    f"  [{len(ordered_rows):3d}/{len(specs)}] "
                    f"P_ops(H1): Arm1={100*a1['p_ops_tier_h1']:.1f}% | "
                    f"Arm2={100*a2['p_ops_tier_h1']:.1f}% | "
                    f"Arm4={100*a4['p_ops_tier_h1']:.1f}%",
                    flush=True,
                )
    finally:
        if pool_exec is not None:
            pool_exec.shutdown(wait=True)

    ordered_rows = [completed_by_id[s.scenario_id] for s in specs if s.scenario_id in completed_by_id]
    summary_by_arm, by_family = _aggregate_summary(ordered_rows, specs)
    payload = _build_payload(
        args,
        provenance,
        ckpt_sha256,
        prior_wall_s + (time.perf_counter() - t_all),
        summary_by_arm,
        by_family,
        ordered_rows,
        len(specs),
    )
    _atomic_write_json(args.out_json, payload)
    print(f"[DONE] Saved P_ops sweep to {args.out_json} in {payload['config']['total_wall_s']:.1f}s", flush=True)
    return payload


def _summarize_scenario_arm(
    schema: ProblemSchema,
    pool_l: Sequence[tuple[DesignIR, EvalResult, float, bool]],
    h1_evals: Sequence[tuple[DesignIR, EvalResult]],
    zs_rate: float,
    compat_rate: float,
    wall_ms: float,
) -> dict[str, Any]:
    tier_l_any = any(it[3] for it in pool_l)
    best_m_l = max((it[2] for it in pool_l), default=None)

    h1_statuses: list[str] = []
    h1_any = False
    h1_m_safes: list[float] = []
    for ir, res_h1 in h1_evals:
        h1_statuses.append(res_h1.status.value)
        compat_ok = bool(ir.metadata.get("compat_ok", True))
        if res_h1.status == SolverStatus.RESOLVED_PASS and compat_ok:
            h1_any = True
        if res_h1.status != SolverStatus.UNRESOLVED_NUMERICAL:
            m_val = (
                float(res_h1.m_safe)
                if res_h1.m_safe is not None and math.isfinite(res_h1.m_safe)
                else schema.compute_m_safe(res_h1.constraints)
            )
            h1_m_safes.append(m_val)

    return {
        "tier_l_feasible_any": bool(tier_l_any),
        "tier_h1_feasible_any": bool(h1_any),
        "tier_h1_statuses": h1_statuses,
        "best_m_safe_l": float(best_m_l) if best_m_l is not None else None,
        "best_m_safe_h1": float(max(h1_m_safes)) if h1_m_safes else None,
        "zero_shot_tier_l_rate": float(zs_rate),
        "compat_ok_rate": float(compat_rate),
        "wall_ms": float(wall_ms),
    }


def _build_payload(
    args: argparse.Namespace,
    provenance: HostProvenance,
    ckpt_sha256: str,
    total_wall_s: float,
    summary_by_arm: dict[str, Any],
    by_family: dict[str, Any],
    per_scenario: list[dict[str, Any]],
    n_scenarios: int,
) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "host_provenance": provenance.model_dump(),
        "config": {
            "n_scenarios": int(n_scenarios),
            "n_samples_per_scenario": int(args.n_samples_per_scenario),
            "n_tier_l_trials_arm1": int(args.n_tier_l_trials_arm1),
            "n_local_refine_arm4": int(args.n_local_refine_arm4),
            "top_k_h1_verify": int(args.top_k_h1_verify),
            "workers": int(args.workers),
            "xfoil_workers": int(args.xfoil_workers),
            "seed": int(args.seed),
            "stage_c_checkpoint": _rel_path(args.ckpt),
            "stage_c_checkpoint_sha256": ckpt_sha256,
            "total_wall_s": float(total_wall_s),
        },
        "summary_by_arm": summary_by_arm,
        "by_family": by_family,
        "per_scenario": per_scenario,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 100-scenario P_ops operational sweep on C2-WSL2.")
    parser.add_argument("--n-scenarios", type=int, default=100)
    parser.add_argument("--n-samples-per-scenario", type=int, default=50)
    parser.add_argument("--n-tier-l-trials-arm1", type=int, default=200)
    parser.add_argument("--n-local-refine-arm4", type=int, default=100)
    parser.add_argument("--top-k-h1-verify", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--xfoil-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=202612)
    parser.add_argument("--ckpt", type=Path, default=REPO_ROOT / "outputs" / "stage_c" / "stage_c_v32_cegis.pt")
    parser.add_argument("--corpus", type=Path, default=REPO_ROOT / "outputs" / "stage0" / "stage0_corpus.parquet")
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "eval_quarantine" / "results" / "p_ops_100.json")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run_p_ops_sweep(args)


if __name__ == "__main__":
    main()
