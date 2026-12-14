"""Confirmatory 5-Arm Ablation Harness across the 12 Held-Out Quarantine Scenarios.

Executes Arms 1, 2, 3a, 3b, 4 at matched Tier-H1 evaluation budget (default 100)
on C2-WSL2 with HostProvenance capture, Stage C checkpoint SHA-256 stamping,
real Stage 0 train H1 anchor proximity K_max_tilde, compact JSON summaries,
incremental per-scenario atomic flushes, and ``--resume`` support.
"""

from __future__ import annotations

import argparse
from collections import Counter
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from eval_quarantine.scenarios import (  # noqa: E402
    HELD_OUT_12_SCENARIOS,
    ScenarioSpec,
    apply_scenario_spec,
)
from veriaero.baselines import (  # noqa: E402
    run_arm1_fixed_bom,
    run_arm2_stage_c_only,
    run_arm3a_cold_turbo,
    run_arm3b_corpus_retrieval,
)
from veriaero.contracts.credibility import boltzmann_softmax_proximity  # noqa: E402
from veriaero.contracts.schema import DesignIR, ProblemSchema  # noqa: E402
from veriaero.contracts.types import EvalResult, HostProvenance, SolverStatus  # noqa: E402
from veriaero.physics.tier_h1_uav import TierH1UAVOracle  # noqa: E402
from veriaero.physics.tier_l_uav import TierLUAVOracle, compute_geometry  # noqa: E402
from veriaero.stage_b import StageBConfig, StageBOptimizer, StageBResult  # noqa: E402
from veriaero.stage_c.sampler import StageCSampler  # noqa: E402

ARM_IDS: tuple[str, ...] = (
    "arm1_fixed_bom",
    "arm2_stage_c_only",
    "arm3a_cold_turbo",
    "arm3b_corpus_ret",
    "arm4_veriaero",
)


def _make_h1_oracle(schema: ProblemSchema, xfoil_workers: int = 2) -> TierH1UAVOracle:
    """Top-level picklable factory for ``spawn`` worker processes."""
    return TierH1UAVOracle(schema=schema, xfoil_workers=xfoil_workers)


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


def load_resolved_train_h1_anchors(
    schema: ProblemSchema,
    corpus_df: pd.DataFrame,
    anchors_path: Path,
) -> np.ndarray | None:
    """Load ``x_norm`` matrix for ``split == 'train'`` & ``RESOLVED_PASS`` H1 anchors."""
    if not anchors_path.is_file():
        return None
    anc_df = pd.read_parquet(anchors_path)
    anc_train = anc_df[
        (anc_df["split"] == "train")
        & (anc_df["tier_h1_status"] == SolverStatus.RESOLVED_PASS.value)
    ]
    if anc_train.empty:
        return None
    train_corpus = corpus_df[corpus_df["split"] == "train"]
    var_cols = [f"x_norm_{v.name}" for v in schema.variables]
    merged = anc_train[["design_id"]].merge(
        train_corpus[["design_id", *var_cols]],
        on="design_id",
        how="inner",
    )
    if merged.empty:
        return None
    return merged[var_cols].to_numpy(dtype=np.float64)


def _extract_pareto_point_record(
    ir: DesignIR,
    res_h1: EvalResult,
    obj: Mapping[str, float],
    scenario_id: str,
    scen: Mapping[str, float],
    anchor_h1_x_norm: np.ndarray | None,
    card_k_max_map: Mapping[str, float],
) -> dict[str, Any]:
    geom = compute_geometry(ir.params, airfoil_cst=ir.airfoil_cst or None)
    mac_m = float(geom["mac_m"])
    rho = float(scen["rho_air"])
    mu = float(scen["mu_air"])
    v_mps = float(scen.get("cruise_speed_mps", 24.0))
    re_mac = float(rho * v_mps * mac_m / mu)
    mach = float(v_mps / 340.3)

    diag = res_h1.diagnostics or {}
    oas = diag.get("openaerostruct") or {}
    alpha_cruise_deg = float(oas.get("alpha_cruise_deg", 0.0))
    cl_cruise = float(oas.get("cl_oas", 0.0))

    if ir.design_id in card_k_max_map and card_k_max_map[ir.design_id] > 0.0:
        k_max_tilde = float(card_k_max_map[ir.design_id])
    elif anchor_h1_x_norm is not None and len(anchor_h1_x_norm) > 0:
        k_max_tilde = float(
            boltzmann_softmax_proximity(
                np.asarray(ir.x_norm, dtype=np.float64),
                np.asarray(anchor_h1_x_norm, dtype=np.float64),
                lengthscale=0.5,
                beta=10.0,
            )
        )
    else:
        k_max_tilde = float(diag.get("k_max_tilde", 0.0))

    gl_stations = diag.get("xfoil_gl8_stations") or []
    mac_station: Mapping[str, Any] | None = None
    if isinstance(gl_stations, list) and gl_stations:
        mac_station = min(
            gl_stations,
            key=lambda st: abs(float(st.get("chord_m", mac_m)) - mac_m),
        )

    def _opt_float(val: Any) -> float | None:
        if val is None:
            return None
        f = float(val)
        return f if math.isfinite(f) else None

    xfoil_gl8_summary = {
        "cd_wing_prof_h1": _opt_float(diag.get("cd_wing_prof_h1")),
        "cl_oas": _opt_float(oas.get("cl_oas")),
        "l_over_d_h1": _opt_float(diag.get("l_over_d_h1")),
        "alpha_2d_deg": _opt_float(mac_station.get("alpha_deg")) if mac_station else None,
        "cl_2d_target": _opt_float(mac_station.get("cl_target")) if mac_station else None,
        "xfoil_cd_free": _opt_float(mac_station.get("cd_free")) if mac_station else None,
        "xfoil_cd_tripped": _opt_float(mac_station.get("cd_tripped_05")) if mac_station else None,
        "xfoil_cd_blended": _opt_float(mac_station.get("cd_blended")) if mac_station else None,
        "re_station": _opt_float(mac_station.get("re")) if mac_station else None,
    }

    return {
        "design_id": ir.design_id,
        "scenario_id": scenario_id,
        "selected_skus": dict(ir.selected_skus),
        "topology": dict(ir.topology),
        "objectives": {k: float(v) for k, v in obj.items()},
        "design_ir": ir.model_dump(),
        "alpha_cruise_deg": alpha_cruise_deg,
        "re_mac": re_mac,
        "mach": mach,
        "cl_cruise": cl_cruise,
        "k_max_tilde": k_max_tilde,
        "res_h1_status": res_h1.status.value,
        "xfoil_gl8_summary": xfoil_gl8_summary,
    }


def summarize_arm_result(
    res: StageBResult,
    arm_name: str,
    acqf: str,
    scenario_id: str,
    scen: Mapping[str, float],
    anchor_h1_x_norm: np.ndarray | None,
) -> dict[str, Any]:
    """Produce compact JSON summary without full archive diagnostics blobs."""
    pareto_objs = res.pareto_objectives
    best_range = max((o["verified_range_km"] for o in pareto_objs), default=None)
    min_cost = min((o["domestic_bom_cost_usd"] for o in pareto_objs), default=None)
    best_cold = max((o["cold_oei_margin"] for o in pareto_objs), default=None)
    unique_boms = len({tuple(sorted(d.selected_skus.items())) for d in res.all_feasible_designs()})

    violation_count = int(res.ledger_h1.status_count(SolverStatus.RESOLVED_VIOLATION))
    unresolved_reasons = dict(
        Counter(
            (r.res_h1.failure_reason or "unknown")[:100]
            for r in res.archive
            if not r.is_resolved
        ).most_common()
    )

    card_k_max_map = {c.design_id: float(c.k_max_tilde) for c in res.credibility_cards}
    pareto_points = [
        _extract_pareto_point_record(
            ir=ir,
            res_h1=res_h1,
            obj=obj,
            scenario_id=scenario_id,
            scen=scen,
            anchor_h1_x_norm=anchor_h1_x_norm,
            card_k_max_map=card_k_max_map,
        )
        for ir, res_h1, obj in zip(res.pareto_designs, res.pareto_results, res.pareto_objectives)
    ]

    return {
        "arm": arm_name,
        "acqf": acqf,
        "hypervolume": float(res.hypervolume),
        "feasible_count": int(res.feasible_count),
        "resolved_count": int(res.resolved_count),
        "violation_count": violation_count,
        "unresolved_count": int(res.unresolved_count),
        "unresolved_rate": float(res.ledger_h1.unresolved_rate()),
        "unresolved_reasons": unresolved_reasons,
        "h1_calls": int(res.ledger_h1.total_calls()),
        "l_calls": int(res.ledger_l.total_calls()),
        "pareto_count": len(res.pareto_designs),
        "unique_feasible_boms": int(unique_boms),
        "best_range_km": float(best_range) if best_range is not None else None,
        "min_bom_cost_usd": float(min_cost) if min_cost is not None else None,
        "best_cold_oei_margin": float(best_cold) if best_cold is not None else None,
        "wall_s": float(res.wall_s),
        "ledger_h1_summary": res.ledger_h1.summary(),
        "credibility_cards": [c.model_dump() for c in res.credibility_cards],
        "convergence_curve": list(res.convergence_curve),
        "pareto_points": pareto_points,
    }


def _scenario_meta_entry(
    spec: ScenarioSpec,
    scen: Mapping[str, float],
    allowed_org: set[str] | None,
    excl_skus: set[str] | None,
) -> dict[str, Any]:
    return {
        "family": spec.family,
        "description": spec.description,
        "allowed_origins": sorted(allowed_org) if allowed_org is not None else None,
        "excluded_skus": sorted(excl_skus) if excl_skus is not None else [],
        "eol_dcir_mult": float(spec.eol_dcir_mult),
        "eol_cap_mult": float(spec.eol_cap_mult),
        "scenario": {k: float(v) for k, v in scen.items()},
    }


def run_confirmatory_ablation(args: argparse.Namespace) -> dict[str, Any]:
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
    anchor_h1_x = load_resolved_train_h1_anchors(base_schema, corpus_df, args.anchors)
    provenance = HostProvenance.capture(worker_count=args.workers)
    ckpt_sha256 = _sha256_file(args.ckpt)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(
        f"[Confirmatory 5-Arm Ablation] host={provenance.host_id} | git={provenance.git_commit} "
        f"| gpu={gpu_name} | workers={args.workers}x{args.xfoil_workers} | budget={args.budget} "
        f"| ckpt_sha={ckpt_sha256[:12]} | train_anchors={0 if anchor_h1_x is None else len(anchor_h1_x)}",
        flush=True,
    )

    selected_specs = list(HELD_OUT_12_SCENARIOS)
    if args.scenarios:
        want = set(args.scenarios)
        selected_specs = [s for s in selected_specs if s.scenario_id in want]
        if not selected_specs:
            raise ValueError(f"No held-out scenarios matched --scenarios={args.scenarios}")

    existing_results: dict[str, dict[str, Any]] = {}
    existing_meta: dict[str, dict[str, Any]] = {}
    prior_wall_s = 0.0
    if args.resume and args.out_json.is_file():
        prev = json.loads(args.out_json.read_text(encoding="utf-8"))
        existing_results = dict(prev.get("results", {}))
        existing_meta = dict(prev.get("scenarios_meta", {}))
        prior_wall_s = float(prev.get("config", {}).get("total_wall_s", 0.0))
        print(f"[Resume] Loaded {len(existing_results)} prior scenario entries from {args.out_json}", flush=True)

    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "host_provenance": provenance.model_dump(),
        "config": {
            "budget": int(args.budget),
            "n_init_h1": int(args.n_init_h1),
            "batch_size": int(args.batch_size),
            "n_trust_regions": int(args.n_trust_regions),
            "acqf": str(args.acqf),
            "n_stage_c_seeds": int(args.n_stage_c_seeds),
            "n_stage_c_samples": int(args.n_stage_c_samples),
            "n_tier_l_trials": int(args.n_tier_l_trials),
            "n_retrieved_seeds": int(args.n_retrieved_seeds),
            "workers": int(args.workers),
            "xfoil_workers": int(args.xfoil_workers),
            "seed": int(args.seed),
            "stage_c_checkpoint": _rel_path(args.ckpt),
            "stage_c_checkpoint_sha256": ckpt_sha256,
            "total_wall_s": prior_wall_s,
        },
        "scenarios_meta": existing_meta,
        "results": existing_results,
    }

    for spec in selected_specs:
        s_schema, scen, allowed_org, excl_skus = apply_scenario_spec(base_schema, spec)
        payload["scenarios_meta"][spec.scenario_id] = _scenario_meta_entry(
            spec, scen, allowed_org, excl_skus
        )

        prev_arms = existing_results.get(spec.scenario_id, {})
        if args.resume and all(a in prev_arms for a in ARM_IDS):
            print(f"[Skip] {spec.scenario_id} already complete (all 5 arms present).", flush=True)
            continue

        print(f"\n=== Held-Out Scenario: {spec.scenario_id} ({spec.family}) ===", flush=True)
        tl = TierLUAVOracle(schema=s_schema)
        th1 = TierH1UAVOracle(schema=s_schema, xfoil_workers=args.xfoil_workers)
        factory = partial(_make_h1_oracle, schema=s_schema, xfoil_workers=args.xfoil_workers)
        base_cfg = StageBConfig(
            total_h1_budget=int(args.budget),
            n_init_h1=int(args.n_init_h1),
            batch_size=int(args.batch_size),
            n_trust_regions=int(args.n_trust_regions),
            acqf=args.acqf,
            n_stage_c_seeds=int(args.n_stage_c_seeds),
            seed=int(args.seed),
            workers=int(args.workers),
            allowed_origins=allowed_org,
            excluded_skus=excl_skus,
            anchor_h1_x_norm=anchor_h1_x,
        )

        scen_arms: dict[str, Any] = dict(prev_arms)

        if "arm1_fixed_bom" not in scen_arms:
            r_arm1 = run_arm1_fixed_bom(
                schema=s_schema,
                tier_l_oracle=tl,
                tier_h1_oracle=th1,
                scenario=scen,
                total_h1_budget=int(args.budget),
                n_tier_l_trials=int(args.n_tier_l_trials),
                allowed_origins=allowed_org,
                excluded_skus=excl_skus,
                allow_one_time_resnap=True,
                workers=int(args.workers),
                h1_oracle_factory=factory,
                seed=int(args.seed),
            )
            scen_arms["arm1_fixed_bom"] = summarize_arm_result(
                r_arm1, "arm1_fixed_bom", "fixed_bom", spec.scenario_id, scen, anchor_h1_x
            )
            print(
                f"  arm1_fixed_bom   | HV={r_arm1.hypervolume:,.1f} | feas={r_arm1.feasible_count}/{r_arm1.ledger_h1.total_calls()} "
                f"| unres={r_arm1.unresolved_count} | wall={r_arm1.wall_s:.1f}s",
                flush=True,
            )

        if "arm2_stage_c_only" not in scen_arms:
            r_arm2 = run_arm2_stage_c_only(
                schema=s_schema,
                stage_c_sampler=sampler,
                tier_l_oracle=tl,
                tier_h1_oracle=th1,
                scenario=scen,
                total_h1_budget=int(args.budget),
                n_stage_c_samples=int(args.n_stage_c_samples),
                allowed_origins=allowed_org,
                excluded_skus=excl_skus,
                workers=int(args.workers),
                h1_oracle_factory=factory,
                seed=int(args.seed),
            )
            scen_arms["arm2_stage_c_only"] = summarize_arm_result(
                r_arm2, "arm2_stage_c_only", "zero_shot", spec.scenario_id, scen, anchor_h1_x
            )
            print(
                f"  arm2_stage_c     | HV={r_arm2.hypervolume:,.1f} | feas={r_arm2.feasible_count}/{r_arm2.ledger_h1.total_calls()} "
                f"| unres={r_arm2.unresolved_count} | wall={r_arm2.wall_s:.1f}s",
                flush=True,
            )

        if "arm3a_cold_turbo" not in scen_arms:
            r_arm3a = run_arm3a_cold_turbo(
                schema=s_schema,
                tier_l_oracle=tl,
                tier_h1_oracle=th1,
                scenario=scen,
                config=base_cfg,
                h1_oracle_factory=factory,
            )
            scen_arms["arm3a_cold_turbo"] = summarize_arm_result(
                r_arm3a, "arm3a_cold_turbo", args.acqf, spec.scenario_id, scen, anchor_h1_x
            )
            print(
                f"  arm3a_cold_turbo | HV={r_arm3a.hypervolume:,.1f} | feas={r_arm3a.feasible_count}/{r_arm3a.ledger_h1.total_calls()} "
                f"| unres={r_arm3a.unresolved_count} | wall={r_arm3a.wall_s:.1f}s",
                flush=True,
            )

        if "arm3b_corpus_ret" not in scen_arms:
            r_arm3b = run_arm3b_corpus_retrieval(
                schema=s_schema,
                tier_l_oracle=tl,
                tier_h1_oracle=th1,
                corpus_df=corpus_df,
                mission_bounds=sampler.mission_bounds,
                scenario=scen,
                config=base_cfg,
                n_retrieved_seeds=int(args.n_retrieved_seeds),
                h1_oracle_factory=factory,
            )
            scen_arms["arm3b_corpus_ret"] = summarize_arm_result(
                r_arm3b, "arm3b_corpus_ret", args.acqf, spec.scenario_id, scen, anchor_h1_x
            )
            print(
                f"  arm3b_corpus_ret | HV={r_arm3b.hypervolume:,.1f} | feas={r_arm3b.feasible_count}/{r_arm3b.ledger_h1.total_calls()} "
                f"| unres={r_arm3b.unresolved_count} | wall={r_arm3b.wall_s:.1f}s",
                flush=True,
            )

        if "arm4_veriaero" not in scen_arms:
            r_arm4 = StageBOptimizer(
                schema=s_schema,
                tier_l_oracle=tl,
                tier_h1_oracle=th1,
                config=base_cfg,
                stage_c_sampler=sampler,
                h1_oracle_factory=factory,
            ).optimize(scenario=scen)
            scen_arms["arm4_veriaero"] = summarize_arm_result(
                r_arm4, "arm4_veriaero", args.acqf, spec.scenario_id, scen, anchor_h1_x
            )
            print(
                f"  arm4_veriaero    | HV={r_arm4.hypervolume:,.1f} | feas={r_arm4.feasible_count}/{r_arm4.ledger_h1.total_calls()} "
                f"| unres={r_arm4.unresolved_count} | wall={r_arm4.wall_s:.1f}s",
                flush=True,
            )

        payload["results"][spec.scenario_id] = scen_arms
        payload["config"]["total_wall_s"] = float(prior_wall_s + (time.perf_counter() - t_all))
        _atomic_write_json(args.out_json, payload)
        print(f"  [Flushed] {spec.scenario_id} -> {args.out_json}", flush=True)

    payload["config"]["total_wall_s"] = float(prior_wall_s + (time.perf_counter() - t_all))
    _atomic_write_json(args.out_json, payload)
    print(f"\n[DONE] Confirmatory ablation saved to {args.out_json} in {payload['config']['total_wall_s']:.1f}s", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Confirmatory 5-Arm Ablation on 12 Held-Out Scenarios.")
    parser.add_argument("--budget", type=int, default=100)
    parser.add_argument("--n-init-h1", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--n-trust-regions", type=int, default=4)
    parser.add_argument("--acqf", type=str, default="cts", choices=("cts", "qlogei"))
    parser.add_argument("--n-stage-c-seeds", type=int, default=120)
    parser.add_argument("--n-stage-c-samples", type=int, default=300)
    parser.add_argument("--n-tier-l-trials", type=int, default=480)
    parser.add_argument("--n-retrieved-seeds", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--xfoil-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ckpt", type=Path, default=REPO_ROOT / "outputs" / "stage_c" / "stage_c_v32_cegis.pt")
    parser.add_argument("--corpus", type=Path, default=REPO_ROOT / "outputs" / "stage0" / "stage0_corpus.parquet")
    parser.add_argument("--anchors", type=Path, default=REPO_ROOT / "outputs" / "stage0" / "stage0_tier_h1_anchors.parquet")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "eval_quarantine" / "results" / "confirmatory_5arm_n12.json",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--scenarios", nargs="*", default=None)
    args = parser.parse_args()
    run_confirmatory_ablation(args)


if __name__ == "__main__":
    main()
