"""Day-9/10 Live Stage B Dev Go/No-Go Gate & Multi-Arm Comparison on C2-WSL2.

Strictly uses Dev-OOD scenarios and ``split == "train"`` corpus rows — zero
peek at ``stage0_corpus`` ``test`` split or ``eval_quarantine/``.

Runs:
1. Acquisition micro-ablation (``CTS`` vs ``qLogEI``) on ``dev_prc_ban_allied``.
2. 4 Dev-OOD scenarios x 5 Arms (Arm 1, Arm 2, Arm 3a, Arm 3b, Arm 4).
3. ``AdversarialCornerFalsifier`` on Arm 4 Pareto winners + 15-epoch
   ``StageCTrainer.finetune_cegis`` check + Pre/Post-CEGIS zero-shot delta.
4. Saves ``data/stage_b/dev_gate_metrics.json`` and
   ``outputs/diagnostics/stage_b_dev_gate.png``.
"""

from __future__ import annotations

import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from train_stage_c import INTERIOR_HOLE_EXCLUDED_SKUS  # noqa: E402
from veriaero.baselines import (  # noqa: E402
    run_arm1_fixed_bom,
    run_arm2_stage_c_only,
    run_arm3a_cold_turbo,
    run_arm3b_corpus_retrieval,
)
from veriaero.contracts.schema import DesignIR, ProblemSchema  # noqa: E402
from veriaero.contracts.types import HostProvenance, SolverStatus  # noqa: E402
from veriaero.physics.tier_h1_uav import TierH1UAVOracle  # noqa: E402
from veriaero.physics.tier_l_uav import TierLUAVOracle  # noqa: E402
from veriaero.stage_b import (  # noqa: E402
    AdversarialCornerFalsifier,
    CornerSpec,
    StageBConfig,
    StageBOptimizer,
    StageBResult,
    design_snap_key,
)
from veriaero.stage_c.catalog_encoder import CatalogFeatureTable  # noqa: E402
from veriaero.stage_c.dataset import Stage0FlowDataset  # noqa: E402
from veriaero.stage_c.model import StageCCFMModel  # noqa: E402
from veriaero.stage_c.sampler import StageCSampler  # noqa: E402
from veriaero.stage_c.trainer import StageCTrainConfig, StageCTrainer  # noqa: E402


def _make_h1_oracle(schema: ProblemSchema, xfoil_workers: int = 2) -> TierH1UAVOracle:
    """Top-level picklable factory for ``spawn`` worker processes."""
    return TierH1UAVOracle(schema=schema, xfoil_workers=xfoil_workers)


def _load_resolved_train_h1_anchors(
    schema: ProblemSchema,
    corpus_df: pd.DataFrame,
    anchors_path: Path,
) -> np.ndarray | None:
    if not anchors_path.is_file():
        return None
    anc_df = pd.read_parquet(anchors_path)
    anc_train = anc_df[
        (anc_df["split"] == "train") & (anc_df["tier_h1_status"] == SolverStatus.RESOLVED_PASS.value)
    ]
    if anc_train.empty:
        return None
    train_corpus = corpus_df[corpus_df["split"] == "train"]
    var_cols = [f"x_norm_{v.name}" for v in schema.variables]
    merged = anc_train[["design_id"]].merge(
        train_corpus[["design_id", *var_cols]], on="design_id", how="inner"
    )
    if merged.empty:
        return None
    return merged[var_cols].to_numpy(dtype=np.float64)


def _summarize_arm_result(res: StageBResult, arm_name: str, acqf: str) -> dict[str, Any]:
    pareto_objs = res.pareto_objectives
    best_range = max((o["verified_range_km"] for o in pareto_objs), default=None)
    min_cost = min((o["domestic_bom_cost_usd"] for o in pareto_objs), default=None)
    best_cold = max((o["cold_oei_margin"] for o in pareto_objs), default=None)
    unique_boms = len({tuple(sorted(d.selected_skus.items())) for d in res.all_feasible_designs()})
    unres_reasons = dict(
        Counter(
            (r.res_h1.failure_reason or "unknown")[:100]
            for r in res.archive
            if not r.is_resolved
        ).most_common()
    )
    return {
        "arm": arm_name,
        "acqf": acqf,
        "hypervolume": float(res.hypervolume),
        "feasible_count": int(res.feasible_count),
        "resolved_count": int(res.resolved_count),
        "unresolved_count": int(res.unresolved_count),
        "unresolved_reasons": unres_reasons,
        "h1_calls": int(res.ledger_h1.total_calls()),
        "l_calls": int(res.ledger_l.total_calls()),
        "pareto_count": len(res.pareto_designs),
        "unique_feasible_boms": int(unique_boms),
        "best_range_km": float(best_range) if best_range is not None else None,
        "min_bom_cost_usd": float(min_cost) if min_cost is not None else None,
        "best_cold_oei_margin": float(best_cold) if best_cold is not None else None,
        "wall_s": float(res.wall_s),
        "n_tr_restarts": len(res.tr_events),
        "dirac_zero_channels": list(res.gp_diagnostics.get("dirac_zero_channels", [])),
        "fitted_gp_channels": list(res.gp_diagnostics.get("fitted_gp_channels", [])),
        "credibility_cards": [c.model_dump() for c in res.credibility_cards],
        "convergence_curve": list(res.convergence_curve),
        "pareto_points": [
            {
                "design_id": ir.design_id,
                "selected_skus": dict(ir.selected_skus),
                "topology": dict(ir.topology),
                "objectives": dict(obj),
            }
            for ir, obj in zip(res.pareto_designs, res.pareto_objectives)
        ],
    }


def _evaluate_zero_shot_tier_l(
    schema: ProblemSchema,
    sampler: StageCSampler,
    tier_l: TierLUAVOracle,
    scenario: dict[str, float],
    n_samples: int = 50,
    allowed_origins: set[str] | None = None,
    seed: int = 900,
) -> dict[str, Any]:
    designs, tel = sampler.sample_designs(
        schema=schema,
        scenario=scenario,
        n_samples=n_samples,
        allowed_origins=allowed_origins,
        rotate_tie_policies=True,
        seed=seed,
        design_prefix="cegis_eval",
    )
    feas = 0
    m_safes: list[float] = []
    for ir in designs:
        ev = tier_l.evaluate(ir, scenario=scenario)
        if ev.status != SolverStatus.UNRESOLVED_NUMERICAL and ev.m_safe is not None:
            m_safes.append(float(ev.m_safe))
            if ev.status == SolverStatus.RESOLVED_PASS and bool(ir.metadata.get("compat_ok", True)):
                feas += 1
    return {
        "n_samples": len(designs),
        "tier_l_pass_count": feas,
        "tier_l_pass_rate": float(feas / max(len(designs), 1)),
        "median_m_safe": float(np.median(m_safes)) if m_safes else float("nan"),
        "compat_ok_rate": float(tel.get("compat_ok_rate", 0.0)),
    }


def _build_stage_b_replay_rows(
    schema: ProblemSchema,
    mission_bounds: dict[str, tuple[float, float]],
    stage_b_records: list[tuple[dict[str, float], list[Any]]],
) -> pd.DataFrame:
    """Export resolved Stage B H1 winners & H1-specific counterexamples for CEGIS."""
    m_keys = sorted(mission_bounds.keys())
    cats = schema.catalog_categories()
    rows: list[dict[str, Any]] = []
    for scen, recs in stage_b_records:
        for r in recs:
            if not r.is_resolved:
                continue
            y_val = 1 if r.is_feasible else 0
            # Include all verified feasible winners and Tier-L-pass / H1-fail counterexamples
            l_passed = r.res_l.status == SolverStatus.RESOLVED_PASS
            if y_val == 0 and not l_passed:
                continue
            row: dict[str, Any] = {
                "design_id": r.ir.design_id,
                "y_feasible": y_val,
                "m_safe": float(r.m_safe_h1),
                "tier_l_status": (
                    SolverStatus.RESOLVED_PASS.value if y_val == 1 else SolverStatus.RESOLVED_VIOLATION.value
                ),
                "source_corner": "stage_b_h1_archive",
            }
            for v in schema.variables:
                row[f"x_norm_{v.name}"] = float(r.ir.x_norm[v.index])
            for k in m_keys:
                lo, hi = float(mission_bounds[k][0]), float(mission_bounds[k][1])
                row[f"c_mission_{k}"] = float(scen.get(k, schema.scenario_defaults.get(k, 0.5 * (lo + hi))))
            for cat in cats:
                row[f"sku_{cat}"] = str(r.ir.selected_skus.get(cat, ""))
            rows.append(row)
    return pd.DataFrame(rows)


def _render_dev_gate_plot(metrics: dict[str, Any], out_png: Path) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), constrained_layout=True)

    arms_order = ["arm1_fixed_bom", "arm2_stage_c_only", "arm3a_cold_turbo", "arm3b_corpus_ret", "arm4_veriaero"]
    arm_labels = ["Arm 1\nFixed-BOM", "Arm 2\nStage C Only", "Arm 3a\nCold TuRBO", "Arm 3b\nRetrieval", "Arm 4\nFull Stage B"]
    arm_colors = ["#7f8c8d", "#9b59b6", "#e67e22", "#3498db", "#27ae60"]

    scen_results: dict[str, dict[str, Any]] = metrics["dev_ood_scenarios"]
    scen_keys = list(scen_results.keys())
    scen_short = {
        "dev_prc_ban_allied": "PRC->Allied\nBan",
        "dev_interior_hole_cool_heavy": "Interior Hole\n+ Cool/Heavy",
        "dev_eol_50pct_dcir_allied": "EoL +50% DCIR\n(Allied)",
        "dev_arctic_coldsoak_headwind": "Arctic -5C\nColdSoak",
    }

    # Panel A: Mean Hypervolume across the 4 Dev-OOD scenarios
    ax_a = axes[0, 0]
    mean_hvs = [
        float(np.mean([scen_results[sk][ak]["hypervolume"] for sk in scen_keys]))
        for ak in arms_order
    ]
    bars = ax_a.bar(arm_labels, mean_hvs, color=arm_colors, edgecolor="#222222", linewidth=0.8)
    ax_a.set_title("A. Mean Verified 3D Hypervolume Across 4 Dev-OOD Scenarios", fontsize=11, fontweight="bold")
    ax_a.set_ylabel("3D Pareto Hypervolume (ref: 80 km, $6500, 0.0)")
    ax_a.grid(axis="y", alpha=0.25, linestyle="--")
    top_hv = max(mean_hvs) if max(mean_hvs) > 0 else 1.0
    ax_a.set_ylim(0, top_hv * 1.18)
    for bar, val in zip(bars, mean_hvs):
        ax_a.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + top_hv * 0.025,
            f"{val:,.0f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    # Panel B: Acquisition micro-ablation convergence curve (CTS vs qLogEI)
    ax_b = axes[0, 1]
    acqf_res = metrics["acqf_micro_ablation"]
    for acqf_key, color, marker in [("cts", "#27ae60", "o"), ("qlogei", "#2980b9", "s")]:
        curve = acqf_res[acqf_key]["convergence_curve"]
        xs = [pt["h1_calls"] for pt in curve]
        ys = [pt["hypervolume"] for pt in curve]
        ax_b.plot(
            xs,
            ys,
            marker=marker,
            linewidth=2.0,
            color=color,
            label=f"Arm 4 ({acqf_key.upper()}): HV={acqf_res[acqf_key]['hypervolume']:,.0f} ({acqf_res[acqf_key]['wall_s']:.1f}s)",
        )
    ax_b.set_title(
        f"B. Acquisition Micro-Ablation on Dev PRC Ban (Winner: {acqf_res['winner'].upper()})",
        fontsize=11,
        fontweight="bold",
    )
    ax_b.set_xlabel("Tier-H1 Oracle Calls")
    ax_b.set_ylabel("Verified Hypervolume")
    ax_b.grid(True, alpha=0.25, linestyle="--")
    ax_b.legend(loc="lower right", fontsize=8.5)

    # Panel C: Per-scenario HV comparison
    ax_c = axes[1, 0]
    x_idx = np.arange(len(scen_keys))
    width = 0.15
    for j, (ak, lbl, col) in enumerate(zip(arms_order, arm_labels, arm_colors)):
        vals = [scen_results[sk][ak]["hypervolume"] for sk in scen_keys]
        ax_c.bar(x_idx + (j - 2.0) * width, vals, width=width, color=col, label=lbl.replace("\n", " "), edgecolor="#222", linewidth=0.5)
    ax_c.set_title("C. Per-Scenario Hypervolume Breakdown (Budget = 80 H1 Calls)", fontsize=11, fontweight="bold")
    ax_c.set_xticks(x_idx)
    ax_c.set_xticklabels([scen_short.get(sk, sk) for sk in scen_keys], fontsize=8.5)
    ax_c.set_ylabel("3D Pareto Hypervolume")
    ax_c.grid(axis="y", alpha=0.25, linestyle="--")
    ax_c.legend(loc="upper right", fontsize=7.5, ncol=2)

    # Panel D: Arm 4 Verified Pareto Points + Falsifier & CEGIS Summary
    ax_d = axes[1, 1]
    sc_markers = ["o", "^", "s", "D"]
    all_pts_for_lim = []
    for sk, mk in zip(scen_keys, sc_markers):
        pts = scen_results[sk]["arm4_veriaero"]["pareto_points"]
        if not pts:
            continue
        xs = [p["objectives"]["domestic_bom_cost_usd"] for p in pts]
        ys = [p["objectives"]["verified_range_km"] for p in pts]
        cs = [p["objectives"]["cold_oei_margin"] for p in pts]
        all_pts_for_lim.extend(zip(xs, ys))
        sc = ax_d.scatter(
            xs,
            ys,
            c=cs,
            cmap="RdYlGn",
            vmin=-0.25,
            vmax=0.25,
            s=75,
            marker=mk,
            edgecolors="#111111",
            linewidths=0.9,
            label=scen_short.get(sk, sk),
        )
    if all_pts_for_lim:
        cbar = fig.colorbar(sc, ax=ax_d, pad=0.02)
        cbar.set_label("Cold 0C OEI Margin", fontsize=9)
    fals = metrics["falsifier_and_cegis"]
    note_txt = (
        f"Falsifier ({fals['tested_designs']} Pareto winners x 4 corners):\n"
        f"  Survived: {fals['survived']} | Falsified: {fals['falsified']} | Unresolved: {fals['unresolved']}\n"
        f"CEGIS 8-ep (n={fals['cegis_new_rows']} new rows): Arctic pass "
        f"{100*fals['pre_cegis_arctic']['tier_l_pass_rate']:.0f}% -> "
        f"{100*fals['post_cegis_arctic']['tier_l_pass_rate']:.0f}% | "
        f"Hot-Gust {100*fals['pre_cegis_hot_gust']['tier_l_pass_rate']:.0f}% -> "
        f"{100*fals['post_cegis_hot_gust']['tier_l_pass_rate']:.0f}%"
    )
    ax_d.text(
        0.02,
        0.03,
        note_txt,
        transform=ax_d.transAxes,
        fontsize=8,
        verticalalignment="bottom",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8f9fa", "edgecolor": "#adb5bd", "alpha": 0.92},
    )
    ax_d.set_title("D. Arm 4 Tier-H1 Verified Pareto Designs & CEGIS Shift", fontsize=11, fontweight="bold")
    ax_d.set_xlabel("Domestic BOM Cost (USD) [Minimize]")
    ax_d.set_ylabel("Verified Range (km) [Maximize]")
    ax_d.grid(True, alpha=0.25, linestyle="--")
    ax_d.legend(loc="upper left", fontsize=7.5)

    fig.suptitle("VeriAero-CEGIS v3.2 — Stage B Dev Go/No-Go Gate (C2-WSL2)", fontsize=13, fontweight="bold")
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage B Dev Go/No-Go Gate on C2-WSL2.")
    parser.add_argument("--budget", type=int, default=80, help="Tier-H1 evaluation budget per scenario/arm.")
    parser.add_argument("--acqf-budget", type=int, default=60, help="Tier-H1 budget for CTS vs qLogEI micro-ablation.")
    parser.add_argument("--workers", type=int, default=4, help="Spawn worker processes for Tier H1.")
    parser.add_argument("--xfoil-workers", type=int, default=2, help="XFoil station threads per Tier-H1 worker.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ckpt", type=Path, default=REPO_ROOT / "outputs" / "stage_c" / "stage_c_v32.pt")
    parser.add_argument("--corpus", type=Path, default=REPO_ROOT / "outputs" / "stage0" / "stage0_corpus.parquet")
    parser.add_argument("--anchors", type=Path, default=REPO_ROOT / "outputs" / "stage0" / "stage0_tier_h1_anchors.parquet")
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "data" / "stage_b" / "dev_gate_metrics.json")
    parser.add_argument("--out-png", type=Path, default=REPO_ROOT / "outputs" / "diagnostics" / "stage_b_dev_gate.png")
    args = parser.parse_args()

    t_all = time.perf_counter()
    schema = ProblemSchema.from_json_file(REPO_ROOT / "configs" / "uav25kg_schema.json")
    tier_l = TierLUAVOracle(schema=schema)
    tier_h1 = TierH1UAVOracle(schema=schema, xfoil_workers=args.xfoil_workers)
    h1_factory = partial(_make_h1_oracle, schema=schema, xfoil_workers=args.xfoil_workers)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sampler = StageCSampler.from_checkpoint(args.ckpt, device=device)
    _ = sampler.sample_designs(schema=schema, scenario=schema.scenario_defaults, n_samples=16, seed=0)

    corpus_df = pd.read_parquet(args.corpus)
    anchor_h1_x = _load_resolved_train_h1_anchors(schema, corpus_df, args.anchors)
    provenance = HostProvenance.capture(worker_count=args.workers)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(
        f"[Stage B Dev Gate] host={provenance.hostname} | cpu={provenance.cpu_model} | gpu={gpu_name} "
        f"| workers={args.workers}x{args.xfoil_workers} | budget={args.budget} "
        f"| train_anchors={0 if anchor_h1_x is None else len(anchor_h1_x)}",
        flush=True,
    )

    # 1. Acquisition Micro-Ablation: CTS vs qLogEI on dev_prc_ban_allied
    acqf_results: dict[str, Any] = {}
    for acqf in ("cts", "qlogei"):
        cfg = StageBConfig(
            total_h1_budget=args.acqf_budget,
            n_init_h1=12,
            batch_size=4,
            n_trust_regions=4,
            acqf=acqf,
            n_stage_c_seeds=120,
            seed=args.seed,
            workers=args.workers,
            allowed_origins={"ALLIED"},
            anchor_h1_x_norm=anchor_h1_x,
        )
        res = StageBOptimizer(
            schema=schema,
            tier_l_oracle=tier_l,
            tier_h1_oracle=tier_h1,
            config=cfg,
            stage_c_sampler=sampler,
            h1_oracle_factory=h1_factory,
        ).optimize(scenario=dict(schema.scenario_defaults))
        acqf_results[acqf] = _summarize_arm_result(res, f"arm4_{acqf}", acqf)
        print(
            f"[Check 1: acqf={acqf}] HV={res.hypervolume:,.1f} | feas={res.feasible_count}/{res.ledger_h1.total_calls()} "
            f"| unres={res.unresolved_count} | wall={res.wall_s:.1f}s",
            flush=True,
        )

    hv_cts = acqf_results["cts"]["hypervolume"]
    hv_qlogei = acqf_results["qlogei"]["hypervolume"]
    winning_acqf = "cts" if hv_cts >= 0.95 * hv_qlogei else "qlogei"
    acqf_results["winner"] = winning_acqf
    print(f"[Check 1 Winner] {winning_acqf} (CTS={hv_cts:,.1f} vs qLogEI={hv_qlogei:,.1f})", flush=True)

    # 2. 4 Dev-OOD Scenarios x 5 Arms
    eol_schema = ProblemSchema.model_validate(schema.model_dump())
    for item in eol_schema.catalog.by_category("cell"):
        item.specs["cell_dcir_25c_mohm"] = float(item.specs["cell_dcir_25c_mohm"]) * 1.50
        item.specs["cell_capacity_ah"] = float(item.specs["cell_capacity_ah"]) * 0.90
    assert sampler._catalog_signature(eol_schema) != sampler._catalog_signature(schema), (
        "StageCSampler catalog signature failed to distinguish EoL spec mutation!"
    )

    dev_scenarios: list[tuple[str, ProblemSchema, dict[str, float], set[str] | None, set[str] | None]] = [
        (
            "dev_prc_ban_allied",
            schema,
            dict(schema.scenario_defaults),
            {"ALLIED"},
            None,
        ),
        (
            "dev_interior_hole_cool_heavy",
            schema,
            {
                **schema.scenario_defaults,
                "payload_kg": 4.4,
                "mtow_limit_kg": 25.5,
                "t_amb_c": 0.0,
                "rho_air": 1.28,
                "gust_u_de_mps": 12.0,
                "cruise_speed_mps": 23.0,
                "headwind_mps": 2.5,
            },
            None,
            set(INTERIOR_HOLE_EXCLUDED_SKUS),
        ),
        (
            "dev_eol_50pct_dcir_allied",
            eol_schema,
            dict(eol_schema.scenario_defaults),
            {"ALLIED"},
            None,
        ),
        (
            "dev_arctic_coldsoak_headwind",
            schema,
            {
                **schema.scenario_defaults,
                "t_amb_c": -5.0,
                "rho_air": 1.31,
                "cold_soak_takeoff": 1.0,
                "headwind_mps": 4.0,
                "gust_u_de_mps": 11.5,
                "payload_kg": 4.1,
            },
            {"ALLIED"},
            None,
        ),
    ]

    scen_outputs: dict[str, dict[str, Any]] = {}
    arm4_results_for_cegis: list[tuple[dict[str, float], StageBResult]] = []

    for scen_name, s_schema, scen_dict, allowed_org, excl_skus in dev_scenarios:
        print(f"\n=== Scenario: {scen_name} ===", flush=True)
        tl = TierLUAVOracle(schema=s_schema)
        th1 = TierH1UAVOracle(schema=s_schema, xfoil_workers=args.xfoil_workers)
        factory = partial(_make_h1_oracle, schema=s_schema, xfoil_workers=args.xfoil_workers)
        base_cfg = StageBConfig(
            total_h1_budget=args.budget,
            n_init_h1=16,
            batch_size=4,
            n_trust_regions=4,
            acqf=winning_acqf,  # type: ignore[arg-type]
            n_stage_c_seeds=120,
            seed=args.seed,
            workers=args.workers,
            allowed_origins=allowed_org,
            excluded_skus=excl_skus,
            anchor_h1_x_norm=anchor_h1_x,
        )

        r_arm1 = run_arm1_fixed_bom(
            schema=s_schema,
            tier_l_oracle=tl,
            tier_h1_oracle=th1,
            scenario=scen_dict,
            total_h1_budget=args.budget,
            n_tier_l_trials=480,
            allowed_origins=allowed_org,
            excluded_skus=excl_skus,
            workers=args.workers,
            h1_oracle_factory=factory,
            seed=args.seed,
        )
        print(f"  arm1_fixed_bom   | HV={r_arm1.hypervolume:,.1f} | feas={r_arm1.feasible_count} | wall={r_arm1.wall_s:.1f}s", flush=True)

        r_arm2 = run_arm2_stage_c_only(
            schema=s_schema,
            stage_c_sampler=sampler,
            tier_l_oracle=tl,
            tier_h1_oracle=th1,
            scenario=scen_dict,
            total_h1_budget=args.budget,
            n_stage_c_samples=200,
            allowed_origins=allowed_org,
            excluded_skus=excl_skus,
            workers=args.workers,
            h1_oracle_factory=factory,
            seed=args.seed,
        )
        print(f"  arm2_stage_c     | HV={r_arm2.hypervolume:,.1f} | feas={r_arm2.feasible_count} | wall={r_arm2.wall_s:.1f}s", flush=True)

        r_arm3a = run_arm3a_cold_turbo(
            schema=s_schema,
            tier_l_oracle=tl,
            tier_h1_oracle=th1,
            scenario=scen_dict,
            config=base_cfg,
            h1_oracle_factory=factory,
        )
        print(f"  arm3a_cold_turbo | HV={r_arm3a.hypervolume:,.1f} | feas={r_arm3a.feasible_count} | wall={r_arm3a.wall_s:.1f}s", flush=True)

        r_arm3b = run_arm3b_corpus_retrieval(
            schema=s_schema,
            tier_l_oracle=tl,
            tier_h1_oracle=th1,
            corpus_df=corpus_df,
            mission_bounds=sampler.mission_bounds,
            scenario=scen_dict,
            config=base_cfg,
            n_retrieved_seeds=32,
            h1_oracle_factory=factory,
        )
        print(f"  arm3b_corpus_ret | HV={r_arm3b.hypervolume:,.1f} | feas={r_arm3b.feasible_count} | wall={r_arm3b.wall_s:.1f}s", flush=True)

        r_arm4 = StageBOptimizer(
            schema=s_schema,
            tier_l_oracle=tl,
            tier_h1_oracle=th1,
            config=base_cfg,
            stage_c_sampler=sampler,
            h1_oracle_factory=factory,
        ).optimize(scenario=scen_dict)
        print(f"  arm4_veriaero    | HV={r_arm4.hypervolume:,.1f} | feas={r_arm4.feasible_count} | unres={r_arm4.unresolved_count} | wall={r_arm4.wall_s:.1f}s", flush=True)

        arm4_results_for_cegis.append((scen_dict, r_arm4))
        scen_outputs[scen_name] = {
            "arm1_fixed_bom": _summarize_arm_result(r_arm1, "arm1_fixed_bom", "fixed_bom"),
            "arm2_stage_c_only": _summarize_arm_result(r_arm2, "arm2_stage_c_only", "zero_shot"),
            "arm3a_cold_turbo": _summarize_arm_result(r_arm3a, "arm3a_cold_turbo", winning_acqf),
            "arm3b_corpus_ret": _summarize_arm_result(r_arm3b, "arm3b_corpus_ret", winning_acqf),
            "arm4_veriaero": _summarize_arm_result(r_arm4, "arm4_veriaero", winning_acqf),
        }

    # 3. AdversarialCornerFalsifier + Live 15-Epoch StageCTrainer.finetune_cegis
    selected_winners: list[DesignIR] = []
    seen_winner_keys: set[str] = set()
    for _, r_arm4 in arm4_results_for_cegis:
        added_here = 0
        for ir in r_arm4.pareto_designs:
            k = design_snap_key(ir)
            if k not in seen_winner_keys:
                seen_winner_keys.add(k)
                selected_winners.append(ir)
                added_here += 1
            if added_here >= 3:
                break
        if len(selected_winners) >= 12:
            break
    selected_winners = selected_winners[:12]

    corners = [
        CornerSpec(corner_id="nominal", overrides=dict(schema.scenario_defaults)),
        CornerSpec(
            corner_id="arctic_cold_soak",
            overrides={"t_amb_c": -10.0, "rho_air": 1.34, "cold_soak_takeoff": 1.0, "gust_u_de_mps": 11.0},
        ),
        CornerSpec(
            corner_id="hot_high_gust",
            overrides={"t_amb_c": 35.0, "rho_air": 1.06, "gust_u_de_mps": 13.5, "headwind_mps": 5.0},
        ),
        CornerSpec(
            corner_id="heavy_payload",
            overrides={"payload_kg": 4.5, "mtow_limit_kg": 25.0, "gust_u_de_mps": 12.0},
        ),
    ]
    falsifier = AdversarialCornerFalsifier(
        schema=schema,
        tier_l_oracle=tier_l,
        tier_h1_oracle=tier_h1,
        mission_bounds=sampler.mission_bounds,
    )
    f_report = falsifier.falsify(
        designs=selected_winners,
        base_scenario=schema.scenario_defaults,
        corners=corners,
        max_h1_checks_per_design=1,
    )
    print(
        f"\n[Check 3: Falsifier] tested={len(selected_winners)} | survived={f_report.survived_count} "
        f"| falsified={f_report.falsified_count} | unresolved={f_report.unresolved_count}",
        flush=True,
    )

    df_fals = f_report.to_cegis_dataframe(schema, sampler.mission_bounds)
    df_arch = _build_stage_b_replay_rows(
        schema,
        sampler.mission_bounds,
        [(sc, res.archive) for sc, res in arm4_results_for_cegis],
    )
    cegis_raw = pd.concat([df_fals, df_arch], ignore_index=True)
    pos_df = cegis_raw[cegis_raw["y_feasible"] == 1]
    neg_df = cegis_raw[cegis_raw["y_feasible"] == 0]
    max_pos = max(2 * len(neg_df), 24)
    if len(pos_df) > max_pos:
        pos_df = pos_df.sample(n=max_pos, random_state=args.seed)
    cegis_df = pd.concat([neg_df, pos_df], ignore_index=True).reset_index(drop=True)

    arctic_scen = {**schema.scenario_defaults, **corners[1].overrides}
    hot_gust_scen = {**schema.scenario_defaults, **corners[2].overrides}
    pre_arctic = _evaluate_zero_shot_tier_l(schema, sampler, tier_l, arctic_scen, n_samples=50, allowed_origins={"ALLIED"}, seed=901)
    pre_hot = _evaluate_zero_shot_tier_l(schema, sampler, tier_l, hot_gust_scen, n_samples=50, allowed_origins={"ALLIED"}, seed=902)

    train_table = CatalogFeatureTable.from_schema(schema, stats=sampler.catalog_stats)
    train_replay_ds = Stage0FlowDataset(
        df=corpus_df,
        schema=schema,
        mission_bounds=sampler.mission_bounds,
        catalog_table=train_table,
        split="train",
    )
    ft_model, ft_meta = StageCCFMModel.load_checkpoint(args.ckpt, map_location=device)
    trainer = StageCTrainer(
        model=ft_model,
        catalog_table=train_table,
        config=StageCTrainConfig(cegis_epochs=8, cegis_lr=5e-5, batch_size=256),
        device=device,
    )
    cegis_ckpt = REPO_ROOT / "outputs" / "stage_b" / "stage_c_cegis_dev.pt"
    ft_hist = trainer.finetune_cegis(
        new_data=cegis_df,
        replay_dataset=train_replay_ds,
        val_dataset=None,
        epochs=8,
        lr=5e-5,
        samples_per_epoch=2048,
        checkpoint_path=cegis_ckpt,
    )
    post_sampler = StageCSampler.from_checkpoint(cegis_ckpt, device=device)
    post_arctic = _evaluate_zero_shot_tier_l(schema, post_sampler, tier_l, arctic_scen, n_samples=50, allowed_origins={"ALLIED"}, seed=901)
    post_hot = _evaluate_zero_shot_tier_l(schema, post_sampler, tier_l, hot_gust_scen, n_samples=50, allowed_origins={"ALLIED"}, seed=902)

    print(
        f"[Check 3: CEGIS 8-ep] new_rows={len(cegis_df)} (pos={int((cegis_df['y_feasible']==1).sum())}, neg={int((cegis_df['y_feasible']==0).sum())}) | "
        f"Arctic pass: {100*pre_arctic['tier_l_pass_rate']:.1f}% -> {100*post_arctic['tier_l_pass_rate']:.1f}% | "
        f"Hot-Gust pass: {100*pre_hot['tier_l_pass_rate']:.1f}% -> {100*post_hot['tier_l_pass_rate']:.1f}%",
        flush=True,
    )

    metrics = {
        "host_provenance": provenance.model_dump(),
        "config": {
            "budget": int(args.budget),
            "acqf_budget": int(args.acqf_budget),
            "workers": int(args.workers),
            "xfoil_workers": int(args.xfoil_workers),
            "seed": int(args.seed),
            "total_wall_s": float(time.perf_counter() - t_all),
        },
        "acqf_micro_ablation": acqf_results,
        "dev_ood_scenarios": scen_outputs,
        "falsifier_and_cegis": {
            "tested_designs": len(selected_winners),
            "survived": int(f_report.survived_count),
            "falsified": int(f_report.falsified_count),
            "unresolved": int(f_report.unresolved_count),
            "falsifier_records": [r.to_summary_dict() for r in f_report.records],
            "cegis_new_rows": int(len(cegis_df)),
            "cegis_pos_rows": int((cegis_df["y_feasible"] == 1).sum()) if len(cegis_df) else 0,
            "cegis_neg_rows": int((cegis_df["y_feasible"] == 0).sum()) if len(cegis_df) else 0,
            "finetune_history": {
                "best_epoch": ft_hist["best_epoch"],
                "final_train_loss": ft_hist["final_train_loss"],
                "wall_time_s": ft_hist["wall_time_s"],
            },
            "pre_cegis_arctic": pre_arctic,
            "post_cegis_arctic": post_arctic,
            "pre_cegis_hot_gust": pre_hot,
            "post_cegis_hot_gust": post_hot,
            "cegis_checkpoint": str(cegis_ckpt),
        },
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _render_dev_gate_plot(metrics, args.out_png)
    print(f"[DONE] Saved {args.out_json} and {args.out_png} in {metrics['config']['total_wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
