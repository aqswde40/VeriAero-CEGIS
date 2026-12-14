"""Train, val-tune, benchmark, and diagnose Stage C DeepSets CFM + Limited-Interval CFG.

Executes exclusively on `train`/`val` splits of `outputs/stage0/stage0_corpus.parquet`
(zero peek at `test` split or `eval_quarantine/`). Saves:
  - `outputs/stage_c/stage_c_v32.pt`
  - `data/stage_c/stage_c_metrics.json`
  - `outputs/diagnostics/stage_c_training_and_samples.png`
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from botorch.utils.multi_objective.hypervolume import Hypervolume

from veriaero.contracts.schema import DesignIR, ProblemSchema
from veriaero.contracts.types import HostProvenance, SolverStatus
from veriaero.physics.tier_l_uav import TierLUAVOracle
from veriaero.stage_c import (
    CatalogFeatureTable,
    Stage0FlowDataset,
    StageCCFMModel,
    StageCModelConfig,
    StageCSampler,
    StageCTrainConfig,
    StageCTrainer,
)

INTERIOR_HOLE_EXCLUDED_SKUS = {
    "CELL_ALLIED_MOLICEL_P45B",
    "CELL_ALLIED_MOLICEL_P42A",
    "MOTOR_LIFT_ALLIED_EPROPELLED_EM4215",
    "ESC_ALLIED_APD_80F3X",
}

DEV_HOLE_EXCLUDED_SKUS = {
    "CELL_ALLIED_SAMSUNG_50S",
    "MOTOR_LIFT_ALLIED_UMAC_5215",
    "ESC_PRC_TMOTOR_FLAME_80HV",
    "MOTOR_CRUISE_ALLIED_MAXON_EC4POLE32",
}

HV_REF_MAX = np.array([80.0, -6500.0, 0.0], dtype=np.float64)
HV_NORM_SCALE = (200.0 - 80.0) * (6500.0 - 500.0) * (1.0 - 0.0)

_EVAL_SCHEMA: ProblemSchema | None = None
_EVAL_ORACLE: TierLUAVOracle | None = None


def _init_eval_worker(schema_json: str) -> None:
    global _EVAL_SCHEMA, _EVAL_ORACLE
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    _EVAL_SCHEMA = ProblemSchema.model_validate_json(schema_json)
    _EVAL_ORACLE = TierLUAVOracle(schema=_EVAL_SCHEMA)


def _eval_single_design(task: tuple[DesignIR, dict[str, float]]) -> dict[str, Any]:
    assert _EVAL_ORACLE is not None
    ir, scen = task
    res = _EVAL_ORACLE.evaluate(ir, scenario=scen, ledger=None)
    return {
        "design_id": ir.design_id,
        "status": res.status.value,
        "objectives": dict(res.objectives),
        "constraints": dict(res.constraints),
        "m_safe": float(res.m_safe) if res.m_safe is not None else float("nan"),
        "compat_ok": bool(ir.metadata.get("compat_ok", True)),
        "selected_skus": dict(ir.selected_skus),
        "x_norm": list(ir.x_norm),
        "failure_reason": res.failure_reason,
    }


def evaluate_designs_tier_l(
    schema: ProblemSchema,
    designs: list[DesignIR],
    scenario: dict[str, float],
    workers: int = 8,
) -> list[dict[str, Any]]:
    """Evaluate a batch of `DesignIR` candidates using `TierLUAVOracle`."""
    tasks = [(ir, scenario) for ir in designs]
    if workers <= 1 or len(tasks) < 16:
        _init_eval_worker(schema.model_dump_json())
        return [_eval_single_design(t) for t in tasks]

    chunk = max(1, min(16, len(tasks) // (workers * 2) or 1))
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_eval_worker,
        initargs=(schema.model_dump_json(),),
    ) as pool:
        return list(pool.map(_eval_single_design, tasks, chunksize=chunk))


def compute_3d_hypervolume(eval_rows: list[dict[str, Any]]) -> tuple[float, float]:
    """Compute exact 3-objective Dominated Hypervolume over RESOLVED_PASS designs."""
    pts: list[list[float]] = []
    for row in eval_rows:
        if row["status"] != SolverStatus.RESOLVED_PASS.value:
            continue
        objs = row["objectives"]
        r_km = float(objs.get("verified_range_km", float("nan")))
        cost = float(objs.get("domestic_bom_cost_usd", float("nan")))
        cold = float(objs.get("cold_oei_margin", float("nan")))
        if not (math.isfinite(r_km) and math.isfinite(cost) and math.isfinite(cold)):
            continue
        vec = [r_km, -cost, cold]
        if vec[0] > HV_REF_MAX[0] and vec[1] > HV_REF_MAX[1] and vec[2] > HV_REF_MAX[2]:
            pts.append(vec)

    if not pts:
        return 0.0, 0.0

    hv = Hypervolume(ref_point=torch.tensor(HV_REF_MAX, dtype=torch.float64))
    val = float(hv.compute(torch.tensor(pts, dtype=torch.float64)))
    return val, val / HV_NORM_SCALE


def summarize_regime_eval(
    schema: ProblemSchema,
    designs: list[DesignIR],
    eval_rows: list[dict[str, Any]],
    telemetry: dict[str, Any],
) -> dict[str, Any]:
    """Summarize Tier-L feasibility, Pareto objectives, diversity, and failure modes."""
    n = len(eval_rows)
    n_pass = sum(1 for r in eval_rows if r["status"] == SolverStatus.RESOLVED_PASS.value)
    n_viol = sum(1 for r in eval_rows if r["status"] == SolverStatus.RESOLVED_VIOLATION.value)
    n_unres = sum(1 for r in eval_rows if r["status"] == SolverStatus.UNRESOLVED_NUMERICAL.value)
    n_compat = sum(1 for r in eval_rows if r["compat_ok"])

    feas_rows = [r for r in eval_rows if r["status"] == SolverStatus.RESOLVED_PASS.value]
    hv_raw, hv_norm = compute_3d_hypervolume(eval_rows)

    def _stats(vals: list[float]) -> dict[str, float] | None:
        if not vals:
            return None
        arr = np.asarray(vals, dtype=float)
        return {
            "min": float(np.min(arr)),
            "median": float(np.median(arr)),
            "mean": float(np.mean(arr)),
            "max": float(np.max(arr)),
        }

    obj_summary = {
        "verified_range_km": _stats([float(r["objectives"]["verified_range_km"]) for r in feas_rows]),
        "domestic_bom_cost_usd": _stats(
            [float(r["objectives"]["domestic_bom_cost_usd"]) for r in feas_rows]
        ),
        "cold_oei_margin": _stats([float(r["objectives"]["cold_oei_margin"]) for r in feas_rows]),
    }

    # Failure-mode breakdown on resolved violations
    tol_map = {c.name: c.tolerance for c in schema.constraints}
    scale_map = {c.name: max(c.m_safe_scale, 1e-9) for c in schema.constraints}
    con_viol_counts: Counter[str] = Counter()
    worst_con_counts: Counter[str] = Counter()
    geom_struct_failed = 0
    electro_oei_failed = 0
    compat_failed = 0

    geom_struct_keys = {
        "mass_excess_kg",
        "stall_cl_margin",
        "maneuver_stress_margin_mpa",
        "gust_stress_margin_mpa",
    }
    electro_keys = {
        "oei_thrust_margin_n",
        "oei_voltage_collapse_margin_w",
        "oei_v_cutoff_margin_v",
        "oei_c_rate_margin_a",
        "oei_temp_margin_c",
        "esc_current_margin_a",
        "cruise_motor_power_margin_w",
    }

    for r in eval_rows:
        if r["status"] != SolverStatus.RESOLVED_VIOLATION.value:
            continue
        violated = [
            (cname, float(val) / scale_map.get(cname, 1.0))
            for cname, val in r["constraints"].items()
            if float(val) > tol_map.get(cname, 1e-6)
        ]
        for cname, _ in violated:
            con_viol_counts[cname] += 1
        if violated:
            worst_name = max(violated, key=lambda pair: pair[1])[0]
            worst_con_counts[worst_name] += 1
        viol_names = {c for c, _ in violated}
        if viol_names & geom_struct_keys:
            geom_struct_failed += 1
        if viol_names & electro_keys:
            electro_oei_failed += 1
        if "compat_violation_count" in viol_names:
            compat_failed += 1

    # Diversity in normalized design space & geometry variables
    x_mat = np.asarray([ir.x_norm for ir in designs], dtype=np.float64)
    if len(x_mat) >= 2:
        diffs = x_mat[:, None, :] - x_mat[None, :, :]
        dists = np.linalg.norm(diffs, axis=-1)
        tri = dists[np.triu_indices(len(x_mat), k=1)]
        pairwise_l2_mean = float(np.mean(tri))
        geom_idx = [v.index for v in schema.variables if v.group == "geometry" and not v.is_derived]
        geom_std_mean = float(np.mean(np.std(x_mat[:, geom_idx], axis=0))) if geom_idx else 0.0
    else:
        pairwise_l2_mean = 0.0
        geom_std_mean = 0.0

    sku_tuples = {tuple(sorted(ir.selected_skus.items())) for ir in designs}
    feas_sku_tuples = {
        tuple(sorted(r["selected_skus"].items())) for r in feas_rows
    }

    return {
        "n_samples": n,
        "tier_l_feasible_count": n_pass,
        "tier_l_feasibility_rate": float(n_pass / max(n, 1)),
        "resolved_violation_count": n_viol,
        "unresolved_numerical_count": n_unres,
        "compat_ok_count": n_compat,
        "compat_ok_rate": float(n_compat / max(n, 1)),
        "hypervolume_raw": hv_raw,
        "hypervolume_norm": hv_norm,
        "unique_sku_tuples": len(sku_tuples),
        "unique_feasible_sku_tuples": len(feas_sku_tuples),
        "diversity_x_norm_pairwise_l2": pairwise_l2_mean,
        "diversity_geom_std_mean": geom_std_mean,
        "feasible_objectives": obj_summary,
        "failure_breakdown": {
            "constraint_violation_counts": dict(con_viol_counts.most_common()),
            "worst_constraint_counts": dict(worst_con_counts.most_common()),
            "geometry_or_struct_failed_designs": geom_struct_failed,
            "electrothermal_or_oei_failed_designs": electro_oei_failed,
            "compat_failed_designs": compat_failed,
        },
        "telemetry": {
            "ode_latency_ms": telemetry["ode_latency_ms"],
            "total_latency_ms": telemetry["total_latency_ms"],
            "nfe_total": telemetry["nfe_total"],
            "nfe_reduction_frac": telemetry["nfe_reduction_frac"],
        },
        "points": [
            {
                "design_id": r["design_id"],
                "status": r["status"],
                "compat_ok": r["compat_ok"],
                "m_safe": r["m_safe"],
                "verified_range_km": r["objectives"].get("verified_range_km"),
                "domestic_bom_cost_usd": r["objectives"].get("domestic_bom_cost_usd"),
                "cold_oei_margin": r["objectives"].get("cold_oei_margin"),
            }
            for r in eval_rows
        ],
    }


def run_val_cfg_sweep(
    schema: ProblemSchema,
    sampler: StageCSampler,
    workers: int = 8,
    n_per_combo: int = 20,
    seed: int = 101,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Sweep `(w, alpha, m_target)` strictly on dev missions & dev catalog holes."""
    t0 = time.perf_counter()
    dev_missions: list[tuple[str, dict[str, float]]] = [
        ("dev_nominal", dict(schema.scenario_defaults)),
        (
            "dev_hot_high_headwind",
            {
                **schema.scenario_defaults,
                "payload_kg": 4.1,
                "mtow_limit_kg": 25.0,
                "t_amb_c": 32.0,
                "rho_air": 1.08,
                "gust_u_de_mps": 11.0,
                "cruise_speed_mps": 24.0,
                "headwind_mps": 4.0,
            },
        ),
        (
            "dev_cool_heavy",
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
        ),
    ]
    dev_holes: list[tuple[str, set[str] | None, set[str] | None]] = [
        ("dev_full", None, None),
        ("dev_allied", {"ALLIED"}, None),
        ("dev_midtier_hole", None, DEV_HOLE_EXCLUDED_SKUS),
    ]

    w_grid = [1.5, 2.0, 2.5]
    alpha_grid = [0.5, 0.6, 0.7]
    m_grid = [0.15, 0.30]

    # Single shared ProcessPoolExecutor across the entire sweep avoids repeated worker spawns
    sweep_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_eval_worker,
        initargs=(schema.model_dump_json(),),
    ) as pool:
        for w_val in w_grid:
            for a_val in alpha_grid:
                for m_val in m_grid:
                    feas_rates: list[float] = []
                    compat_rates: list[float] = []
                    hv_norms: list[float] = []
                    unique_counts: list[int] = []

                    for m_idx, (m_name, scen) in enumerate(dev_missions):
                        for h_idx, (h_name, allowed, excluded) in enumerate(dev_holes):
                            sub_seed = seed + m_idx * 17 + h_idx * 5
                            designs, tel = sampler.sample_designs(
                                schema=schema,
                                scenario=scen,
                                n_samples=n_per_combo,
                                allowed_origins=allowed,
                                excluded_skus=excluded,
                                w=w_val,
                                alpha=a_val,
                                m_target=m_val,
                                seed=sub_seed,
                                design_prefix=f"cfg_{w_val}_{a_val}_{m_val}_{m_name}_{h_name}",
                            )
                            evals = list(pool.map(_eval_single_design, [(ir, scen) for ir in designs]))
                            n_pass = sum(
                                1 for r in evals if r["status"] == SolverStatus.RESOLVED_PASS.value
                            )
                            _, hv_norm = compute_3d_hypervolume(evals)
                            feas_rates.append(n_pass / max(len(evals), 1))
                            compat_rates.append(tel["compat_ok_rate"])
                            hv_norms.append(hv_norm)
                            unique_counts.append(tel["unique_sku_tuples"])

                    mean_feas = float(np.mean(feas_rates))
                    mean_compat = float(np.mean(compat_rates))
                    mean_hv = float(np.mean(hv_norms))
                    score = 0.65 * mean_feas + 0.35 * mean_hv
                    sweep_rows.append(
                        {
                            "w": w_val,
                            "alpha": a_val,
                            "m_target": m_val,
                            "mean_feas_rate": mean_feas,
                            "mean_compat_rate": mean_compat,
                            "mean_hv_norm": mean_hv,
                            "mean_unique_skus": float(np.mean(unique_counts)),
                            "composite_score": score,
                        }
                    )

    sweep_rows.sort(key=lambda r: r["composite_score"], reverse=True)
    winner = dict(sweep_rows[0])
    winner["sweep_wall_time_s"] = time.perf_counter() - t0
    return winner, sweep_rows


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def plot_stage_c_diagnostics(
    history: dict[str, Any],
    metrics: dict[str, Any],
    out_path: Path,
    dpi: int = 200,
) -> Path:
    """Render 3-panel Stage C training, feasibility/CFG, and Pareto diagnostic figure."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#94A3B8",
            "axes.linewidth": 0.9,
        }
    )

    fig = plt.figure(figsize=(16.5, 5.8), dpi=dpi, facecolor="white")
    gs = gridspec.GridSpec(
        1,
        3,
        figure=fig,
        width_ratios=[1.0, 1.05, 1.2],
        wspace=0.28,
        left=0.055,
        right=0.96,
        top=0.80,
        bottom=0.14,
    )

    win = metrics["winning_cfg"]
    lat = metrics["latency_benchmark"]
    fig.suptitle(
        "VeriAero-CEGIS Stage C: DeepSets Catalog-Hole CFM + Limited-Interval Dampened CFG",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.955,
    )
    fig.text(
        0.5,
        0.895,
        (
            f"Params: {metrics['model_params']:,}  |  Best Val Epoch: {history['best_epoch']}/{history['epochs']}  |  "
            f"Winning CFG: (w={win['w']}, α={win['alpha']}, m*={win['m_target']})  |  "
            f"RTX 3080 50-sample ODE: {lat['ode_mean_ms']:.1f} ms (20% NFE cut)"
        ),
        ha="center",
        va="center",
        fontsize=9.3,
        color="#475569",
    )

    # Panel A: Loss curves
    ax_a = fig.add_subplot(gs[0, 0])
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    ax_a.plot(epochs, history["train_loss"], color="#2563EB", lw=2.0, label="Train CFM MSE")
    ax_a.plot(epochs, history["val_loss"], color="#059669", lw=2.0, label="Val EMA MSE (all)")
    ax_a.plot(
        epochs,
        history["val_feas_loss"],
        color="#7C3AED",
        lw=1.6,
        ls="--",
        label="Val EMA MSE (y=1)",
    )
    best_ep = int(history["best_epoch"])
    best_vl = float(history["best_val_loss"])
    ax_a.scatter([best_ep], [best_vl], color="#DC2626", zorder=6, s=52)
    ann_dx = -54 if best_ep > 0.4 * len(epochs) else 16
    ax_a.annotate(
        f"Best Ep {best_ep}\n({best_vl:.4f})",
        xy=(best_ep, best_vl),
        xytext=(ann_dx, 18),
        textcoords="offset points",
        fontsize=8.1,
        fontweight="bold",
        color="#B91C1C",
        arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1.0),
    )
    ax_a.set_title("A. Flow-Matching Training & Val Convergence", loc="left", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax_a.set_xlabel("Epoch", fontsize=9.5, fontweight="bold")
    ax_a.set_ylabel("CFM Velocity MSE", fontsize=9.5, fontweight="bold")
    ax_a.grid(color="#E2E8F0", lw=0.7)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.legend(fontsize=8.2, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    # Panel B: Feasibility Rate across 3 Diagnostic Regimes vs Stage 0 Sobol
    ax_b = fig.add_subplot(gs[0, 1])
    reg_order = [
        ("nominal_full", "Nominal\nFull Catalog"),
        ("ndaa_allied", "NDAA\n(ALLIED-Only)"),
        ("interior_hole", "Unseen\nInterior Hole"),
    ]
    x_pos = np.arange(len(reg_order))
    regimes = metrics["diagnostic_regimes"]
    feas_pct = [100.0 * regimes[k]["tier_l_feasibility_rate"] for k, _ in reg_order]
    compat_pct = [100.0 * regimes[k]["compat_ok_rate"] for k, _ in reg_order]
    sobol_pct = 100.0 * metrics["stage0_sobol_baseline_feas_rate"]

    w_bar = 0.34
    bars_f = ax_b.bar(x_pos - w_bar / 2, feas_pct, width=w_bar, color="#2563EB", label="Tier-L Feasible (%)")
    bars_c = ax_b.bar(x_pos + w_bar / 2, compat_pct, width=w_bar, color="#10B981", alpha=0.88, label="Compat OK (%)")
    ax_b.axhline(sobol_pct, color="#DC2626", ls="--", lw=1.7, label=f"Stage 0 Sobol ({sobol_pct:.2f}%)")

    for b in bars_f:
        h = b.get_height()
        ax_b.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1E40AF")
    for b in bars_c:
        h = b.get_height()
        ax_b.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#047857")

    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels([lbl for _, lbl in reg_order], fontsize=8.8)
    ax_b.set_ylim(0, 114)
    ax_b.set_title("B. Zero-Shot Catalog-Hole Feasibility (n=50)", loc="left", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax_b.set_ylabel("Rate (%)", fontsize=9.5, fontweight="bold")
    ax_b.grid(axis="y", color="#E2E8F0", lw=0.7)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(loc="upper right", fontsize=7.9, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    # Panel C: Pareto scatter (Range vs BOM Cost colored by Cold-OEI margin)
    ax_c = fig.add_subplot(gs[0, 2])
    markers = {"nominal_full": "o", "ndaa_allied": "s", "interior_hole": "^"}
    labels = {"nominal_full": "Nominal", "ndaa_allied": "NDAA", "interior_hole": "Interior Hole"}

    all_colds = [
        float(p["cold_oei_margin"])
        for k, _ in reg_order
        for p in regimes[k]["points"]
        if p["status"] == SolverStatus.RESOLVED_PASS.value and p["cold_oei_margin"] is not None
    ]
    vmin = min(all_colds) if all_colds else -0.2
    vmax = max(all_colds) if all_colds else 0.5
    if abs(vmax - vmin) < 1e-6:
        vmax = vmin + 0.5

    sc_last = None
    for k, _ in reg_order:
        pts_infeas = [
            p
            for p in regimes[k]["points"]
            if p["status"] != SolverStatus.RESOLVED_PASS.value
            and p["verified_range_km"] is not None
            and p["domestic_bom_cost_usd"] is not None
        ]
        if pts_infeas:
            ax_c.scatter(
                [p["domestic_bom_cost_usd"] for p in pts_infeas],
                [p["verified_range_km"] for p in pts_infeas],
                marker="x",
                s=22,
                color="#CBD5E1",
                alpha=0.75,
                zorder=2,
            )

        pts_feas = [
            p
            for p in regimes[k]["points"]
            if p["status"] == SolverStatus.RESOLVED_PASS.value
            and p["verified_range_km"] is not None
            and p["domestic_bom_cost_usd"] is not None
        ]
        if pts_feas:
            sc_last = ax_c.scatter(
                [p["domestic_bom_cost_usd"] for p in pts_feas],
                [p["verified_range_km"] for p in pts_feas],
                c=[p["cold_oei_margin"] for p in pts_feas],
                cmap="viridis",
                vmin=vmin,
                vmax=vmax,
                marker=markers[k],
                s=48,
                edgecolors="#0F172A",
                linewidths=0.6,
                label=f"{labels[k]} (pass={len(pts_feas)})",
                zorder=5,
            )

    ax_c.axhline(80.0, color="#94A3B8", ls=":", lw=1.2)
    ax_c.axvline(6500.0, color="#94A3B8", ls=":", lw=1.2)
    if sc_last is not None:
        cbar = fig.colorbar(sc_last, ax=ax_c, pad=0.02, fraction=0.045)
        cbar.set_label("Cold-OEI Margin", fontsize=8.5, fontweight="bold")
        cbar.ax.tick_params(labelsize=7.8)

    ax_c.set_title("C. Range vs. BOM Cost Across Catalog Holes", loc="left", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax_c.set_xlabel("Domestic BOM Cost (USD)", fontsize=9.5, fontweight="bold")
    ax_c.set_ylabel("Verified Range (km)", fontsize=9.5, fontweight="bold")
    ax_c.grid(color="#E2E8F0", lw=0.7)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.legend(loc="lower right", fontsize=7.9, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def main() -> None:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    parser = argparse.ArgumentParser(description="Train & diagnose VeriAero-CEGIS Stage C")
    parser.add_argument("--schema", type=Path, default=Path("configs/uav25kg_schema.json"))
    parser.add_argument("--corpus", type=Path, default=Path("outputs/stage0/stage0_corpus.parquet"))
    parser.add_argument("--manifest", type=Path, default=Path("data/stage0/stage0_manifest.json"))
    parser.add_argument("--ckpt", type=Path, default=Path("outputs/stage_c/stage_c_v32.pt"))
    parser.add_argument("--metrics", type=Path, default=Path("data/stage_c/stage_c_metrics.json"))
    parser.add_argument(
        "--plot", type=Path, default=Path("outputs/diagnostics/stage_c_training_and_samples.png")
    )
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("Stage C production training requires CUDA (RTX 3080 on C2-WSL2).")

    schema = ProblemSchema.from_json_file(args.schema)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    sobol_df = pd.read_parquet(args.corpus, columns=["sample_phase", "y_feasible"])
    p1_df = sobol_df[sobol_df["sample_phase"] == "global_sobol"]
    sobol_baseline_rate = float(p1_df["y_feasible"].mean()) if len(p1_df) > 0 else 0.0
    table = CatalogFeatureTable.from_schema(schema)

    train_ds = Stage0FlowDataset.from_files(
        args.corpus, args.manifest, schema, split="train", catalog_table=table
    )
    val_ds = Stage0FlowDataset.from_files(
        args.corpus, args.manifest, schema, split="val", catalog_table=table
    )

    mcfg = StageCModelConfig(
        state_dim=schema.dim,
        mission_dim=len(train_ds.mission_keys),
        sku_feat_dim=table.feature_dim,
        n_categories=table.num_categories,
    )
    model = StageCCFMModel(mcfg)
    tcfg = StageCTrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    trainer = StageCTrainer(model=model, catalog_table=table, config=tcfg, device="cuda")
    print(
        f"Training Stage C on {torch.cuda.get_device_name(0)}: "
        f"{model.num_parameters():,} params | train={len(train_ds)} | val={len(val_ds)}"
    )
    history = trainer.fit(train_ds, val_ds, checkpoint_path=args.ckpt)
    print(
        f"Training finished in {history['wall_time_s']:.2f}s | "
        f"best_epoch={history['best_epoch']} | best_val_loss={history['best_val_loss']:.5f}"
    )

    # Val-only CFG hyperparameter sweep
    sampler = StageCSampler(
        model=trainer.ema_model,
        mission_bounds=train_ds.mission_bounds,
        catalog_stats=table.export_stats(),
        device="cuda",
    )
    winning_cfg, sweep_rows = run_val_cfg_sweep(
        schema=schema, sampler=sampler, workers=args.workers, n_per_combo=20, seed=101
    )
    print(
        f"Val CFG sweep finished in {winning_cfg['sweep_wall_time_s']:.2f}s | "
        f"winner=(w={winning_cfg['w']}, alpha={winning_cfg['alpha']}, m_target={winning_cfg['m_target']}) "
        f"| mean_feas={100*winning_cfg['mean_feas_rate']:.1f}% | mean_hv_norm={winning_cfg['mean_hv_norm']:.4f}"
    )

    # Check unbiased_ints=False vs True on dev nominal+ALLIED under winning CFG
    unbiased_check: dict[str, Any] = {}
    for flag in (False, True):
        f_rates: list[float] = []
        c_rates: list[float] = []
        for idx_h, (allowed, excl) in enumerate([(None, None), ({"ALLIED"}, None)]):
            des, tel = sampler.sample_designs(
                schema=schema,
                scenario=schema.scenario_defaults,
                n_samples=50,
                allowed_origins=allowed,
                excluded_skus=excl,
                unbiased_ints=flag,
                w=winning_cfg["w"],
                alpha=winning_cfg["alpha"],
                m_target=winning_cfg["m_target"],
                seed=500 + idx_h,
            )
            ev = evaluate_designs_tier_l(schema, des, dict(schema.scenario_defaults), workers=args.workers)
            f_rates.append(sum(1 for r in ev if r["status"] == SolverStatus.RESOLVED_PASS.value) / len(ev))
            c_rates.append(tel["compat_ok_rate"])
        unbiased_check[str(flag)] = {
            "mean_feas_rate": float(np.mean(f_rates)),
            "mean_compat_rate": float(np.mean(c_rates)),
        }
    best_unbiased_ints = (
        unbiased_check["True"]["mean_feas_rate"] > unbiased_check["False"]["mean_feas_rate"] + 1e-6
    )

    # Save winning CFG & unbiased_ints into final checkpoint metadata
    cfg_params = {
        "w": float(winning_cfg["w"]),
        "alpha": float(winning_cfg["alpha"]),
        "m_target": float(winning_cfg["m_target"]),
        "cfg_t_min": 0.2,
        "cfg_t_max": 0.8,
        "steps": 25,
        "clamp_margin_coeff": 3.5,
        "unbiased_ints": bool(best_unbiased_ints),
    }
    trainer.ema_model.save_checkpoint(
        args.ckpt,
        metadata={
            "cfg_params": cfg_params,
            "val_cfg_sweep_winner": winning_cfg,
            "unbiased_ints_check": unbiased_check,
        },
    )

    # Reload checkpoint cleanly and benchmark RTX 3080 50-sample latency
    eval_sampler = StageCSampler.from_checkpoint(args.ckpt, device="cuda")
    # Warm-up CUDA kernels
    _ = eval_sampler.sample_designs(
        schema=schema, scenario=schema.scenario_defaults, n_samples=50, seed=0
    )
    ode_latencies_ms: list[float] = []
    tot_latencies_ms: list[float] = []
    for k in range(5):
        _, tel_lat = eval_sampler.sample_designs(
            schema=schema, scenario=schema.scenario_defaults, n_samples=50, seed=200 + k
        )
        ode_latencies_ms.append(float(tel_lat["ode_latency_ms"]))
        tot_latencies_ms.append(float(tel_lat["total_latency_ms"]))

    latency_benchmark = {
        "ode_ms_runs": ode_latencies_ms,
        "total_ms_runs": tot_latencies_ms,
        "ode_mean_ms": float(np.mean(ode_latencies_ms)),
        "ode_min_ms": float(np.min(ode_latencies_ms)),
        "ode_max_ms": float(np.max(ode_latencies_ms)),
        "total_mean_ms": float(np.mean(tot_latencies_ms)),
        "total_min_ms": float(np.min(tot_latencies_ms)),
        "total_max_ms": float(np.max(tot_latencies_ms)),
    }

    # Evaluate 3 diagnostic regimes (n=50 each, cost tie-break + rotate_tie_policies=True comparison)
    regimes_spec: list[tuple[str, set[str] | None, set[str] | None]] = [
        ("nominal_full", None, None),
        ("ndaa_allied", {"ALLIED"}, None),
        ("interior_hole", None, INTERIOR_HOLE_EXCLUDED_SKUS),
    ]
    nominal_scen = dict(schema.scenario_defaults)
    diagnostic_regimes: dict[str, Any] = {}
    rotate_comparison: dict[str, Any] = {}

    for r_idx, (r_name, allowed, excluded) in enumerate(regimes_spec):
        designs_c, tel_c = eval_sampler.sample_designs(
            schema=schema,
            scenario=nominal_scen,
            n_samples=50,
            allowed_origins=allowed,
            excluded_skus=excluded,
            tie_break_policy="cost",
            rotate_tie_policies=False,
            seed=700 + r_idx,
            design_prefix=f"diag_{r_name}_cost",
        )
        evals_c = evaluate_designs_tier_l(schema, designs_c, nominal_scen, workers=args.workers)
        diagnostic_regimes[r_name] = summarize_regime_eval(schema, designs_c, evals_c, tel_c)

        designs_rot, tel_rot = eval_sampler.sample_designs(
            schema=schema,
            scenario=nominal_scen,
            n_samples=50,
            allowed_origins=allowed,
            excluded_skus=excluded,
            tie_break_policy="cost",
            rotate_tie_policies=True,
            seed=700 + r_idx,
            design_prefix=f"diag_{r_name}_rot",
        )
        evals_rot = evaluate_designs_tier_l(schema, designs_rot, nominal_scen, workers=args.workers)
        rot_sum = summarize_regime_eval(schema, designs_rot, evals_rot, tel_rot)
        rotate_comparison[r_name] = {
            "cost_only": {
                "feas_rate": diagnostic_regimes[r_name]["tier_l_feasibility_rate"],
                "compat_ok_rate": diagnostic_regimes[r_name]["compat_ok_rate"],
                "hv_raw": diagnostic_regimes[r_name]["hypervolume_raw"],
                "unique_sku_tuples": diagnostic_regimes[r_name]["unique_sku_tuples"],
            },
            "rotate_tie_policies": {
                "feas_rate": rot_sum["tier_l_feasibility_rate"],
                "compat_ok_rate": rot_sum["compat_ok_rate"],
                "hv_raw": rot_sum["hypervolume_raw"],
                "unique_sku_tuples": rot_sum["unique_sku_tuples"],
            },
        }

    # Combined out-of-distribution stress diagnostic (ALLIED + Interior Hole + -20C cold-soak)
    stress_scen = {**nominal_scen, "t_amb_c": -20.0, "cold_soak_takeoff": 1.0}
    stress_designs, stress_tel = eval_sampler.sample_designs(
        schema=schema,
        scenario=stress_scen,
        n_samples=50,
        allowed_origins={"ALLIED"},
        excluded_skus=INTERIOR_HOLE_EXCLUDED_SKUS,
        tie_break_policy="cost",
        rotate_tie_policies=False,
        seed=710,
        design_prefix="diag_stress_cold20",
    )
    stress_evals = evaluate_designs_tier_l(schema, stress_designs, stress_scen, workers=args.workers)
    stress_regimes = {
        "combined_allied_interior_cold20": summarize_regime_eval(
            schema, stress_designs, stress_evals, stress_tel
        )
    }

    metrics_payload: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "schema_id": schema.schema_id,
        "host_provenance": HostProvenance.capture(worker_count=args.workers).model_dump(),
        "checkpoint_path": str(args.ckpt),
        "checkpoint_sha256": _sha256_file(args.ckpt),
        "model_params": model.num_parameters(),
        "model_config": mcfg.to_dict(),
        "train_config": tcfg.to_dict(),
        "train_stats": train_ds.stats_summary(),
        "val_stats": val_ds.stats_summary(),
        "train_history": {
            "epochs": history["epochs"],
            "best_epoch": history["best_epoch"],
            "best_val_loss": history["best_val_loss"],
            "final_train_loss": history["final_train_loss"],
            "wall_time_s": history["wall_time_s"],
            "train_loss": history["train_loss"],
            "val_loss": history["val_loss"],
            "val_feas_loss": history["val_feas_loss"],
        },
        "winning_cfg": {**winning_cfg, "unbiased_ints": best_unbiased_ints},
        "val_cfg_sweep": sweep_rows,
        "unbiased_ints_check": unbiased_check,
        "latency_benchmark": latency_benchmark,
        "stage0_sobol_baseline_feas_rate": sobol_baseline_rate,
        "stage0_corpus_sha256": manifest["files_sha256"],
        "diagnostic_regimes": diagnostic_regimes,
        "stress_regimes_diagnostic": stress_regimes,
        "rotate_tie_policies_comparison": rotate_comparison,
    }

    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    plot_stage_c_diagnostics(history, metrics_payload, args.plot)
    print(f"Saved metrics -> {args.metrics}\nSaved diagnostic plot -> {args.plot}")


if __name__ == "__main__":
    main()
