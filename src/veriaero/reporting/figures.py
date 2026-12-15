"""Publication-grade (>= 300 DPI) matplotlib figure suite for VeriAero-CEGIS v3.2.

Generates the 4 locked Technical Freeze figures using an Okabe-Ito colorblind-safe
palette, >= 10 pt typography legible in a 10-page PDF, and HostProvenance SHA captions.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

from veriaero.reporting.tables import (
    _arm_status_counts,
    _extract_su2_aero,
    _provenance_summary,
    _sig_stars,
    _sorted_arms,
    arm_display_name,
    extract_mcnemar_stats,
    extract_pairwise_stats,
    extract_su2_runs,
    family_display_name,
    load_json_input,
    wilson_ci95,
)

# Okabe-Ito colorblind-safe high-contrast palette
OI_BLUE = "#0072B2"
OI_ORANGE = "#E69F00"
OI_GREEN = "#009E73"
OI_SKY = "#56B4E9"
OI_VERMILION = "#D55E00"
OI_PURPLE = "#CC79A7"
OI_YELLOW = "#F0E442"
INK_DARK = "#1E293B"
INK_MUTED = "#475569"
GRID_COLOR = "#E2E8F0"

ARM_COLORS: dict[str, str] = {
    "arm1_fixed_bom": OI_VERMILION,
    "arm2_stage_c_only": OI_SKY,
    "arm3a_cold_turbo": OI_ORANGE,
    "arm3b_corpus_ret": OI_GREEN,
    "arm4_veriaero": OI_BLUE,
}

PLACARD_COLORS: dict[str, str] = {
    "GREEN": OI_GREEN,
    "AMBER": OI_ORANGE,
    "RED": OI_VERMILION,
}

GATE_COLORS: dict[str, str] = {
    "STRICT_PASS": OI_BLUE,
    "LSB_DAMPED_PASS": OI_GREEN,
    "UNRESOLVED_NUMERICAL": OI_VERMILION,
}


def _rc_context() -> Any:
    return plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 12.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 11.0,
            "xtick.labelsize": 10.0,
            "ytick.labelsize": 10.0,
            "legend.fontsize": 10.0,
            "axes.edgecolor": "#94A3B8",
            "axes.linewidth": 0.9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(colors=INK_DARK)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, color=GRID_COLOR, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)


def _provenance_footer(fig: plt.Figure, *datas: Mapping[str, Any], note: str = "") -> None:
    parts: list[str] = []
    for d in datas:
        p = _provenance_summary(d)
        if p["host_id"] != "UNKNOWN" or p["git_commit"] != "UNKNOWN":
            parts.append(f"{p['host_id']}@{p['git_commit']}")
    unique_parts = list(dict.fromkeys(parts))
    prov_txt = ", ".join(unique_parts) if unique_parts else "provenance unavailable"
    footer = f"HostProvenance: {prov_txt}"
    if note:
        footer = f"{footer}  |  {note}"
    fig.text(
        0.02,
        0.012,
        footer,
        ha="left",
        va="bottom",
        fontsize=10.0,
        color=INK_MUTED,
    )


def _short_regime_label(reg: str) -> str:
    mapping = {
        "dev_nominal_full": "Nominal\nFull",
        "dev_ndaa_allied": "NDAA\nAllied",
        "dev_interior_hole": "Interior\nHole",
        "dev_arctic_coldsoak_10c": "Arctic -10C\nCold-Soak",
        "dev_hot_high_gust": "Hot 35C\nHigh Gust",
    }
    return mapping.get(reg, reg.replace("dev_", "").replace("_", "\n"))


def _render_fig1_cegis(
    cegis_data: Mapping[str, Any],
    out_path: Path,
    dpi: int,
) -> Path:
    eval_comp = cegis_data.get("eval_comparison") or {}
    pre_reg = eval_comp.get("pre_cegis") or {}
    r1_reg = eval_comp.get("round_1") or {}
    post_reg = eval_comp.get("post_cegis") or {}
    regimes = list(dict.fromkeys([*pre_reg.keys(), *r1_reg.keys(), *post_reg.keys()]))
    rounds = cegis_data.get("rounds") or []

    with _rc_context():
        fig = plt.figure(figsize=(12.8, 6.0))
        gs = gridspec.GridSpec(1, 2, width_ratios=[1.55, 1.0], wspace=0.25, bottom=0.16, top=0.84, left=0.065, right=0.975)
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])

        # Panel A: Dev-OOD Pass Rate Lift
        if regimes:
            x = np.arange(len(regimes), dtype=float) * 1.15
            has_r1 = bool(r1_reg)
            w = 0.30 if has_r1 else 0.38
            pre_vals = [100.0 * float((pre_reg.get(r) or {}).get("tier_l_pass_rate", 0.0)) for r in regimes]
            post_vals = [100.0 * float((post_reg.get(r) or {}).get("tier_l_pass_rate", 0.0)) for r in regimes]

            if has_r1:
                r1_vals = [100.0 * float((r1_reg.get(r) or {}).get("tier_l_pass_rate", 0.0)) for r in regimes]
                b0 = ax1.bar(x - w, pre_vals, width=w, color=OI_SKY, edgecolor=INK_DARK, linewidth=0.6, label="Pre-CEGIS", zorder=3)
                b1 = ax1.bar(x, r1_vals, width=w, color=OI_ORANGE, edgecolor=INK_DARK, linewidth=0.6, label="Round 1", zorder=3)
                b2 = ax1.bar(x + w, post_vals, width=w, color=OI_BLUE, edgecolor=INK_DARK, linewidth=0.6, label="Post-CEGIS", zorder=3)
                bar_groups = [(b0, pre_vals), (b1, r1_vals), (b2, post_vals)]
            else:
                b0 = ax1.bar(x - w / 2, pre_vals, width=w, color=OI_SKY, edgecolor=INK_DARK, linewidth=0.6, label="Pre-CEGIS", zorder=3)
                b2 = ax1.bar(x + w / 2, post_vals, width=w, color=OI_BLUE, edgecolor=INK_DARK, linewidth=0.6, label="Post-CEGIS", zorder=3)
                bar_groups = [(b0, pre_vals), (b2, post_vals)]

            for bars, vals in bar_groups:
                for bar, val in zip(bars, vals):
                    ax1.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        val + 1.6,
                        f"{val:.0f}%",
                        ha="center",
                        va="bottom",
                        fontsize=9.6,
                        color=INK_DARK,
                    )

            # Annotate Arctic lift explicitly if present
            for i, r in enumerate(regimes):
                if "arctic" in r.lower():
                    lift = post_vals[i] - pre_vals[i]
                    top_y = max(pre_vals[i], post_vals[i]) + 11.0
                    ax1.annotate(
                        f"{lift:+.0f} pp lift",
                        xy=(x[i] + (w if has_r1 else w / 2), post_vals[i] + 5.5),
                        xytext=(x[i], min(top_y + 4.0, 92.0)),
                        ha="center",
                        fontsize=10.0,
                        fontweight="bold",
                        color=OI_BLUE,
                        bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec=OI_BLUE, lw=1.0),
                    )
                    ax1.hlines(25.0, x[i] - 0.48, x[i] + 0.48, colors=OI_VERMILION, linestyles="--", linewidth=1.4, label="Arctic 25% gate", zorder=4)

            ax1.set_xticks(x)
            ax1.set_xticklabels([_short_regime_label(r) for r in regimes])
        ax1.set_ylim(0, 128)
        ax1.set_ylabel("Zero-Shot Tier-L Pass Rate (%)")
        ax1.set_title("A. Dev-OOD Zero-Shot Feasibility (Pre vs Post CEGIS)")
        ax1.legend(loc="upper center", frameon=True, framealpha=0.95, ncol=2, fontsize=9.8)
        _style_ax(ax1, "y")

        # Panel B: Loss Convergence (epoch curves if present, else round summary)
        has_curves = any(
            isinstance((rnd.get("finetune_history") or {}).get("val_loss"), list)
            and len((rnd.get("finetune_history") or {}).get("val_loss") or []) > 1
            for rnd in rounds
        )
        if has_curves:
            offset = 0
            colors = [OI_ORANGE, OI_BLUE, OI_GREEN]
            for idx, rnd in enumerate(rounds):
                fh = rnd.get("finetune_history") or {}
                tr = fh.get("train_loss") or []
                vl = fh.get("val_loss") or []
                ep = np.arange(1, len(vl) + 1) + offset
                col = colors[idx % len(colors)]
                ridx = rnd.get("round_idx", idx + 1)
                if tr:
                    ax2.plot(np.arange(1, len(tr) + 1) + offset, tr, linestyle="--", color=col, alpha=0.65, linewidth=1.5, label=f"R{ridx} Train")
                if vl:
                    ax2.plot(ep, vl, color=col, linewidth=2.2, label=f"R{ridx} Val")
                    be = int(fh.get("best_epoch", 1))
                    if 1 <= be <= len(vl):
                        ax2.scatter([be + offset], [vl[be - 1]], color=col, edgecolor=INK_DARK, s=70, zorder=5)
                offset += max(len(vl), len(tr))
            y_lo, y_hi = ax2.get_ylim()
            span = max(y_hi - y_lo, 1e-4)
            ax2.set_ylim(y_lo - 0.04 * span, y_hi + 0.36 * span)
            ax2.set_xlabel("Cumulative Fine-Tune Epoch")
            ax2.set_ylabel("CFM MSE Loss")
            ax2.set_title("B. CEGIS Replay Fine-Tune Loss")
            ax2.legend(loc="upper center", frameon=True, framealpha=0.95, ncol=2, fontsize=9.8)
            _style_ax(ax2, "y")
        else:
            r_labels = [f"Round {rnd.get('round_idx', i + 1)}" for i, rnd in enumerate(rounds)] or ["Round 1"]
            rx = np.arange(len(r_labels), dtype=float)
            val_losses = [float((rnd.get("finetune_history") or {}).get("best_val_loss", 0.0)) for rnd in rounds] or [0.0]
            tr_losses = [float((rnd.get("finetune_history") or {}).get("final_train_loss", 0.0)) for rnd in rounds] or [0.0]
            arc_pos = [int(rnd.get("arctic_pos_rows", 0)) for rnd in rounds] or [0]
            arc_neg = [int(rnd.get("arctic_neg_rows", 0)) for rnd in rounds] or [0]

            w2 = 0.30
            ax2.bar(rx - w2 / 2, tr_losses, width=w2, color=OI_SKY, edgecolor=INK_DARK, linewidth=0.6, label="Final Train Loss", zorder=3)
            ax2.bar(rx + w2 / 2, val_losses, width=w2, color=OI_BLUE, edgecolor=INK_DARK, linewidth=0.6, label="Best Val Loss", zorder=3)
            for i in range(len(rx)):
                ax2.text(
                    rx[i],
                    max(tr_losses[i], val_losses[i]) + 0.03,
                    f"Arctic rows:\n+{arc_pos[i]} / -{arc_neg[i]}",
                    ha="center",
                    va="bottom",
                    fontsize=10.0,
                    color=INK_DARK,
                )
            ax2.set_xticks(rx)
            ax2.set_xticklabels(r_labels)
            top_lim = max([*tr_losses, *val_losses, 0.5]) * 1.32
            ax2.set_ylim(0, top_lim)
            ax2.set_ylabel("CFM MSE Loss")
            ax2.set_title("B. CEGIS Fine-Tune Loss & Arctic Harvest")
            ax2.legend(loc="upper right", frameon=True)
            _style_ax(ax2, "y")

        fig.suptitle("Stage C Adversarial CEGIS Retraining Lift on Disjoint Dev-OOD Regimes", fontsize=13.5, fontweight="bold", color=INK_DARK)
        _provenance_footer(fig, cegis_data, note="Dev-only replay (zero eval_quarantine or test-split leakage)")
        fig.savefig(out_path, dpi=dpi, facecolor="white")
        plt.close(fig)
    return out_path


def _render_fig2_ablation(
    ablation_data: Mapping[str, Any],
    stats_data: Mapping[str, Any],
    out_path: Path,
    dpi: int,
) -> Path:
    results = ablation_data.get("results") or {}
    scenarios_meta = ablation_data.get("scenarios_meta") or {}
    scenario_ids = list(results.keys())
    arm_set: set[str] = set()
    for sid in scenario_ids:
        arm_set.update((results.get(sid) or {}).keys())
    arms = _sorted_arms(arm_set)
    pairwise = extract_pairwise_stats(stats_data)

    with _rc_context():
        fig = plt.figure(figsize=(13.2, 6.8))
        gs = gridspec.GridSpec(2, 2, width_ratios=[1.25, 1.0], height_ratios=[1.0, 1.05], wspace=0.28, hspace=0.42, bottom=0.14, top=0.87, left=0.07, right=0.98)
        ax_hv = fig.add_subplot(gs[:, 0])
        ax_status = fig.add_subplot(gs[0, 1])
        ax_fam = fig.add_subplot(gs[1, 1])

        # Panel A: Per-arm Hypervolume distribution + Holm-Bonferroni significance
        hv_by_arm: list[list[float]] = []
        for arm in arms:
            vals = [float((results.get(sid) or {}).get(arm, {}).get("hypervolume", 0.0)) for sid in scenario_ids if arm in (results.get(sid) or {})]
            hv_by_arm.append(vals)

        positions = np.arange(len(arms), dtype=float)
        bp = ax_hv.boxplot(
            hv_by_arm,
            positions=positions,
            widths=0.46,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color=INK_DARK, linewidth=2.0),
            whiskerprops=dict(color=INK_DARK, linewidth=1.2),
            capprops=dict(color=INK_DARK, linewidth=1.2),
            boxprops=dict(linewidth=1.1, edgecolor=INK_DARK),
        )
        rng = np.random.default_rng(42)
        for i, (patch, arm, vals) in enumerate(zip(bp["boxes"], arms, hv_by_arm)):
            col = ARM_COLORS.get(arm, OI_PURPLE)
            patch.set_facecolor(col)
            patch.set_alpha(0.35)
            jitter = rng.uniform(-0.12, 0.12, size=len(vals))
            ax_hv.scatter(
                np.full(len(vals), positions[i]) + jitter,
                np.asarray(vals) / 1000.0,
                color=col,
                edgecolor=INK_DARK,
                linewidth=0.6,
                s=36,
                zorder=4,
            )
            # Re-scale boxplot artist paths to thousands (k) cleanly by plotting raw/1000 instead:
        # Clear and plot cleanly in thousands (k) so box & scatter share exact y units
        ax_hv.clear()
        hv_k = [[v / 1000.0 for v in vals] for vals in hv_by_arm]
        bp = ax_hv.boxplot(
            hv_k,
            positions=positions,
            widths=0.46,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color=INK_DARK, linewidth=2.0),
            whiskerprops=dict(color=INK_DARK, linewidth=1.2),
            capprops=dict(color=INK_DARK, linewidth=1.2),
            boxprops=dict(linewidth=1.1, edgecolor=INK_DARK),
        )
        for i, (patch, arm, vals_k) in enumerate(zip(bp["boxes"], arms, hv_k)):
            col = ARM_COLORS.get(arm, OI_PURPLE)
            patch.set_facecolor(col)
            patch.set_alpha(0.35)
            jitter = rng.uniform(-0.11, 0.11, size=len(vals_k))
            ax_hv.scatter(
                np.full(len(vals_k), positions[i]) + jitter,
                vals_k,
                color=col,
                edgecolor=INK_DARK,
                linewidth=0.6,
                s=38,
                zorder=4,
            )
            med = float(np.median(vals_k)) if vals_k else 0.0
            ax_hv.text(positions[i], -max(1.5, 0.055 * max([max(v) for v in hv_k if v] or [10.0])), f"med\n{med:.1f}k", ha="center", va="top", fontsize=10.0, color=INK_DARK)

        # Holm-Bonferroni significance badges vs Arm 4
        hv_stats = {r["comparator"]: r for r in pairwise if r["metric"] == "hypervolume"}
        max_y = max([max(v) for v in hv_k if v] or [60.0])
        arm4_idx = arms.index("arm4_veriaero") if "arm4_veriaero" in arms else len(arms) - 1
        step_y = max_y * 0.085
        cur_y = max_y * 1.06
        for i, arm in enumerate(arms):
            if arm == "arm4_veriaero":
                continue
            rec = hv_stats.get(arm)
            if rec:
                p_h = rec["wilcoxon_p_holm"] if rec["wilcoxon_p_holm"] is not None else rec["wilcoxon_p"]
                sig = _sig_stars(p_h)
                p_txt = f"p={p_h:.3f}" if (p_h is not None and p_h >= 0.001) else (f"p={p_h:.1e}" if p_h is not None else "p=N/A")
                ax_hv.plot([positions[i], positions[i], positions[arm4_idx], positions[arm4_idx]], [cur_y - step_y * 0.25, cur_y, cur_y, cur_y - step_y * 0.25], color=INK_MUTED, linewidth=1.0)
                ax_hv.text((positions[i] + positions[arm4_idx]) / 2.0, cur_y + step_y * 0.08, f"{sig} ({p_txt})", ha="center", va="bottom", fontsize=10.0, color=INK_DARK)
                cur_y += step_y

        ax_hv.set_ylim(bottom=0.0, top=max(cur_y + step_y * 0.5, max_y * 1.15))
        ax_hv.set_xticks(positions)
        ax_hv.set_xticklabels([arm_display_name(a, short=True) for a in arms])
        ax_hv.set_ylabel("3-D Pareto Hypervolume (x1,000)")
        ax_hv.set_title(f"A. Confirmatory Hypervolume (n={len(scenario_ids)} Scenarios, Holm-Bonferroni)")
        _style_ax(ax_hv, "y")

        # Panel B: Tri-State SolverStatus Breakdown across total H1 calls
        pass_tot, viol_tot, unres_tot = [], [], []
        for arm in arms:
            p_s = v_s = u_s = 0
            for sid in scenario_ids:
                ad = (results.get(sid) or {}).get(arm)
                if isinstance(ad, Mapping):
                    _, p, v, u = _arm_status_counts(ad)
                    p_s += p
                    v_s += v
                    u_s += u
            pass_tot.append(p_s)
            viol_tot.append(v_s)
            unres_tot.append(u_s)

        bx = np.arange(len(arms), dtype=float)
        ax_status.bar(bx, pass_tot, width=0.58, color=OI_GREEN, edgecolor=INK_DARK, linewidth=0.6, label="RESOLVED_PASS", zorder=3)
        ax_status.bar(bx, viol_tot, bottom=pass_tot, width=0.58, color=OI_SKY, edgecolor=INK_DARK, linewidth=0.6, label="RESOLVED_VIOLATION", zorder=3)
        bottom2 = [p + v for p, v in zip(pass_tot, viol_tot)]
        ax_status.bar(bx, unres_tot, bottom=bottom2, width=0.58, color=OI_VERMILION, edgecolor=INK_DARK, linewidth=0.6, label="UNRESOLVED_NUMERICAL", zorder=3)
        for i in range(len(arms)):
            ax_status.text(bx[i], pass_tot[i] / 2.0, str(pass_tot[i]), ha="center", va="center", fontsize=10.0, fontweight="bold", color="white" if pass_tot[i] > 60 else INK_DARK)
        max_tot_calls = max([p + v + u for p, v, u in zip(pass_tot, viol_tot, unres_tot)] or [100])
        ax_status.set_ylim(0, max_tot_calls * 1.40)
        ax_status.set_xticks(bx)
        ax_status.set_xticklabels([arm_display_name(a, short=True) for a in arms])
        ax_status.set_ylabel("Tier-H1 Calls")
        ax_status.set_title("B. Tri-State BudgetLedger Accounting")
        ax_status.legend(loc="upper center", frameon=True, framealpha=0.95, ncol=2, fontsize=9.8)
        _style_ax(ax_status, "y")

        # Panel C: Per-Family Mean Hypervolume
        families = list(dict.fromkeys(str((scenarios_meta.get(sid) or {}).get("family", "unknown")) for sid in scenario_ids))
        fx = np.arange(len(families), dtype=float)
        bw = 0.80 / max(len(arms), 1)
        max_fam_hv = 0.0
        for j, arm in enumerate(arms):
            fam_means = []
            for fam in families:
                f_vals = [
                    float((results.get(sid) or {}).get(arm, {}).get("hypervolume", 0.0)) / 1000.0
                    for sid in scenario_ids
                    if str((scenarios_meta.get(sid) or {}).get("family", "unknown")) == fam
                    and arm in (results.get(sid) or {})
                ]
                fam_means.append(float(np.mean(f_vals)) if f_vals else 0.0)
            if fam_means:
                max_fam_hv = max(max_fam_hv, max(fam_means))
            offset = (j - (len(arms) - 1) / 2.0) * bw
            ax_fam.bar(fx + offset, fam_means, width=bw, color=ARM_COLORS.get(arm, OI_PURPLE), edgecolor=INK_DARK, linewidth=0.5, label=arm_display_name(arm, short=True), zorder=3)
        ax_fam.set_ylim(0, max(max_fam_hv, 1.0) * 1.38)
        ax_fam.set_xticks(fx)
        ax_fam.set_xticklabels([family_display_name(f) for f in families])
        ax_fam.set_ylabel("Mean HV (x1,000)")
        ax_fam.set_title("C. Mean Hypervolume by Shock Family")
        ax_fam.legend(loc="upper center", frameon=True, framealpha=0.95, ncol=3, fontsize=9.8)
        _style_ax(ax_fam, "y")

        fig.suptitle("Held-Out Confirmatory 5-Arm Ablation (n = 12 Quarantined Scenarios)", fontsize=13.5, fontweight="bold", color=INK_DARK)
        _provenance_footer(fig, ablation_data, stats_data, note="Matched Tier-H1 BudgetLedger; UNRESOLVED_NUMERICAL never counted as violation")
        fig.savefig(out_path, dpi=dpi, facecolor="white")
        plt.close(fig)
    return out_path


def _render_fig3_pops(
    pops_data: Mapping[str, Any],
    stats_data: Mapping[str, Any],
    out_path: Path,
    dpi: int,
) -> Path:
    summary = pops_data.get("summary_by_arm") or {}
    by_family = pops_data.get("by_family") or {}
    arms = _sorted_arms(list(summary.keys()))
    families = list(by_family.keys())
    mcnemar = extract_mcnemar_stats(stats_data)
    n_scen = int((pops_data.get("config") or {}).get("n_scenarios", 100))

    with _rc_context():
        fig = plt.figure(figsize=(12.6, 5.8))
        gs = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.28, bottom=0.17, top=0.84, left=0.07, right=0.98)
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])

        # Panel A: Overall Tier-L and Tier-H1 P_ops with 95% Wilson CIs
        x = np.arange(len(arms), dtype=float)
        w = 0.34
        tl_vals, tl_lo, tl_hi = [], [], []
        th_vals, th_lo, th_hi = [], [], []
        for arm in arms:
            ps = summary[arm]
            pl = float(ps.get("p_ops_tier_l", 0.0))
            ci_l = ps.get("p_ops_tier_l_ci95") or wilson_ci95(round(pl * n_scen), n_scen)
            tl_vals.append(100.0 * pl)
            tl_lo.append(100.0 * max(0.0, pl - float(ci_l[0])))
            tl_hi.append(100.0 * max(0.0, float(ci_l[1]) - pl))

            ph = float(ps.get("p_ops_tier_h1", 0.0))
            ci_h = ps.get("p_ops_tier_h1_ci95") or wilson_ci95(round(ph * n_scen), n_scen)
            th_vals.append(100.0 * ph)
            th_lo.append(100.0 * max(0.0, ph - float(ci_h[0])))
            th_hi.append(100.0 * max(0.0, float(ci_h[1]) - ph))

        b1 = ax1.bar(x - w / 2, tl_vals, width=w, yerr=[tl_lo, tl_hi], capsize=4, color=OI_SKY, edgecolor=INK_DARK, linewidth=0.7, error_kw=dict(ecolor=INK_DARK, lw=1.2), label="Tier-L P_ops (95% Wilson CI)", zorder=3)
        b2 = ax1.bar(x + w / 2, th_vals, width=w, yerr=[th_lo, th_hi], capsize=4, color=OI_BLUE, edgecolor=INK_DARK, linewidth=0.7, error_kw=dict(ecolor=INK_DARK, lw=1.2), label="Tier-H1 P_ops (95% Wilson CI)", zorder=3)

        mcn_h1 = {r["comparator"]: r for r in mcnemar if "h1" in r["tier"].lower()}
        mcn_l = {r["comparator"]: r for r in mcnemar if "l" in r["tier"].lower() and "h1" not in r["tier"].lower()}

        for i, arm in enumerate(arms):
            ax1.text(b1[i].get_x() + w / 2, tl_vals[i] + tl_hi[i] + 1.8, f"{tl_vals[i]:.0f}%", ha="center", va="bottom", fontsize=10.0, color=INK_DARK)
            ax1.text(b2[i].get_x() + w / 2, th_vals[i] + th_hi[i] + 1.8, f"{th_vals[i]:.0f}%", ha="center", va="bottom", fontsize=10.0, fontweight="bold", color=OI_BLUE)
            rec = mcn_h1.get(arm) or mcn_l.get(arm)
            if rec and arm != "arm4_veriaero":
                p_v = rec["p_holm"] if rec["p_holm"] is not None else rec["p_raw"]
                if p_v is not None:
                    ax1.text(x[i], 3.0, f"McNemar\np={p_v:.2e}" if p_v < 0.001 else f"McNemar\np={p_v:.3f}", ha="center", va="bottom", fontsize=10.0, color=INK_DARK, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#CBD5E1", alpha=0.9))

        ax1.set_xticks(x)
        ax1.set_xticklabels([arm_display_name(a, short=True) for a in arms])
        ax1.set_ylim(0, 128)
        ax1.set_ylabel("Operational Feasibility P_ops (%)")
        ax1.set_title(f"A. Overall P_ops (n={n_scen}) with 95% Wilson CIs")
        ax1.legend(loc="upper center", frameon=True, framealpha=0.95, ncol=2, fontsize=9.8)
        _style_ax(ax1, "y")

        # Panel B: Per-family Tier-H1 P_ops (grouped bars or heatmap)
        if families and arms:
            fx = np.arange(len(families), dtype=float)
            bw = 0.78 / max(len(arms), 1)
            for j, arm in enumerate(arms):
                fvals = [100.0 * float(((by_family.get(fam) or {}).get(arm) or {}).get("p_ops_tier_h1", 0.0)) for fam in families]
                offset = (j - (len(arms) - 1) / 2.0) * bw
                ax2.bar(fx + offset, fvals, width=bw, color=ARM_COLORS.get(arm, OI_PURPLE), edgecolor=INK_DARK, linewidth=0.6, label=arm_display_name(arm, short=True), zorder=3)
            ax2.set_xticks(fx)
            ax2.set_xticklabels([family_display_name(f).replace(" ", "\n") for f in families])
            ax2.set_ylim(0, 124)
            ax2.set_ylabel("Tier-H1 P_ops (%)")
            ax2.set_title("B. Tier-H1 P_ops Breakdown by Shock Family")
            ax2.legend(loc="upper center", frameon=True, framealpha=0.95, ncol=4, fontsize=9.8)
            _style_ax(ax2, "y")

        fig.suptitle(f"Operational Feasibility Sweep Across {n_scen} Stratified Supply- & Weather-Shock Scenarios", fontsize=13.5, fontweight="bold", color=INK_DARK)
        _provenance_footer(fig, pops_data, stats_data, note="Exact McNemar tests + Holm-Bonferroni FWER vs Arm 4")
        fig.savefig(out_path, dpi=dpi, facecolor="white")
        plt.close(fig)
    return out_path


def _render_fig4_su2(
    su2_data: Mapping[str, Any],
    out_path: Path,
    dpi: int,
) -> Path:
    runs = [_extract_su2_aero(r) for r in extract_su2_runs(su2_data)]

    with _rc_context():
        fig = plt.figure(figsize=(13.2, 6.4))
        gs = gridspec.GridSpec(2, 2, width_ratios=[1.25, 1.0], height_ratios=[1.0, 1.0], wspace=0.28, hspace=0.45, bottom=0.15, top=0.86, left=0.07, right=0.96)
        ax_cd = fig.add_subplot(gs[:, 0])
        ax_yp = fig.add_subplot(gs[0, 1])
        ax_cred = fig.add_subplot(gs[1, 1])

        # Panel A: XFoil vs SU2 CD parity scatter
        paired = [r for r in runs if r["xfoil_cd"] is not None and r["su2_cd"] is not None]
        if paired:
            max_cd = max(max(r["xfoil_cd"], r["su2_cd"]) for r in paired) * 1.15
            min_cd = min(min(r["xfoil_cd"], r["su2_cd"]) for r in paired) * 0.85
            grid_cd = np.linspace(min_cd, max_cd, 100)
            ax_cd.plot(grid_cd, grid_cd, color=INK_DARK, linewidth=1.4, label="1:1 Parity", zorder=1)
            ax_cd.fill_between(grid_cd, 0.90 * grid_cd, 1.10 * grid_cd, color=OI_GREEN, alpha=0.12, label="+-10% Band", zorder=0)
            ax_cd.plot(grid_cd, 1.20 * grid_cd, linestyle="--", color=INK_MUTED, linewidth=1.0, label="+-20% Band", zorder=1)
            ax_cd.plot(grid_cd, 0.80 * grid_cd, linestyle="--", color=INK_MUTED, linewidth=1.0, zorder=1)

            for gate in ("STRICT_PASS", "LSB_DAMPED_PASS", "UNRESOLVED_NUMERICAL"):
                sub = [r for r in paired if r["gate_tier"] == gate]
                if not sub:
                    continue
                is_arm4 = [r["arm"] == "arm4_veriaero" for r in sub]
                for flag, marker, lbl_sfx in ((True, "o", "Arm 4"), (False, "^", "Comparator")):
                    pts = [r for r, a4 in zip(sub, is_arm4) if a4 == flag]
                    if not pts:
                        continue
                    ax_cd.scatter(
                        [r["xfoil_cd"] for r in pts],
                        [r["su2_cd"] for r in pts],
                        c=GATE_COLORS.get(gate, OI_PURPLE),
                        marker=marker,
                        s=65,
                        edgecolor=INK_DARK,
                        linewidth=0.7,
                        label=f"{gate} ({lbl_sfx})",
                        zorder=4,
                    )
            ax_cd.set_xlim(min_cd, max_cd)
            ax_cd.set_ylim(min_cd, max_cd)
        ax_cd.set_xlabel("Tier-H1 XFoil Profile CD (80/20 Free/Tripped)")
        ax_cd.set_ylabel("Tier-H2 SU2 v8.6.0 RANS CD")
        ax_cd.set_title(f"A. Tier-H1 vs Tier-H2 Drag Parity (n={len(runs)} Finalist Runs)")
        ax_cd.legend(loc="upper left", frameon=True, fontsize=10.0)
        _style_ax(ax_cd, "both")

        # Panel B: y+ gate & Convergence Tiers
        yps = [r["mean_yplus"] for r in runs if r["mean_yplus"] is not None]
        if yps:
            ax_yp.hist(yps, bins=min(12, max(5, len(yps) // 2)), color=OI_BLUE, edgecolor=INK_DARK, alpha=0.82, zorder=3)
            ax_yp.axvline(1.5, color=OI_VERMILION, linestyle="--", linewidth=1.8, label="y+ <= 1.5 Gate", zorder=4)
            ax_yp.axvline(float(np.median(yps)), color=OI_GREEN, linestyle="-", linewidth=1.6, label=f"Median={np.median(yps):.2f}", zorder=4)
        n_strict = sum(1 for r in runs if r["gate_tier"] == "STRICT_PASS")
        n_lsb = sum(1 for r in runs if r["gate_tier"] == "LSB_DAMPED_PASS")
        n_unr = sum(1 for r in runs if r["gate_tier"] == "UNRESOLVED_NUMERICAL")
        ax_yp.set_xlabel("Surface Mean y+")
        ax_yp.set_ylabel("Run Count")
        ax_yp.set_title(f"B. Wall y+ & Dual Gate (STRICT={n_strict}, LSB={n_lsb}, UNRES={n_unr})")
        ax_yp.legend(loc="upper center", frameon=True, framealpha=0.95)
        _style_ax(ax_yp, "y")

        # Panel C: CredibilityEvidenceCard Placards & K_max_tilde
        levels = ("GREEN", "AMBER", "RED")
        counts = [sum(1 for r in runs if r["placard_level"] == lvl) for lvl in levels]
        cx = np.arange(len(levels), dtype=float)
        bars = ax_cred.bar(cx, counts, width=0.50, color=[PLACARD_COLORS[l] for l in levels], edgecolor=INK_DARK, linewidth=0.7, zorder=3)
        for bar, c in zip(bars, counts):
            ax_cred.text(bar.get_x() + bar.get_width() / 2.0, c + 0.4, str(c), ha="center", va="bottom", fontsize=11.0, fontweight="bold", color=INK_DARK)
        k_vals = [float(r["k_max_tilde"]) for r in runs if r["k_max_tilde"] is not None]
        k_txt = f"med K_max_tilde = {np.median(k_vals):.3f}" if k_vals else "K_max_tilde N/A"
        ax_cred.set_xticks(cx)
        ax_cred.set_xticklabels(list(levels))
        ax_cred.set_ylim(0, max(counts + [1]) * 1.28)
        ax_cred.set_ylabel("Finalist Cards")
        ax_cred.set_title(f"C. Credibility Placards ({k_txt})", loc="left")
        _style_ax(ax_cred, "y")

        fig.suptitle("Tier-H2 SU2 v8.6.0 RANS Finalist Audit & Credibility Evidence Cards", fontsize=13.5, fontweight="bold", color=INK_DARK)
        _provenance_footer(fig, su2_data, note="Self-assessment ONLY; not NASA certification or FAA airworthiness approval")
        fig.savefig(out_path, dpi=dpi, facecolor="white")
        plt.close(fig)
    return out_path


def render_freeze_figures(
    cegis_data: Mapping[str, Any] | Path | str,
    ablation_data: Mapping[str, Any] | Path | str,
    pops_data: Mapping[str, Any] | Path | str,
    stats_data: Mapping[str, Any] | Path | str,
    su2_data: Mapping[str, Any] | Path | str,
    out_dir: Path | str,
    dpi: int = 300,
) -> list[Path]:
    """Render all 4 publication-grade (>= 300 DPI) Technical Freeze PNG figures."""
    eff_dpi = max(int(dpi), 300)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    c_dict = load_json_input(cegis_data)
    a_dict = load_json_input(ablation_data)
    p_dict = load_json_input(pops_data)
    s_dict = load_json_input(stats_data)
    u_dict = load_json_input(su2_data)

    return [
        _render_fig1_cegis(c_dict, out_path / "fig1_cegis_dev_lift.png", eff_dpi),
        _render_fig2_ablation(a_dict, s_dict, out_path / "fig2_confirmatory_5arm_ablation.png", eff_dpi),
        _render_fig3_pops(p_dict, s_dict, out_path / "fig3_p_ops_100_scenarios.png", eff_dpi),
        _render_fig4_su2(u_dict, out_path / "fig4_su2_finalist_audit.png", eff_dpi),
    ]
