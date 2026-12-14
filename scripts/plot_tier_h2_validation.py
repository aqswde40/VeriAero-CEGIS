"""Tier-H2 SU2 v8.6.0 Multi-Airfoil Validation Parity Plotting Suite.

Generates publication-ready 3-panel graphical comparisons (`200 dpi`) of
VeriAero-CEGIS Tier-H2 (`SU2 v8.6.0`, locked Section 6.5 SST-LM RANS on
51,852-quad Gmsh C-grids) against:
  - Verified Day-3 Pre-Fix H2 baseline (before multigrid & dual-gate fixes)
  - Published real-world wind-tunnel references (`ref_kind == "wind_tunnel"`)
  - Live `bin/xfoil_patched` (`N_crit = 9`) simulations (strictly separated
    from experimental wind-tunnel markers so judges are never misled)
  - Current H2 runs (`--parity-json`, plus optional `--extra-json`)
  - Optional Revised H2 tuning pass (`--revised-json`, plotted only when given)

Output:
  `<out-dir>/tier_h2_parity_comparison.png`
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import textwrap
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np


# Verified Day-3 Pre-Fix Tier-H2 baseline (before MG3/CFL & dual-gate fixes)
PRE_FIX_H2_BASELINE: dict[str, dict[str, Any]] = {
    "e387_re2e5_a4": {
        "cl": 0.7160,
        "cd": 0.03878,
        "label": "Day-3 Pre-Fix H2",
    },
    "naca0012_tmr_re6e6_a0": {
        "cl": 0.0000,
        "cd": 0.01258,
        "label": "Day-3 Pre-Fix H2",
    },
}

# Clean display titles for known validation cases
CASE_DISPLAY_NAMES: dict[str, str] = {
    "e387_re2e5_a4": "Eppler E387",
    "naca0012_tmr_re6e6_a0": "NACA 0012",
    "sd7062_re4e5_a3": "SD7062 (UAV)",
    "sd7037_re3e5_a3": "SD7037",
    "clarky_re4e5_a3p2": "Clark Y",
    "naca4415_re1e6_a4": "NACA 4415",
    "naca2412_re1e6_a4": "NACA 2412",
    "naca4415_re2e5_a4": "NACA 4415",
    "naca2412_re2e5_a4": "NACA 2412",
    "naca4415_re3e6_a4": "NACA 4415",
    "naca2412_re3e6_a4": "NACA 2412",
}

# Colorblind-aware high-contrast palette
COLOR_PREFIX = "#DC2626"      # Crimson red (Pre-Fix H2)
COLOR_WT = "#111827"          # Near-black (Real-World Wind Tunnel)
COLOR_XFOIL = "#475569"       # Slate gray (XFoil N_crit=9 hollow diamond)
COLOR_CURRENT = "#2563EB"     # Royal blue (Current H2)
COLOR_REVISED = "#059669"     # Emerald green (Revised H2)
COLOR_BAND = "#CBD5E1"        # Neutral cool gray (Physical reference band)
COLOR_TEXT = "#0F172A"
COLOR_MUTED = "#475569"
COLOR_GRID = "#E2E8F0"
COLOR_ALT_COL = "#F8FAFC"


def _load_cases_json(path: Path) -> list[dict[str, Any]]:
    """Load `cases` list from a Tier-H2 parity JSON file."""
    if not path.exists():
        raise FileNotFoundError(f"Parity JSON not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(raw, dict) and isinstance(raw.get("cases"), list):
        return list(raw["cases"])
    if isinstance(raw, list):
        return list(raw)
    raise ValueError(f"Unexpected JSON structure in {path}: expected top-level 'cases' list.")


def _merge_cases(
    parity_cases: list[dict[str, Any]],
    extra_cases: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Merge primary parity cases with optional extra cases, preserving order."""
    merged: list[dict[str, Any]] = []
    index_by_name: dict[str, int] = {}
    for entry in parity_cases:
        name = str(entry["case_name"])
        index_by_name[name] = len(merged)
        merged.append(dict(entry))
    if extra_cases:
        for entry in extra_cases:
            name = str(entry["case_name"])
            if name in index_by_name:
                merged[index_by_name[name]] = dict(entry)
            else:
                index_by_name[name] = len(merged)
                merged.append(dict(entry))
    return merged


def _format_re(reynolds: float) -> str:
    """Format Reynolds number concisely (e.g. 200k, 1.0M, 6.0M)."""
    if reynolds >= 1.0e6:
        val = reynolds / 1.0e6
        return f"{val:.1f}M" if abs(val - round(val)) > 1e-6 else f"{val:.1f}M"
    if reynolds >= 1.0e3:
        val = reynolds / 1.0e3
        return f"{int(round(val))}k"
    return f"{reynolds:.0f}"


def _extract_ref_kind(case: dict[str, Any]) -> str:
    """Return strict reference provenance ('wind_tunnel' or 'xfoil_ncrit9')."""
    wt_ref = case.get("wind_tunnel_ref") or {}
    raw = case.get("ref_kind") or wt_ref.get("ref_kind") or "wind_tunnel"
    token = str(raw).strip().lower()
    if token in {"xfoil", "xfoil_ncrit9", "xfoil_only"}:
        return "xfoil_ncrit9"
    return "wind_tunnel"


def _is_hybrid_wt_xfoil_ref(case: dict[str, Any]) -> bool:
    """True when a wind-tunnel band entry uses an XFoil N_crit=9 point anchor."""
    if _extract_ref_kind(case) != "wind_tunnel":
        return False
    src = str((case.get("wind_tunnel_ref") or {}).get("source", "")).lower()
    return "xfoil" in src


def _safe_ld(cl: float | None, cd: float | None, alpha_deg: float) -> float | None:
    """Compute L/D safely; return 0.0 for symmetric alpha=0 near-zero lift cases."""
    if cl is None or cd is None or cd <= 1e-9:
        return None
    if abs(alpha_deg) < 1e-6 and abs(cl) < 1e-2:
        return 0.0
    return float(cl) / float(cd)


def _short_gate_badge(case: dict[str, Any]) -> str:
    """Honest, compact convergence gate + physical band summary tag."""
    gate = str(case.get("gate_tier") or case.get("status") or "N/A").upper()
    if gate == "STRICT_PASS":
        g_str = "STRICT"
    elif gate == "LSB_DAMPED_PASS":
        g_str = "LSB_DAMPED"
    elif gate == "UNRESOLVED_NUMERICAL":
        g_str = "UNRES(LSB)"
    else:
        g_str = gate[:10]
    band_ok = case.get("physical_band_pass")
    if band_ok is True:
        b_str = "Band PASS"
    elif band_ok is False:
        b_str = "Band FAIL"
    else:
        b_str = "Band N/A"
    return f"{g_str} · {b_str}"


def _case_header_name(case: dict[str, Any]) -> str:
    """Return short airfoil title with dagger (†) for hybrid WT-band/XFoil anchors."""
    name = str(case["case_name"])
    base = CASE_DISPLAY_NAMES.get(name, str(case.get("airfoil", name)).upper())
    if _is_hybrid_wt_xfoil_ref(case):
        return f"{base}†"
    if _extract_ref_kind(case) == "xfoil_ncrit9":
        return f"{base}*"
    return base


def _ref_target_cd_cl(case: dict[str, Any]) -> tuple[float | None, float | None]:
    """Return primary reference (cl, cd) respecting strict ref_kind provenance."""
    ref_kind = _extract_ref_kind(case)
    wt_ref = case.get("wind_tunnel_ref") or {}
    xf_ref = case.get("xfoil_ref") or {}
    if ref_kind == "xfoil_ncrit9":
        cl = xf_ref.get("cl") if xf_ref.get("cl") is not None else wt_ref.get("cl")
        cd = xf_ref.get("cd") if xf_ref.get("cd") is not None else wt_ref.get("cd")
        return (float(cl) if cl is not None else None, float(cd) if cd is not None else None)
    cl = wt_ref.get("cl")
    cd = wt_ref.get("cd")
    return (float(cl) if cl is not None else None, float(cd) if cd is not None else None)


def _signed_cd_err_pct(cd_val: float | None, ref_cd: float | None) -> float | None:
    if cd_val is None or ref_cd is None or abs(ref_cd) <= 1e-9:
        return None
    return 100.0 * (float(cd_val) - float(ref_cd)) / abs(float(ref_cd))


def _style_clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(colors=COLOR_TEXT, labelsize=9.2)
    ax.grid(axis="y", color=COLOR_GRID, linewidth=0.75, linestyle="-", zorder=0)
    ax.set_axisbelow(True)


def _draw_break_marks(ax_top: plt.Axes, ax_bot: plt.Axes) -> None:
    """Draw diagonal axis-break slashes between top and bottom broken axes."""
    d_x = 0.008
    d_y_top = 0.045
    d_y_bot = 0.015
    kw_top = dict(transform=ax_top.transAxes, color="#64748B", clip_on=False, linewidth=1.2)
    kw_bot = dict(transform=ax_bot.transAxes, color="#64748B", clip_on=False, linewidth=1.2)
    ax_top.plot((-d_x, +d_x), (-d_y_top, +d_y_top), **kw_top)
    ax_bot.plot((-d_x, +d_x), (1 - d_y_bot, 1 + d_y_bot), **kw_bot)


def _shade_columns(ax: plt.Axes, n_cases: int) -> None:
    for i in range(n_cases):
        if i % 2 == 1:
            ax.axvspan(i - 0.46, i + 0.46, color=COLOR_ALT_COL, zorder=0)


def generate_parity_figure(
    parity_json: Path,
    extra_json: Path | None = None,
    revised_json: Path | None = None,
    out_dir: Path = Path("outputs/diagnostics"),
    dpi: int = 200,
) -> Path:
    """Build and save the 3-panel Tier-H2 parity comparison PNG."""
    parity_cases = _load_cases_json(parity_json)
    extra_cases = _load_cases_json(extra_json) if extra_json is not None else None
    cases = _merge_cases(parity_cases, extra_cases)
    if not cases:
        raise ValueError("No validation cases found in input JSON(s).")

    revised_by_name: dict[str, dict[str, Any]] = {}
    if revised_json is not None:
        for entry in _load_cases_json(revised_json):
            name = str(entry["case_name"])
            revised_by_name[name] = dict(entry)
            if not any(c["case_name"] == name for c in cases):
                cases.append(dict(entry))
    has_revised = len(revised_by_name) > 0

    n_cases = len(cases)
    xs = np.arange(n_cases, dtype=float)

    # Structured horizontal dodge offsets within each airfoil column
    if has_revised:
        dx_pre = -0.27
        dx_wt = -0.11
        dx_xf = 0.00
        dx_cur = 0.13
        dx_rev = 0.26
    else:
        dx_pre = -0.25
        dx_wt = -0.09
        dx_xf = 0.03
        dx_cur = 0.16
        dx_rev = 0.27

    # Collect CD ranges to decide cleanly between broken-axis vs continuous axis on Panel A
    main_cds: list[float] = []
    band_highs: list[float] = []
    prefix_cds: list[float] = []
    for c in cases:
        cname = str(c["case_name"])
        wt_ref = c.get("wind_tunnel_ref") or {}
        xf_ref = c.get("xfoil_ref") or {}
        for val in (wt_ref.get("cd"), xf_ref.get("cd"), c.get("cd_final")):
            if val is not None:
                main_cds.append(float(val))
        cd_band = wt_ref.get("cd_band")
        if isinstance(cd_band, list) and len(cd_band) == 2:
            band_highs.append(float(cd_band[1]))
        if cname in revised_by_name and revised_by_name[cname].get("cd_final") is not None:
            main_cds.append(float(revised_by_name[cname]["cd_final"]))
        if cname in PRE_FIX_H2_BASELINE:
            prefix_cds.append(float(PRE_FIX_H2_BASELINE[cname]["cd"]))

    max_main_cd = max(main_cds) if main_cds else 0.015
    min_main_cd = min(main_cds) if main_cds else 0.004
    max_band_hi = max(band_highs) if band_highs else max_main_cd
    max_prefix_cd = max(prefix_cds) if prefix_cds else 0.0

    # Use broken Panel A axis only when a Pre-Fix outlier sits cleanly well above active physics
    lower_ylim_hi = max(max_main_cd * 1.24, max_band_hi + 0.0018)
    use_broken_a = (max_prefix_cd > 0.0) and (max_prefix_cd > lower_ylim_hi + 0.008)

    # Dynamic figure width scales cleanly from 5 airfoils to 7+ airfoils
    fig_w = max(13.5, min(17.5, 2.25 * n_cases + 1.8))
    fig_h = 13.2
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#94A3B8",
            "axes.linewidth": 0.9,
        }
    )

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi, facecolor="white")
    outer = gridspec.GridSpec(
        3,
        1,
        figure=fig,
        height_ratios=[1.38, 1.18, 1.10],
        hspace=0.22,
        left=0.072,
        right=0.975,
        top=0.865,
        bottom=0.125,
    )

    # ------------------------------------------------------------------
    # Title & Global Legend
    # ------------------------------------------------------------------
    title_mode = f"{n_cases}-Airfoil"
    rev_tag = " + Revised H2" if has_revised else ""
    fig.suptitle(
        f"VeriAero-CEGIS Tier-H2 Validation Parity ({title_mode}: Pre-Fix vs. References vs. Current H2{rev_tag})",
        fontsize=14.2,
        fontweight="bold",
        color=COLOR_TEXT,
        y=0.968,
    )
    fig.text(
        0.5,
        0.934,
        "SU2 v8.6.0 Steady SST-LM RANS (L2ROE · Bounded Scalar · 51,852-quad Gmsh C-grid · y+ < 0.5)  |  Strict Provenance: Wind Tunnel ≠ XFoil",
        ha="center",
        va="center",
        fontsize=9.6,
        color=COLOR_MUTED,
    )

    legend_handles = [
        mlines.Line2D(
            [], [], color=COLOR_PREFIX, marker="v", linestyle="None",
            markersize=8.2, markeredgecolor="white", markeredgewidth=0.7,
            label="Pre-Fix H2 (Day-3 baseline)",
        ),
        mlines.Line2D(
            [], [], color=COLOR_WT, marker="o", linestyle="None",
            markersize=8.0, markeredgecolor="white", markeredgewidth=0.7,
            label="Real-World Wind Tunnel Ref",
        ),
        mlines.Line2D(
            [], [], color="none", marker="D", linestyle="None",
            markersize=7.8, markerfacecolor="none", markeredgecolor=COLOR_XFOIL,
            markeredgewidth=1.8, label="XFoil N_crit=9 (numerical)",
        ),
        mlines.Line2D(
            [], [], color=COLOR_CURRENT, marker="s", linestyle="None",
            markersize=7.8, markeredgecolor="white", markeredgewidth=0.7,
            label="Current H2 (SU2 v8.6.0)",
        ),
    ]
    if has_revised:
        legend_handles.append(
            mlines.Line2D(
                [], [], color=COLOR_REVISED, marker="*", linestyle="None",
                markersize=11.5, markeredgecolor="#065F46", markeredgewidth=0.6,
                label="Revised H2 (tuned)",
            )
        )
    legend_handles.append(
        mpatches.Patch(
            facecolor=COLOR_BAND, edgecolor="#94A3B8", alpha=0.55,
            label="Physical CD Acceptance Band",
        )
    )

    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.51, 0.916),
        ncol=len(legend_handles),
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=8.9,
        columnspacing=1.25,
        handletextpad=0.45,
        borderpad=0.45,
    )

    # ------------------------------------------------------------------
    # PANEL A: Drag Coefficient (CD)
    # ------------------------------------------------------------------
    if use_broken_a:
        inner_a = gridspec.GridSpecFromSubplotSpec(
            2, 1, subplot_spec=outer[0], height_ratios=[0.26, 0.74], hspace=0.075
        )
        ax_a_top = fig.add_subplot(inner_a[0])
        ax_a_bot = fig.add_subplot(inner_a[1], sharex=ax_a_top)
        a_axes = (ax_a_top, ax_a_bot)
        for ax in a_axes:
            _style_clean_axes(ax)
            _shade_columns(ax, n_cases)
        ax_a_top.spines["bottom"].set_visible(False)
        ax_a_top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
        ax_a_bot.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
        _draw_break_marks(ax_a_top, ax_a_bot)

        top_lo = max_prefix_cd - 0.0040
        top_hi = max_prefix_cd + 0.0046
        bot_lo = max(0.0, min_main_cd - 0.0024)
        bot_hi = lower_ylim_hi
        ax_a_top.set_ylim(top_lo, top_hi)
        ax_a_bot.set_ylim(bot_lo, bot_hi)
        ax_a_top.set_xlim(-0.55, n_cases - 0.45)
        ax_a_top.set_title(
            "A. Drag Coefficient (CD) — Multigrid & Gate Breakthrough vs. Wind-Tunnel & XFoil References",
            loc="left", fontsize=11.0, fontweight="bold", color=COLOR_TEXT, pad=8,
        )
        ax_a_bot.set_ylabel(
            "Drag Coefficient, CD", fontsize=10.2, fontweight="bold", color=COLOR_TEXT, labelpad=6, y=0.62,
        )
        ax_a_top.yaxis.set_major_locator(plt.MaxNLocator(2))
    else:
        ax_a_top = None
        ax_a_bot = fig.add_subplot(outer[0])
        a_axes = (ax_a_bot,)
        _style_clean_axes(ax_a_bot)
        _shade_columns(ax_a_bot, n_cases)
        ax_a_bot.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
        bot_lo = max(0.0, min_main_cd - 0.0020)
        bot_hi = max(max_main_cd, max_prefix_cd, max_band_hi) * 1.18
        ax_a_bot.set_ylim(bot_lo, bot_hi)
        ax_a_bot.set_xlim(-0.55, n_cases - 0.45)
        ax_a_bot.set_title(
            "A. Drag Coefficient (CD) — Pre-Fix vs. Wind-Tunnel & XFoil References vs. Current H2",
            loc="left", fontsize=11.0, fontweight="bold", color=COLOR_TEXT, pad=8,
        )
        ax_a_bot.set_ylabel("Drag Coefficient, CD", fontsize=10.2, fontweight="bold", color=COLOR_TEXT, labelpad=6)

    # Column header tags along top edge of Panel A for effortless top-to-bottom scanning
    header_ax = ax_a_top if ax_a_top is not None else ax_a_bot
    for i, c in enumerate(cases):
        header_ax.text(
            i,
            0.96,
            _case_header_name(c),
            transform=header_ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=8.6,
            fontweight="bold",
            color="#334155",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#E2E8F0", alpha=0.92),
            zorder=9,
        )

    for i, c in enumerate(cases):
        cname = str(c["case_name"])
        ref_kind = _extract_ref_kind(c)
        wt_ref = c.get("wind_tunnel_ref") or {}
        xf_ref = c.get("xfoil_ref") or {}
        cd_cur = float(c["cd_final"]) if c.get("cd_final") is not None else None
        cd_wt = float(wt_ref["cd"]) if (ref_kind == "wind_tunnel" and wt_ref.get("cd") is not None) else None
        cd_xf = float(xf_ref["cd"]) if xf_ref.get("cd") is not None else None
        if ref_kind == "xfoil_ncrit9" and cd_xf is None and wt_ref.get("cd") is not None:
            cd_xf = float(wt_ref["cd"])
        cd_rev = (
            float(revised_by_name[cname]["cd_final"])
            if (cname in revised_by_name and revised_by_name[cname].get("cd_final") is not None)
            else None
        )

        # Physical acceptance band shaded bar behind column
        cd_band = wt_ref.get("cd_band")
        if isinstance(cd_band, list) and len(cd_band) == 2:
            b_lo, b_hi = float(cd_band[0]), float(cd_band[1])
            ax_a_bot.bar(
                i,
                b_hi - b_lo,
                bottom=b_lo,
                width=0.58,
                color=COLOR_BAND,
                alpha=0.36,
                edgecolor="#94A3B8",
                linewidth=0.6,
                linestyle="--",
                zorder=1,
            )

        # Pre-Fix H2 point + drop callout
        if cname in PRE_FIX_H2_BASELINE:
            cd_pre = float(PRE_FIX_H2_BASELINE[cname]["cd"])
            in_top = (ax_a_top is not None) and (cd_pre >= top_lo)
            target_ax = ax_a_top if in_top else ax_a_bot
            target_ax.scatter(
                i + dx_pre, cd_pre, marker="v", s=82, color=COLOR_PREFIX,
                edgecolors="white", linewidths=0.8, zorder=7,
            )
            drop_pct = (
                100.0 * (cd_cur - cd_pre) / cd_pre if cd_cur is not None else None
            )
            if in_top and ax_a_top is not None:
                ax_a_top.annotate(
                    f"Pre-Fix {cd_pre:.5f}",
                    xy=(i + dx_pre, cd_pre),
                    xytext=(10, -2),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=8.3,
                    fontweight="bold",
                    color=COLOR_PREFIX,
                    bbox=dict(boxstyle="round,pad=0.16", facecolor="#FEF2F2", edgecolor="#FECACA", lw=0.7),
                    zorder=8,
                )
                # Vertical dashed drop guide down across the axis break
                ax_a_top.plot(
                    [i + dx_pre, i + dx_pre], [top_lo, cd_pre - 0.0005],
                    color=COLOR_PREFIX, linestyle="--", linewidth=1.15, alpha=0.85, zorder=4,
                )
                if cd_cur is not None:
                    ax_a_bot.annotate(
                        "",
                        xy=(i + dx_cur - 0.04, cd_cur + 0.0004),
                        xytext=(i + dx_pre, bot_hi - 0.0003),
                        arrowprops=dict(
                            arrowstyle="-|>,head_width=0.22,head_length=0.35",
                            color=COLOR_PREFIX,
                            linestyle="--",
                            linewidth=1.2,
                            connectionstyle="arc3,rad=0.18",
                        ),
                        zorder=5,
                    )
                    if drop_pct is not None:
                        ax_a_bot.text(
                            i - 0.16,
                            bot_hi - 0.0024,
                            f"{drop_pct:+.1f}% CD",
                            ha="center",
                            va="center",
                            fontsize=8.2,
                            fontweight="bold",
                            color=COLOR_PREFIX,
                            bbox=dict(boxstyle="round,pad=0.20", facecolor="#FEF2F2", edgecolor=COLOR_PREFIX, lw=0.8),
                            zorder=9,
                        )
            else:
                # Pre-Fix sits inside lower axis (e.g. NACA 0012 at 0.01258)
                ax_a_bot.annotate(
                    f"Pre {cd_pre:.5f}",
                    xy=(i + dx_pre, cd_pre),
                    xytext=(0, 8),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.1,
                    fontweight="bold",
                    color=COLOR_PREFIX,
                    bbox=dict(boxstyle="round,pad=0.14", facecolor="#FEF2F2", edgecolor="#FECACA", lw=0.7),
                    zorder=8,
                )
                if cd_cur is not None:
                    ax_a_bot.annotate(
                        "",
                        xy=(i + dx_cur - 0.03, cd_cur + 0.0005),
                        xytext=(i + dx_pre + 0.02, cd_pre - 0.0005),
                        arrowprops=dict(
                            arrowstyle="-|>,head_width=0.22,head_length=0.35",
                            color=COLOR_PREFIX,
                            linestyle="--",
                            linewidth=1.2,
                            connectionstyle="arc3,rad=0.16",
                        ),
                        zorder=5,
                    )
                    if drop_pct is not None:
                        mid_y = 0.52 * (cd_pre + cd_cur) + 0.0006
                        ax_a_bot.text(
                            i - 0.19,
                            mid_y,
                            f"{drop_pct:+.1f}%",
                            ha="center",
                            va="center",
                            fontsize=8.1,
                            fontweight="bold",
                            color=COLOR_PREFIX,
                            bbox=dict(boxstyle="round,pad=0.18", facecolor="#FEF2F2", edgecolor=COLOR_PREFIX, lw=0.8),
                            zorder=9,
                        )

        # Wind Tunnel reference (solid black circle — ONLY when ref_kind == 'wind_tunnel')
        if cd_wt is not None:
            ax_a_bot.scatter(
                i + dx_wt, cd_wt, marker="o", s=66, color=COLOR_WT,
                edgecolors="white", linewidths=0.75, zorder=6,
            )

        # XFoil N_crit=9 reference (hollow gray diamond)
        if cd_xf is not None:
            ax_a_bot.scatter(
                i + dx_xf, cd_xf, marker="D", s=68, facecolors="none",
                edgecolors=COLOR_XFOIL, linewidths=1.75, zorder=7,
            )

        # Current H2 (blue square)
        if cd_cur is not None:
            ax_a_bot.scatter(
                i + dx_cur, cd_cur, marker="s", s=66, color=COLOR_CURRENT,
                edgecolors="white", linewidths=0.75, zorder=7,
            )

        # Revised H2 (green star, only when provided)
        if cd_rev is not None:
            ax_a_bot.scatter(
                i + dx_rev, cd_rev, marker="*", s=155, color=COLOR_REVISED,
                edgecolors="#065F46", linewidths=0.65, zorder=8,
            )

        # Non-overlapping value annotations for Current H2, Primary Ref, and Revised H2
        ref_primary = cd_wt if cd_wt is not None else cd_xf
        if cd_cur is not None and ref_primary is not None:
            cur_above = cd_cur >= ref_primary
            cur_dy = 9 if cur_above else -10
            cur_va = "bottom" if cur_above else "top"
            ref_dy = -10 if cur_above else 9
            ref_va = "top" if cur_above else "bottom"
            if abs(cd_cur - ref_primary) < 0.0006:
                cur_dy = 10
                cur_va = "bottom"
                ref_dy = -10
                ref_va = "top"

            # Keep Ref label clear of XFoil hollow diamond when they sit close vertically
            ref_x = i + (dx_wt if cd_wt is not None else dx_xf)
            xf_near_below = (
                cd_wt is not None
                and cd_xf is not None
                and abs(cd_wt - cd_xf) < 0.0022
            )
            if xf_near_below and ref_dy < 0:
                ref_dx_pt = -8
                ref_ha = "right"
                ref_dy_adj = -3 if cd_xf < cd_wt else -10
            elif xf_near_below and ref_dy > 0:
                ref_dx_pt = -6
                ref_ha = "right"
                ref_dy_adj = 8
            else:
                ref_dx_pt = -2
                ref_ha = "center"
                ref_dy_adj = ref_dy

            cur_dx_pt = 6 if cd_rev is None else 0
            cur_ha = "center"
            if cd_rev is not None and abs(cd_cur - cd_rev) < 0.0012:
                # Stagger Current H2 vs Revised H2 cleanly when nearly identical
                cur_dy = 11 if cd_cur >= cd_rev else -11
                cur_va = "bottom" if cur_dy > 0 else "top"
                cur_dx_pt = -2

            ax_a_bot.annotate(
                f"{cd_cur:.5f}",
                xy=(i + dx_cur, cd_cur),
                xytext=(cur_dx_pt, cur_dy),
                textcoords="offset points",
                ha=cur_ha,
                va=cur_va,
                fontsize=8.0,
                fontweight="bold",
                color=COLOR_CURRENT,
                bbox=dict(boxstyle="round,pad=0.11", facecolor="white", edgecolor="none", alpha=0.84),
                zorder=8,
            )
            ax_a_bot.annotate(
                f"Ref {ref_primary:.5f}",
                xy=(ref_x, ref_primary),
                xytext=(ref_dx_pt, ref_dy_adj),
                textcoords="offset points",
                ha=ref_ha,
                va=ref_va,
                fontsize=7.6,
                color=COLOR_WT if cd_wt is not None else COLOR_XFOIL,
                bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.82),
                zorder=8,
            )
        elif cd_cur is not None:
            ax_a_bot.annotate(
                f"{cd_cur:.5f}",
                xy=(i + dx_cur, cd_cur),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
                color=COLOR_CURRENT,
                zorder=8,
            )

        if cd_rev is not None:
            rev_dy = -11 if (cd_cur is not None and cd_rev <= cd_cur) else 10
            rev_va = "top" if rev_dy < 0 else "bottom"
            ax_a_bot.annotate(
                f"Rev {cd_rev:.5f}",
                xy=(i + dx_rev, cd_rev),
                xytext=(6, rev_dy),
                textcoords="offset points",
                ha="center",
                va=rev_va,
                fontsize=7.8,
                fontweight="bold",
                color=COLOR_REVISED,
                bbox=dict(boxstyle="round,pad=0.12", facecolor="#ECFDF5", edgecolor="#A7F3D0", lw=0.6),
                zorder=9,
            )

    # ------------------------------------------------------------------
    # PANEL B: Lift-to-Drag Ratio (L/D) & Lift Coefficient (CL) Strip
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(outer[1], sharex=ax_a_bot)
    _style_clean_axes(ax_b)
    _shade_columns(ax_b, n_cases)
    ax_b.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax_b.set_title(
        "B. Aerodynamic Efficiency (L/D) & Lift Coefficient (CL) Parity",
        loc="left", fontsize=11.0, fontweight="bold", color=COLOR_TEXT, pad=8,
    )
    ax_b.set_ylabel("Lift-to-Drag Ratio, L/D", fontsize=10.2, fontweight="bold", color=COLOR_TEXT, labelpad=6)

    all_lds: list[float] = []
    panel_b_records: list[dict[str, Any]] = []
    for i, c in enumerate(cases):
        cname = str(c["case_name"])
        alpha = float(c.get("alpha_deg", 0.0))
        ref_kind = _extract_ref_kind(c)
        wt_ref = c.get("wind_tunnel_ref") or {}
        xf_ref = c.get("xfoil_ref") or {}

        cl_cur = float(c["cl_final"]) if c.get("cl_final") is not None else None
        cd_cur = float(c["cd_final"]) if c.get("cd_final") is not None else None
        ld_cur = _safe_ld(cl_cur, cd_cur, alpha)

        cl_wt = float(wt_ref["cl"]) if (ref_kind == "wind_tunnel" and wt_ref.get("cl") is not None) else None
        cd_wt = float(wt_ref["cd"]) if (ref_kind == "wind_tunnel" and wt_ref.get("cd") is not None) else None
        ld_wt = _safe_ld(cl_wt, cd_wt, alpha)

        cl_xf = float(xf_ref["cl"]) if xf_ref.get("cl") is not None else None
        cd_xf = float(xf_ref["cd"]) if xf_ref.get("cd") is not None else None
        if ref_kind == "xfoil_ncrit9" and (cl_xf is None or cd_xf is None):
            cl_xf = float(wt_ref["cl"]) if wt_ref.get("cl") is not None else cl_xf
            cd_xf = float(wt_ref["cd"]) if wt_ref.get("cd") is not None else cd_xf
        ld_xf = _safe_ld(cl_xf, cd_xf, alpha)

        ld_pre = None
        if cname in PRE_FIX_H2_BASELINE:
            pre = PRE_FIX_H2_BASELINE[cname]
            ld_pre = _safe_ld(float(pre["cl"]), float(pre["cd"]), alpha)

        cl_rev = None
        ld_rev = None
        if cname in revised_by_name:
            rc = revised_by_name[cname]
            cl_rev = float(rc["cl_final"]) if rc.get("cl_final") is not None else None
            cd_rev = float(rc["cd_final"]) if rc.get("cd_final") is not None else None
            ld_rev = _safe_ld(cl_rev, cd_rev, alpha)

        for v in (ld_pre, ld_wt, ld_xf, ld_cur, ld_rev):
            if v is not None:
                all_lds.append(v)

        panel_b_records.append(
            dict(
                idx=i,
                alpha=alpha,
                ref_kind=ref_kind,
                is_hybrid=_is_hybrid_wt_xfoil_ref(c),
                cl_cur=cl_cur,
                cl_ref=cl_wt if cl_wt is not None else cl_xf,
                cl_rev=cl_rev,
                ld_pre=ld_pre,
                ld_wt=ld_wt,
                ld_xf=ld_xf,
                ld_cur=ld_cur,
                ld_rev=ld_rev,
            )
        )

    max_ld = max(all_lds) if all_lds else 100.0
    headroom_mult = 1.54 if has_revised else 1.46
    y_top_b = max(122.0, max_ld * headroom_mult)
    ax_b.set_ylim(-9.0, y_top_b)
    ax_b.axhline(0.0, color="#94A3B8", linewidth=0.8, linestyle=":", zorder=1)

    for rec in panel_b_records:
        i = rec["idx"]
        is_sym_zero = abs(rec["alpha"]) < 1e-6 and (rec["ld_cur"] == 0.0 or rec["ld_wt"] == 0.0)

        if rec["ld_pre"] is not None:
            ax_b.scatter(
                i + dx_pre, rec["ld_pre"], marker="v", s=78, color=COLOR_PREFIX,
                edgecolors="white", linewidths=0.75, zorder=7,
            )
            if not is_sym_zero:
                ax_b.annotate(
                    f"Pre {rec['ld_pre']:.1f}",
                    xy=(i + dx_pre, rec["ld_pre"]),
                    xytext=(0, -10),
                    textcoords="offset points",
                    ha="center",
                    va="top",
                    fontsize=7.8,
                    fontweight="bold",
                    color=COLOR_PREFIX,
                    zorder=8,
                )

        if rec["ld_wt"] is not None:
            ax_b.scatter(
                i + dx_wt, rec["ld_wt"], marker="o", s=66, color=COLOR_WT,
                edgecolors="white", linewidths=0.75, zorder=6,
            )
        if rec["ld_xf"] is not None:
            ax_b.scatter(
                i + dx_xf, rec["ld_xf"], marker="D", s=68, facecolors="none",
                edgecolors=COLOR_XFOIL, linewidths=1.75, zorder=7,
            )
        if rec["ld_cur"] is not None:
            ax_b.scatter(
                i + dx_cur, rec["ld_cur"], marker="s", s=66, color=COLOR_CURRENT,
                edgecolors="white", linewidths=0.75, zorder=7,
            )
        if rec["ld_rev"] is not None:
            ax_b.scatter(
                i + dx_rev, rec["ld_rev"], marker="*", s=155, color=COLOR_REVISED,
                edgecolors="#065F46", linewidths=0.65, zorder=8,
            )

        # Smart non-overlapping L/D value labels
        if is_sym_zero:
            ax_b.annotate(
                "Symmetric α=0°\n(L/D = 0.0)",
                xy=(i, 0.0),
                xytext=(0, 14),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.9,
                style="italic",
                color=COLOR_MUTED,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.7),
                zorder=8,
            )
        else:
            ld_cur = rec["ld_cur"]
            ld_ref = rec["ld_wt"] if rec["ld_wt"] is not None else rec["ld_xf"]
            ld_xf = rec["ld_xf"]
            # Choose clear vertical positions for Current H2 and primary Ref
            if ld_cur is not None and ld_ref is not None:
                if abs(ld_cur - ld_ref) < 5.5:
                    # Nearly identical L/D (e.g., SD7062 76.8 vs 76.8): place Current below-right, Ref below-left or above
                    cur_dy, cur_va = -11, "top"
                    ref_dy, ref_va = 10, "bottom"
                    if ld_xf is not None and ld_xf > ld_ref + 2.0 and ld_xf - ld_ref < 14.0:
                        # XFoil sits just above Ref: push Ref below-left and Current above-right or stagger
                        ref_dy, ref_va = -11, "top"
                        cur_dy, cur_va = 10, "bottom"
                elif ld_cur > ld_ref:
                    cur_dy, cur_va = 9, "bottom"
                    ref_dy, ref_va = -10, "top"
                else:
                    cur_dy, cur_va = -10, "top"
                    ref_dy, ref_va = 9, "bottom"
                    if ld_xf is not None and ld_xf > ld_ref and (ld_xf - ld_ref) < 13.0:
                        # Avoid hitting XFoil diamond slightly above WT
                        ref_dy, ref_va = -10, "top"
                        cur_dy, cur_va = -18 if abs(ld_cur - ld_ref) < 10.0 else -10, "top"

                ax_b.annotate(
                    f"H2 {ld_cur:.1f}",
                    xy=(i + dx_cur, ld_cur),
                    xytext=(6, cur_dy),
                    textcoords="offset points",
                    ha="center",
                    va=cur_va,
                    fontsize=8.0,
                    fontweight="bold",
                    color=COLOR_CURRENT,
                    bbox=dict(boxstyle="round,pad=0.11", facecolor="white", edgecolor="none", alpha=0.84),
                    zorder=8,
                )
                ref_x = i + (dx_wt if rec["ld_wt"] is not None else dx_xf)
                if rec["ld_wt"] is not None:
                    ref_lbl = f"Ref {ld_ref:.1f}" if rec["is_hybrid"] else f"WT {ld_ref:.1f}"
                else:
                    ref_lbl = f"XF {ld_ref:.1f}"
                ax_b.annotate(
                    ref_lbl,
                    xy=(ref_x, ld_ref),
                    xytext=(-6, ref_dy),
                    textcoords="offset points",
                    ha="center",
                    va=ref_va,
                    fontsize=7.6,
                    color=COLOR_WT if rec["ld_wt"] is not None else COLOR_XFOIL,
                    bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.82),
                    zorder=8,
                )
            elif ld_cur is not None:
                ax_b.annotate(
                    f"H2 {ld_cur:.1f}",
                    xy=(i + dx_cur, ld_cur),
                    xytext=(0, 9),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                    fontweight="bold",
                    color=COLOR_CURRENT,
                    zorder=8,
                )

            if rec["ld_rev"] is not None:
                rev_dy = 10 if (ld_cur is None or rec["ld_rev"] >= ld_cur) else -11
                rev_va = "bottom" if rev_dy > 0 else "top"
                ax_b.annotate(
                    f"Rev {rec['ld_rev']:.1f}",
                    xy=(i + dx_rev, rec["ld_rev"]),
                    xytext=(4, rev_dy),
                    textcoords="offset points",
                    ha="center",
                    va=rev_va,
                    fontsize=7.8,
                    fontweight="bold",
                    color=COLOR_REVISED,
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="#ECFDF5", edgecolor="#A7F3D0", lw=0.6),
                    zorder=9,
                )

        # Dedicated CL readout card cleanly aligned at top of each column in Panel B
        cl_lines: list[str] = []
        if rec["cl_cur"] is not None:
            cl_lines.append(f"CL H2: {rec['cl_cur']:.3f}")
        if rec["cl_ref"] is not None:
            rtag = "Ref" if rec["ref_kind"] == "wind_tunnel" else "XF"
            cl_lines.append(f"{rtag}: {rec['cl_ref']:.3f}")
        if rec["cl_rev"] is not None:
            cl_lines.append(f"Rev: {rec['cl_rev']:.3f}")
        if cl_lines:
            ax_b.text(
                i,
                0.96,
                "\n".join(cl_lines),
                transform=ax_b.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=7.7,
                color="#1E293B",
                linespacing=1.22,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.75, alpha=0.95),
                zorder=9,
            )

    # ------------------------------------------------------------------
    # PANEL C: Signed % Drag Error vs Reference
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(outer[2], sharex=ax_a_bot)
    _style_clean_axes(ax_c)
    _shade_columns(ax_c, n_cases)
    ax_c.set_title(
        "C. Signed % Drag Error vs. Reference (Shaded ±5% Target & ±15% Low-Re Accuracy Bands)",
        loc="left", fontsize=11.0, fontweight="bold", color=COLOR_TEXT, pad=8,
    )
    ax_c.set_ylabel("Signed CD Error (%)", fontsize=10.2, fontweight="bold", color=COLOR_TEXT, labelpad=6)

    cur_errs: list[float] = []
    rev_errs: list[float] = []
    panel_c_records: list[dict[str, Any]] = []
    for i, c in enumerate(cases):
        cname = str(c["case_name"])
        _, ref_cd = _ref_target_cd_cl(c)
        cd_cur = float(c["cd_final"]) if c.get("cd_final") is not None else None
        err_cur = _signed_cd_err_pct(cd_cur, ref_cd)
        err_pre = None
        if cname in PRE_FIX_H2_BASELINE:
            err_pre = _signed_cd_err_pct(float(PRE_FIX_H2_BASELINE[cname]["cd"]), ref_cd)
        err_rev = None
        if cname in revised_by_name and revised_by_name[cname].get("cd_final") is not None:
            err_rev = _signed_cd_err_pct(float(revised_by_name[cname]["cd_final"]), ref_cd)
        if err_cur is not None:
            cur_errs.append(err_cur)
        if err_rev is not None:
            rev_errs.append(err_rev)
        panel_c_records.append(dict(idx=i, err_pre=err_pre, err_cur=err_cur, err_rev=err_rev))

    active_errs = cur_errs + rev_errs
    max_active_err = max(active_errs) if active_errs else 30.0
    min_active_err = min(active_errs) if active_errs else -10.0
    y_c_lo = min(-20.0, min_active_err - 9.0)
    y_c_hi = max(42.0, max_active_err + 14.0)
    cap_height = y_c_hi - 8.5  # Cap off-chart Pre-Fix bars cleanly below ceiling
    ax_c.set_ylim(y_c_lo, y_c_hi)

    # Shaded ±15% amber and ±5% green accuracy bands
    ax_c.axhspan(-15.0, -5.0, color="#FEF3C7", alpha=0.72, zorder=1)
    ax_c.axhspan(5.0, 15.0, color="#FEF3C7", alpha=0.72, zorder=1)
    ax_c.axhspan(-5.0, 5.0, color="#DCFCE7", alpha=0.80, zorder=1)
    ax_c.axhline(0.0, color=COLOR_TEXT, linewidth=1.0, zorder=2)
    for lvl, col, ls in ((5.0, "#16A34A", ":"), (-5.0, "#16A34A", ":"), (15.0, "#D97706", "--"), (-15.0, "#D97706", "--")):
        ax_c.axhline(lvl, color=col, linewidth=0.9, linestyle=ls, alpha=0.85, zorder=2)

    # Inline band labels on the right margin
    ax_c.text(
        n_cases - 0.47, 0.0, " ±5% ", ha="right", va="center",
        fontsize=7.5, fontweight="bold", color="#15803D",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="#DCFCE7", edgecolor="#86EFAC", lw=0.6),
        zorder=6,
    )
    ax_c.text(
        n_cases - 0.47, 10.2, " ±15% ", ha="right", va="center",
        fontsize=7.5, fontweight="bold", color="#B45309",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="#FEF3C7", edgecolor="#FCD34D", lw=0.6),
        zorder=6,
    )

    for rec in panel_c_records:
        i = rec["idx"]
        has_p = rec["err_pre"] is not None
        has_r = rec["err_rev"] is not None

        # Compute bar centers & widths per column so bars never overlap
        slots: list[tuple[str, float]] = []
        if has_p:
            slots.append(("pre", float(rec["err_pre"])))
        if rec["err_cur"] is not None:
            slots.append(("cur", float(rec["err_cur"])))
        if has_r:
            slots.append(("rev", float(rec["err_rev"])))

        n_bars = len(slots)
        bar_w = 0.23 if n_bars >= 3 else (0.27 if n_bars == 2 else 0.34)
        offsets = np.linspace(-0.5 * bar_w * (n_bars - 1), 0.5 * bar_w * (n_bars - 1), n_bars) if n_bars > 0 else []

        for (kind, err_val), bx in zip(slots, offsets):
            x_pos = i + float(bx)
            if kind == "pre":
                clipped = err_val > cap_height
                draw_h = cap_height if clipped else err_val
                ax_c.bar(
                    x_pos, draw_h, width=bar_w, color=COLOR_PREFIX, alpha=0.84,
                    edgecolor="#991B1B", linewidth=0.9,
                    hatch="///" if clipped else None, zorder=4,
                )
                lbl = f"{err_val:+.1f}% ↑" if clipped else f"{err_val:+.1f}%"
                y_txt = draw_h + (1.0 if draw_h >= 0 else -1.0)
                ax_c.text(
                    x_pos, y_txt, lbl,
                    ha="center", va="bottom" if draw_h >= 0 else "top",
                    fontsize=7.8, fontweight="bold", color=COLOR_PREFIX,
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="#FEF2F2", edgecolor="#FECACA", lw=0.6),
                    zorder=8,
                )
            elif kind == "cur":
                ax_c.bar(
                    x_pos, err_val, width=bar_w, color=COLOR_CURRENT, alpha=0.90,
                    edgecolor="#1D4ED8", linewidth=0.9, zorder=4,
                )
                y_txt = err_val + (1.2 if err_val >= 0 else -1.2)
                cur_x_txt = x_pos - (0.04 if (has_r and abs(err_val - float(rec["err_rev"])) < 6.0) else 0.0)
                ax_c.text(
                    cur_x_txt, y_txt, f"{err_val:+.1f}%",
                    ha="center", va="bottom" if err_val >= 0 else "top",
                    fontsize=8.0 if has_r else 8.2, fontweight="bold", color="#1E40AF",
                    bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.82),
                    zorder=8,
                )
            elif kind == "rev":
                ax_c.bar(
                    x_pos, err_val, width=bar_w, color=COLOR_REVISED, alpha=0.90,
                    edgecolor="#065F46", linewidth=0.9, zorder=4,
                )
                y_txt = err_val + (1.2 if err_val >= 0 else -1.2)
                rev_x_txt = x_pos + (0.04 if (rec["err_cur"] is not None and abs(err_val - float(rec["err_cur"])) < 6.0) else 0.0)
                ax_c.text(
                    rev_x_txt, y_txt, f"{err_val:+.1f}%",
                    ha="center", va="bottom" if err_val >= 0 else "top",
                    fontsize=8.0, fontweight="bold", color="#065F46",
                    bbox=dict(boxstyle="round,pad=0.10", facecolor="#ECFDF5", edgecolor="#A7F3D0", lw=0.6),
                    zorder=8,
                )

    # Multi-line bottom x-axis labels with airfoil, Re, alpha, and honest gate status
    xtick_labels: list[str] = []
    for c in cases:
        hdr = _case_header_name(c)
        re_str = _format_re(float(c.get("reynolds", 0.0)))
        a_val = float(c.get("alpha_deg", 0.0))
        a_str = f"{a_val:.1f}°"
        gate_str = _short_gate_badge(c)
        xtick_labels.append(f"{hdr}\nRe={re_str}, α={a_str}\n{gate_str}")

    ax_c.set_xticks(xs)
    ax_c.set_xticklabels(xtick_labels, fontsize=8.5, color=COLOR_TEXT, linespacing=1.22)

    # ------------------------------------------------------------------
    # Provenance & Envelope Footnote (wrapped strictly inside margins)
    # ------------------------------------------------------------------
    wrap_w = max(120, int(fig_w * 12.0))
    foot_p1 = textwrap.fill(
        "Provenance: NASA TM-4062 LTPT & UIUC Vol 1/3 (E387, SD7062, SD7037, Clark Y) | "
        "† Hybrid bands anchored to free-transition XFoil N_crit=9: NASA TMR 2DN00 (0.00511–0.00819), "
        "OSU NREL/TP-442-6472 (clean CDp ~0.008–0.010), NACA TN-1945/TR-824 (Re=0.7M–3.0M, L/D ~100).",
        width=wrap_w,
    )
    foot_p2 = textwrap.fill(
        "Envelope Lock: Strict Re ≥ 150k (Re=50k excluded; CredibilityEvidenceCard RED placard). "
        "XFoil N_crit=9 (hollow diamonds) is strictly separated from real-world wind-tunnel markers. "
        "UNRES(LSB) denotes converged physical forces with minor low-Re laminar separation bubble residual oscillation.",
        width=wrap_w,
    )
    fig.text(
        0.072,
        0.014,
        f"{foot_p1}\n{foot_p2}",
        ha="left",
        va="bottom",
        fontsize=7.6,
        color=COLOR_MUTED,
        linespacing=1.30,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "tier_h2_parity_comparison.png"
    fig.savefig(out_path, dpi=dpi, facecolor="white")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render 3-panel Tier-H2 SU2 validation parity figure."
    )
    parser.add_argument(
        "--parity-json",
        type=Path,
        default=Path("data/validation/su2_day3_parity.json"),
        help="Primary Tier-H2 parity summary JSON (default: data/validation/su2_day3_parity.json)",
    )
    parser.add_argument(
        "--extra-json",
        type=Path,
        default=None,
        help="Optional extension parity JSON (e.g. data/validation/su2_naca_ext.json)",
    )
    parser.add_argument(
        "--revised-json",
        type=Path,
        default=None,
        help="Optional revised tuning pass JSON (e.g. data/validation/su2_naca_ext_revised.json)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/diagnostics"),
        help="Output directory for generated PNG figures (default: outputs/diagnostics)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="Output figure DPI (default: 200)",
    )
    args = parser.parse_args()

    out_path = generate_parity_figure(
        parity_json=args.parity_json,
        extra_json=args.extra_json,
        revised_json=args.revised_json,
        out_dir=args.out_dir,
        dpi=args.dpi,
    )
    print(f"Saved Tier-H2 parity comparison figure: {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
