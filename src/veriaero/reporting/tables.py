"""Programmatic Markdown, LaTeX (booktabs), and JSON manifest table builders.

Reads strictly from immutable retraining and confirmatory JSON outputs — zero
hand-typed numbers and zero imports from `eval_quarantine`.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

ARM_ORDER: tuple[str, ...] = (
    "arm1_fixed_bom",
    "arm2_stage_c_only",
    "arm3a_cold_turbo",
    "arm3b_corpus_ret",
    "arm4_veriaero",
)

ARM_LABELS: dict[str, str] = {
    "arm1_fixed_bom": "Arm 1: Fixed BOM",
    "arm2_stage_c_only": "Arm 2: Stage C Only",
    "arm3a_cold_turbo": "Arm 3a: Cold TuRBO",
    "arm3b_corpus_ret": "Arm 3b: Corpus Ret.",
    "arm4_veriaero": "Arm 4: VeriAero-CEGIS",
}

ARM_SHORT_LABELS: dict[str, str] = {
    "arm1_fixed_bom": "Arm 1",
    "arm2_stage_c_only": "Arm 2",
    "arm3a_cold_turbo": "Arm 3a",
    "arm3b_corpus_ret": "Arm 3b",
    "arm4_veriaero": "Arm 4",
}

FAMILY_LABELS: dict[str, str] = {
    "ndaa_ban": "NDAA Ban",
    "catalog_hole": "Catalog Hole",
    "eol_degradation": "EoL Degradation",
    "arctic_extreme": "Arctic Extreme",
    "nominal_full": "Nominal Full",
    "ndaa_allied": "NDAA Allied",
    "unseen_hole": "Unseen Hole",
    "combined_stress": "Combined Stress",
}


def load_json_input(data_or_path: Mapping[str, Any] | Path | str) -> dict[str, Any]:
    """Load JSON from a file path or return a shallow dict copy of a Mapping."""
    if isinstance(data_or_path, Mapping):
        return dict(data_or_path)
    p = Path(data_or_path)
    if not p.is_file():
        raise FileNotFoundError(f"Required JSON artifact not found: {p}")
    return dict(json.loads(p.read_text(encoding="utf-8-sig")))


def sha256_file(path: Path | str) -> str:
    """Compute SHA-256 hex digest of a file."""
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def arm_display_name(arm_id: str, short: bool = False) -> str:
    if short:
        return ARM_SHORT_LABELS.get(arm_id, arm_id)
    return ARM_LABELS.get(arm_id, arm_id)


def family_display_name(family_id: str) -> str:
    return FAMILY_LABELS.get(family_id, family_id.replace("_", " ").title())


def wilson_ci95(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Exact 95% Wilson score confidence interval for binomial proportion k / n."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return (max(0.0, center - half), min(1.0, center + half))


def _fmt_num(val: float | int | None, fmt: str = ".2f", na: str = "N/A") -> str:
    if val is None:
        return na
    try:
        f = float(val)
    except (TypeError, ValueError):
        return na
    if not math.isfinite(f):
        return na
    return format(f, fmt)


def _fmt_pval(p: float | None, na: str = "N/A") -> str:
    if p is None:
        return na
    try:
        f = float(p)
    except (TypeError, ValueError):
        return na
    if not math.isfinite(f):
        return na
    if f < 0.001:
        return f"{f:.2e}"
    return f"{f:.4f}"


def _sig_stars(p: float | None) -> str:
    if p is None or not math.isfinite(float(p)):
        return "ns"
    f = float(p)
    if f < 0.001:
        return "***"
    if f < 0.01:
        return "**"
    if f < 0.05:
        return "*"
    return "ns"


def _latex_escape(text: Any) -> str:
    s = str(text)
    replacements = (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    )
    for old, new in replacements:
        s = s.replace(old, new)
    return s


def _sorted_arms(present: set[str] | list[str] | tuple[str, ...]) -> list[str]:
    present_set = set(present)
    ordered = [a for a in ARM_ORDER if a in present_set]
    extras = sorted(present_set - set(ordered))
    return ordered + extras


def _arm_best_range_km(arm_dict: Mapping[str, Any]) -> float | None:
    if arm_dict.get("best_range_km") is not None:
        return float(arm_dict["best_range_km"])
    pts = arm_dict.get("pareto_points") or []
    ranges = []
    for pt in pts:
        objs = pt.get("objectives") or {}
        if objs.get("verified_range_km") is not None:
            ranges.append(float(objs["verified_range_km"]))
    return max(ranges) if ranges else None


def _arm_status_counts(arm_dict: Mapping[str, Any]) -> tuple[int, int, int, int]:
    """Return (h1_calls, resolved_pass, resolved_violation, unresolved_numerical)."""
    ledger_h1 = arm_dict.get("ledger_h1_summary") or {}
    h1_statuses = (ledger_h1.get("status_counts") or {}).get("H1") or {}
    if h1_statuses:
        r_pass = int(h1_statuses.get("RESOLVED_PASS", 0))
        r_viol = int(h1_statuses.get("RESOLVED_VIOLATION", 0))
        r_unres = int(h1_statuses.get("UNRESOLVED_NUMERICAL", 0))
        calls = int(arm_dict.get("h1_calls", r_pass + r_viol + r_unres))
        return calls, r_pass, r_viol, r_unres

    r_pass = int(arm_dict.get("feasible_count", 0))
    resolved = int(arm_dict.get("resolved_count", r_pass))
    r_unres = int(arm_dict.get("unresolved_count", 0))
    if arm_dict.get("violation_count") is not None:
        r_viol = int(arm_dict["violation_count"])
    else:
        r_viol = max(0, resolved - r_pass)
    calls = int(arm_dict.get("h1_calls", r_pass + r_viol + r_unres))
    return calls, r_pass, r_viol, r_unres


def extract_pairwise_stats(stats_data: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Normalize pairwise n=12 Wilcoxon/Sign/Holm-Bonferroni comparisons across schemas."""
    records: list[dict[str, Any]] = []

    def _norm_rec(metric: str, arm: str, raw: Mapping[str, Any]) -> dict[str, Any]:
        ci = (
            raw.get("bootstrap_ci95")
            or raw.get("bootstrap_ci95_median_diff")
            or raw.get("bootstrap_ci95_hl")
            or raw.get("ci95")
            or raw.get("median_diff_ci95")
            or raw.get("hl_ci95")
        )
        ci_lo = float(ci[0]) if isinstance(ci, (list, tuple)) and len(ci) >= 2 else raw.get("ci95_low")
        ci_hi = float(ci[1]) if isinstance(ci, (list, tuple)) and len(ci) >= 2 else raw.get("ci95_high")
        return {
            "metric": metric,
            "comparator": arm,
            "n": raw.get("n", raw.get("n_pairs")),
            "wilcoxon_p": raw.get("wilcoxon_p", raw.get("wilcoxon_p_raw", raw.get("p_wilcoxon"))),
            "wilcoxon_p_holm": raw.get(
                "wilcoxon_p_holm", raw.get("p_holm", raw.get("holm_p", raw.get("p_adj")))
            ),
            "sign_p": raw.get("sign_test_p", raw.get("sign_test_p_raw", raw.get("binom_p", raw.get("sign_p")))),
            "sign_p_holm": raw.get("sign_test_p_holm", raw.get("binom_p_holm", raw.get("sign_p_holm"))),
            "median_diff": raw.get("median_diff", raw.get("median_paired_diff")),
            "hodges_lehmann": raw.get(
                "hodges_lehmann", raw.get("hodges_lehmann_pseudomedian", raw.get("hl_pseudomedian"))
            ),
            "rank_biserial": raw.get(
                "rank_biserial", raw.get("rank_biserial_correlation", raw.get("rank_biserial_r"))
            ),
            "ci95_low": float(ci_lo) if ci_lo is not None else None,
            "ci95_high": float(ci_hi) if ci_hi is not None else None,
        }

    # Check list-based layout first
    for key in ("pairwise_tests", "ablation_pairwise_list", "comparisons"):
        if isinstance(stats_data.get(key), list):
            for item in stats_data[key]:
                if isinstance(item, Mapping):
                    m = str(item.get("metric", "hypervolume"))
                    a = str(item.get("comparator", item.get("arm", item.get("baseline", ""))))
                    if a:
                        records.append(_norm_rec(m, a, item))
            if records:
                return records

    # Nested dict layout: container -> metric -> comparator_arm -> stats
    candidates: list[Mapping[str, Any]] = []
    for k in ("ablation_pairwise", "ablation_n12", "confirmatory_n12", "pairwise", "by_metric", "metrics"):
        sub = stats_data.get(k)
        if isinstance(sub, Mapping):
            if isinstance(sub.get("by_metric"), Mapping):
                candidates.append(sub["by_metric"])
            elif isinstance(sub.get("pairwise"), Mapping):
                candidates.append(sub["pairwise"])
            else:
                candidates.append(sub)
    if not candidates:
        candidates.append(stats_data)

    for container in candidates:
        for metric_name in ("hypervolume", "feasible_count", "unique_feasible_boms", "best_range_km"):
            metric_block = container.get(metric_name)
            if isinstance(metric_block, Mapping):
                for arm_id, vals in metric_block.items():
                    if isinstance(vals, Mapping):
                        records.append(_norm_rec(metric_name, str(arm_id), vals))
        if records:
            return records

    return records


def extract_mcnemar_stats(stats_data: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Normalize 100-scenario P_ops exact McNemar comparisons across schemas."""
    records: list[dict[str, Any]] = []
    tier_alias = {
        "tier_l_feasible_any": "tier_l",
        "tier_h1_feasible_any": "tier_h1",
        "L": "tier_l",
        "H1": "tier_h1",
    }

    def _norm(tier_label: str, arm: str, raw: Mapping[str, Any]) -> dict[str, Any]:
        delta_pp = raw.get("delta_pp", raw.get("diff_pp"))
        if delta_pp is None and raw.get("rate_diff") is not None:
            delta_pp = 100.0 * float(raw["rate_diff"])
        return {
            "tier": tier_alias.get(tier_label, tier_label),
            "comparator": arm,
            "p_raw": raw.get("mcnemar_p", raw.get("mcnemar_p_raw", raw.get("p_raw", raw.get("p_value", raw.get("exact_p"))))),
            "p_holm": raw.get("mcnemar_p_holm", raw.get("p_holm", raw.get("holm_p", raw.get("p_adj")))),
            "n01": raw.get("arm4_only_10", raw.get("n01", raw.get("arm4_only_pass"))),
            "n10": raw.get("baseline_only_01", raw.get("n10", raw.get("comp_only_pass"))),
            "delta_pp": delta_pp,
        }

    for key in ("mcnemar_tests", "p_ops_mcnemar_list"):
        if isinstance(stats_data.get(key), list):
            for item in stats_data[key]:
                if isinstance(item, Mapping):
                    t = str(item.get("tier", "tier_l"))
                    a = str(item.get("comparator", item.get("arm", "")))
                    if a:
                        records.append(_norm(t, a, item))
            if records:
                return records

    for key in ("p_ops_mcnemar", "mcnemar", "p_ops_100", "p_ops"):
        sub = stats_data.get(key)
        if not isinstance(sub, Mapping):
            continue
        if isinstance(sub.get("mcnemar"), Mapping):
            sub = sub["mcnemar"]
        found_tier = False
        for tier_key in (
            "tier_l",
            "tier_h1",
            "tier_l_feasible_any",
            "tier_h1_feasible_any",
            "L",
            "H1",
        ):
            tblock = sub.get(tier_key)
            if isinstance(tblock, Mapping):
                found_tier = True
                for arm_id, vals in tblock.items():
                    if isinstance(vals, Mapping):
                        records.append(_norm(tier_key, str(arm_id), vals))
        if found_tier:
            return records
        for arm_id, vals in sub.items():
            if isinstance(vals, Mapping):
                records.append(_norm("tier_l", str(arm_id), vals))
        if records:
            return records

    return records


def extract_su2_runs(su2_data: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Extract finalist SU2 run entries across possible top-level container keys."""
    for key in ("runs", "cases", "finalists", "results"):
        val = su2_data.get(key)
        if isinstance(val, list):
            return [dict(item) for item in val if isinstance(item, Mapping)]
    return []


def _extract_su2_aero(run: Mapping[str, Any]) -> dict[str, Any]:
    xf = run.get("xfoil") or run.get("xfoil_ref") or run.get("h1_xfoil") or {}
    xf_cc = run.get("xfoil_crosscheck") or {}
    xf_gl = run.get("h1_xfoil_gl8_summary") or run.get("xfoil_gl8_summary") or {}
    su2 = run.get("su2") or {}
    su2_rep = run.get("su2_report") or {}
    op_pt = run.get("operating_point") or {}

    xf_cl = run.get(
        "xfoil_cl",
        xf_cc.get("cl_blended_80_20")
        if xf_cc.get("cl_blended_80_20") is not None
        else xf_cc.get("cl_free", xf.get("cl", xf_gl.get("cl_oas"))),
    )
    xf_cd = run.get(
        "xfoil_cd",
        xf_cc.get("cd_blended_80_20")
        if xf_cc.get("cd_blended_80_20") is not None
        else xf_cc.get("cd_free", xf.get("cd", xf_gl.get("cd_wing_prof_h1"))),
    )
    su2_cl = run.get("su2_cl", run.get("cl_final", su2_rep.get("cl_final", su2.get("cl_final"))))
    su2_cd = run.get("su2_cd", run.get("cd_final", su2_rep.get("cd_final", su2.get("cd_final"))))

    delta_cd_pct = run.get("cd_rel_diff_pct")
    if delta_cd_pct is None and su2_cd is not None and xf_cd is not None and float(xf_cd) > 1e-9:
        delta_cd_pct = 100.0 * (float(su2_cd) - float(xf_cd)) / float(xf_cd)

    raw_yplus = run.get("mean_yplus", su2_rep.get("mean_yplus"))
    status = str(run.get("status") or run.get("su2_status") or "UNKNOWN")
    gate_tier = str(
        run.get("gate_tier") or su2_rep.get("gate_tier") or status
    )
    card = run.get("credibility_card") or {}
    return {
        "design_id": str(run.get("design_id", run.get("case_id", run.get("case_name", "unknown")))),
        "scenario_id": str(run.get("scenario_id", "N/A")),
        "arm": str(run.get("arm", run.get("arm_id", "arm4_veriaero"))),
        "reynolds": run.get("re_mac", run.get("reynolds", op_pt.get("reynolds"))),
        "mach": run.get("mach", op_pt.get("mach")),
        "alpha_deg": run.get("alpha_cruise_deg", run.get("alpha_deg", op_pt.get("alpha_cruise_deg", op_pt.get("alpha_deg")))),
        "xfoil_cl": float(xf_cl) if xf_cl is not None else None,
        "xfoil_cd": float(xf_cd) if xf_cd is not None else None,
        "su2_cl": float(su2_cl) if su2_cl is not None else None,
        "su2_cd": float(su2_cd) if su2_cd is not None else None,
        "delta_cd_pct": float(delta_cd_pct) if delta_cd_pct is not None else None,
        "mean_yplus": float(raw_yplus) if raw_yplus is not None else None,
        "gate_tier": gate_tier,
        "status": status,
        "placard_level": str(card.get("placard_level", run.get("placard_level", "UNKNOWN"))),
        "k_max_tilde": card.get("k_max_tilde", run.get("k_max_tilde")),
    }


def _aggregate_ablation(ablation_data: Mapping[str, Any]) -> dict[str, Any]:
    scenarios_meta = ablation_data.get("scenarios_meta") or {}
    results = ablation_data.get("results") or {}
    scenario_ids = list(results.keys())
    arm_set: set[str] = set()
    for sid in scenario_ids:
        arm_set.update((results.get(sid) or {}).keys())
    arms = _sorted_arms(arm_set)

    arm_stats: dict[str, dict[str, Any]] = {}
    for arm in arms:
        hvs: list[float] = []
        feas: list[int] = []
        boms: list[int] = []
        ranges: list[float] = []
        walls: list[float] = []
        tot_calls = 0
        tot_pass = 0
        tot_viol = 0
        tot_unres = 0
        tot_l_calls = 0
        for sid in scenario_ids:
            ad = (results.get(sid) or {}).get(arm)
            if not isinstance(ad, Mapping):
                continue
            hvs.append(float(ad.get("hypervolume", 0.0)))
            feas.append(int(ad.get("feasible_count", 0)))
            boms.append(int(ad.get("unique_feasible_boms", 0)))
            rng = _arm_best_range_km(ad)
            if rng is not None and math.isfinite(rng):
                ranges.append(rng)
            walls.append(float(ad.get("wall_s", 0.0)))
            c, p, v, u = _arm_status_counts(ad)
            tot_calls += c
            tot_pass += p
            tot_viol += v
            tot_unres += u
            tot_l_calls += int(ad.get("l_calls", 0))

        hv_arr = np.asarray(hvs, dtype=float) if hvs else np.zeros(1)
        q25, q50, q75 = np.percentile(hv_arr, [25, 50, 75]) if hvs else (0.0, 0.0, 0.0)
        arm_stats[arm] = {
            "n_scenarios": len(hvs),
            "hv_mean": float(np.mean(hv_arr)) if hvs else 0.0,
            "hv_std": float(np.std(hv_arr, ddof=1)) if len(hvs) > 1 else 0.0,
            "hv_median": float(q50),
            "hv_iqr": float(q75 - q25),
            "feas_mean": float(np.mean(feas)) if feas else 0.0,
            "feas_total": int(sum(feas)),
            "boms_mean": float(np.mean(boms)) if boms else 0.0,
            "best_range_mean": float(np.mean(ranges)) if ranges else None,
            "wall_mean_s": float(np.mean(walls)) if walls else 0.0,
            "h1_total_calls": tot_calls,
            "h1_resolved_pass": tot_pass,
            "h1_resolved_violation": tot_viol,
            "h1_unresolved_numerical": tot_unres,
            "unresolved_rate_pct": (100.0 * tot_unres / tot_calls) if tot_calls > 0 else 0.0,
            "l_total_calls": tot_l_calls,
        }

    return {
        "scenario_ids": scenario_ids,
        "scenarios_meta": scenarios_meta,
        "arms": arms,
        "arm_stats": arm_stats,
    }


def _sanitize_manifest_path(p: Path) -> str:
    """Return a repo-relative / PII-free path representation for manifest JSONs."""
    try:
        return p.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except Exception:
        parts = p.as_posix().split("/")
        for marker in ("data", "eval_quarantine", "docs", "outputs"):
            if marker in parts:
                return "/".join(parts[parts.index(marker) :])
        return p.name


def _provenance_summary(data: Mapping[str, Any]) -> dict[str, str]:
    prov = data.get("host_provenance") or {}
    return {
        "host_id": str(prov.get("host_id", "UNKNOWN")),
        "git_commit": str(prov.get("git_commit", "UNKNOWN")),
        "captured_at_utc": str(prov.get("captured_at_utc", "UNKNOWN")),
    }


def build_freeze_tables(
    cegis_json_path: Path | str,
    ablation_json_path: Path | str,
    pops_json_path: Path | str,
    stats_json_path: Path | str,
    su2_json_path: Path | str,
    out_dir: Path | str,
) -> dict[str, Path]:
    """Generate Markdown, LaTeX booktabs, and JSON manifest tables from immutable JSONs."""
    paths = {
        "cegis": Path(cegis_json_path),
        "ablation": Path(ablation_json_path),
        "pops": Path(pops_json_path),
        "stats": Path(stats_json_path),
        "su2": Path(su2_json_path),
    }
    cegis_data = load_json_input(paths["cegis"])
    ablation_data = load_json_input(paths["ablation"])
    pops_data = load_json_input(paths["pops"])
    stats_data = load_json_input(paths["stats"])
    su2_data = load_json_input(paths["su2"])

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    agg = _aggregate_ablation(ablation_data)
    arms = agg["arms"]
    arm_stats = agg["arm_stats"]
    scenario_ids = agg["scenario_ids"]
    scenarios_meta = agg["scenarios_meta"]
    results = ablation_data.get("results") or {}

    pairwise = extract_pairwise_stats(stats_data)
    mcnemar = extract_mcnemar_stats(stats_data)
    su2_runs_raw = extract_su2_runs(su2_data)
    su2_runs = [_extract_su2_aero(r) for r in su2_runs_raw]

    # Collect HostProvenance & SHA-256 across all 5 artifacts
    input_prov: dict[str, dict[str, str]] = {}
    for key, p in paths.items():
        obj = {
            "cegis": cegis_data,
            "ablation": ablation_data,
            "pops": pops_data,
            "stats": stats_data,
            "su2": su2_data,
        }[key]
        prov = _provenance_summary(obj)
        input_prov[key] = {
            "path": _sanitize_manifest_path(p),
            "sha256": sha256_file(p),
            **prov,
        }

    # ------------------------------------------------------------------
    # Build Markdown
    # ------------------------------------------------------------------
    md: list[str] = []
    md.append("# VeriAero-CEGIS v3.2 — Technical Freeze Verification Tables")
    md.append("")
    md.append("Generated programmatically from immutable JSON outputs (zero hand-typed numbers).")
    md.append("")
    md.append("## Provenance & Input Artifact Digests")
    md.append("")
    md.append("| Artifact | Host | Git SHA | Captured (UTC) | SHA-256 (16-hex) |")
    md.append("| :--- | :--- | :--- | :--- | :--- |")
    for key, meta in input_prov.items():
        md.append(
            f"| `{key}` | `{meta['host_id']}` | `{meta['git_commit']}` | "
            f"`{meta['captured_at_utc']}` | `{meta['sha256'][:16]}` |"
        )
    md.append("")

    # Table 1: 5-Arm Ablation Summary
    md.append("## 1. Confirmatory 5-Arm Ablation Summary (`n = " + str(len(scenario_ids)) + "` Scenarios)")
    md.append("")
    md.append(
        "| Arm | HV Mean +/- SD | HV Median (IQR) | Mean Feasible | Mean Unique BOMs | "
        "Mean Best Range (km) | Unresolved (%) | Mean Wall (s) |"
    )
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for arm in arms:
        st = arm_stats[arm]
        md.append(
            f"| **{arm_display_name(arm)}** | {st['hv_mean']:,.1f} +/- {st['hv_std']:,.1f} | "
            f"{st['hv_median']:,.1f} ({st['hv_iqr']:,.1f}) | {st['feas_mean']:.1f} | "
            f"{st['boms_mean']:.1f} | {_fmt_num(st['best_range_mean'], '.1f')} | "
            f"{st['unresolved_rate_pct']:.1f}% | {st['wall_mean_s']:.1f} |"
        )
    md.append("")

    if pairwise:
        md.append("### 1b. Paired Nonparametric Tests (`Arm 4` vs Comparators, Holm-Bonferroni FWER)")
        md.append("")
        md.append(
            "| Metric | Comparator | Median Diff | Hodges-Lehmann | 95% Boot CI | "
            "Rank-Biserial | Wilcoxon p | Sign p | Holm p | Sig |"
        )
        md.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for rec in pairwise:
            ci_str = (
                f"[{rec['ci95_low']:+.1f}, {rec['ci95_high']:+.1f}]"
                if rec["ci95_low"] is not None and rec["ci95_high"] is not None
                else "N/A"
            )
            p_holm = rec["wilcoxon_p_holm"] if rec["wilcoxon_p_holm"] is not None else rec["sign_p_holm"]
            md.append(
                f"| `{rec['metric']}` | {arm_display_name(rec['comparator'], short=True)} | "
                f"{_fmt_num(rec['median_diff'], '+.2f')} | {_fmt_num(rec['hodges_lehmann'], '+.2f')} | "
                f"{ci_str} | {_fmt_num(rec['rank_biserial'], '+.3f')} | "
                f"{_fmt_pval(rec['wilcoxon_p'])} | {_fmt_pval(rec['sign_p'])} | "
                f"{_fmt_pval(p_holm)} | `{_sig_stars(p_holm)}` |"
            )
        md.append("")

    # Table 2: Per-Scenario HV / Feasible Matrix
    md.append("## 2. Per-Scenario Hypervolume & Feasible Count Matrix")
    md.append("")
    arm_headers = " | ".join(f"{arm_display_name(a, short=True)} HV (Feas)" for a in arms)
    md.append(f"| Scenario | Family | {arm_headers} |")
    md.append("| :--- | :--- | " + " | ".join(":---:" for _ in arms) + " |")
    for sid in scenario_ids:
        fam = family_display_name(str((scenarios_meta.get(sid) or {}).get("family", "unknown")))
        cells: list[str] = []
        for arm in arms:
            ad = (results.get(sid) or {}).get(arm)
            if isinstance(ad, Mapping):
                cells.append(f"{float(ad.get('hypervolume', 0.0)):,.0f} ({int(ad.get('feasible_count', 0))})")
            else:
                cells.append("N/A")
        md.append(f"| `{sid}` | {fam} | " + " | ".join(cells) + " |")
    md.append("")

    # Table 3: Tri-State SolverStatus & BudgetLedger Accounting
    md.append("## 3. Tri-State `SolverStatus` & `BudgetLedger` Accounting")
    md.append("")
    md.append(
        "| Benchmark / Arm | Total Calls | `RESOLVED_PASS` | `RESOLVED_VIOLATION` | "
        "`UNRESOLVED_NUMERICAL` | Unresolved (%) |"
    )
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for arm in arms:
        st = arm_stats[arm]
        md.append(
            f"| Ablation n={len(scenario_ids)} — {arm_display_name(arm, short=True)} | "
            f"{st['h1_total_calls']} | {st['h1_resolved_pass']} | "
            f"{st['h1_resolved_violation']} | {st['h1_unresolved_numerical']} | "
            f"{st['unresolved_rate_pct']:.2f}% |"
        )
    pops_summary = pops_data.get("summary_by_arm") or {}
    for arm in _sorted_arms(list(pops_summary.keys())):
        ps = pops_summary[arm]
        tot = int(ps.get("h1_total_calls", 0))
        rp = int(ps.get("h1_resolved_pass", 0))
        rv = int(ps.get("h1_resolved_violation", 0))
        ru = int(ps.get("h1_unresolved_numerical", 0))
        ur = (100.0 * ru / tot) if tot > 0 else 0.0
        md.append(
            f"| P_ops 100 — {arm_display_name(arm, short=True)} | {tot} | {rp} | {rv} | {ru} | {ur:.2f}% |"
        )
    su2_total = len(su2_runs)
    su2_pass = sum(1 for r in su2_runs if r["status"] == "RESOLVED_PASS")
    su2_viol = sum(1 for r in su2_runs if r["status"] == "RESOLVED_VIOLATION")
    su2_unres = sum(1 for r in su2_runs if r["status"] == "UNRESOLVED_NUMERICAL")
    su2_ur = (100.0 * su2_unres / su2_total) if su2_total > 0 else 0.0
    md.append(
        f"| Tier-H2 SU2 Finalist Audit | {su2_total} | {su2_pass} | {su2_viol} | {su2_unres} | {su2_ur:.2f}% |"
    )
    md.append("")

    # Table 4: P_ops 100 Scenarios by Family + McNemar
    pops_arms = _sorted_arms(list(pops_summary.keys()))
    by_family = pops_data.get("by_family") or {}
    families = list(by_family.keys())
    md.append("## 4. `100`-Scenario Operational Feasibility ($P_{\\text{ops}}$) & McNemar Tests")
    md.append("")
    fam_hdr = " | ".join(f"{family_display_name(f)} (L / H1)" for f in families)
    md.append(
        "| Arm | $P_{\\text{ops}}$ Tier-L (95% Wilson CI) | $P_{\\text{ops}}$ Tier-H1 (95% Wilson CI) | "
        + (fam_hdr + " | " if fam_hdr else "")
        + "Median Wall (ms) |"
    )
    md.append(
        "| :--- | :---: | :---: | "
        + (" | ".join(":---:" for _ in families) + " | " if families else "")
        + ":---: |"
    )
    for arm in pops_arms:
        ps = pops_summary[arm]
        pl = float(ps.get("p_ops_tier_l", 0.0)) * 100.0
        pl_ci = ps.get("p_ops_tier_l_ci95") or [0.0, 0.0]
        ph1 = ps.get("p_ops_tier_h1", 0.0) * 100.0
        ph1_ci = ps.get("p_ops_tier_h1_ci95") or [0.0, 0.0]
        fam_cells = []
        for f in families:
            fd = (by_family.get(f) or {}).get(arm) or {}
            fl = float(fd.get("p_ops_tier_l", 0.0)) * 100.0
            fh = float(fd.get("p_ops_tier_h1", 0.0)) * 100.0
            fam_cells.append(f"{fl:.0f}% / {fh:.0f}%")
        fam_part = (" | ".join(fam_cells) + " | ") if fam_cells else ""
        md.append(
            f"| **{arm_display_name(arm)}** | {pl:.1f}% [{100*pl_ci[0]:.1f}, {100*pl_ci[1]:.1f}] | "
            f"{ph1:.1f}% [{100*ph1_ci[0]:.1f}, {100*ph1_ci[1]:.1f}] | "
            f"{fam_part}{float(ps.get('median_wall_ms', 0.0)):.1f} |"
        )
    md.append("")

    if mcnemar:
        md.append("### 4b. Exact McNemar Tests (`Arm 4` vs Comparators on `n = 100` Scenarios)")
        md.append("")
        md.append("| Tier | Comparator | Discordant (n01 / n10) | Delta (pp) | Exact McNemar p | Holm-Bonferroni p | Sig |")
        md.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
        for rec in mcnemar:
            disc = (
                f"{rec['n01']} / {rec['n10']}"
                if rec["n01"] is not None and rec["n10"] is not None
                else "N/A"
            )
            p_h = rec["p_holm"] if rec["p_holm"] is not None else rec["p_raw"]
            md.append(
                f"| `{rec['tier']}` | {arm_display_name(rec['comparator'], short=True)} | "
                f"{disc} | {_fmt_num(rec['delta_pp'], '+.1f')} | "
                f"{_fmt_pval(rec['p_raw'])} | {_fmt_pval(p_h)} | `{_sig_stars(p_h)}` |"
            )
        md.append("")

    # Table 5: Tier-H2 SU2 vs XFoil Finalist Audit & CredibilityEvidenceCard
    md.append("## 5. Tier-H2 `SU2 8.6.0` vs `XFoil` Finalist Audit & `CredibilityEvidenceCard`")
    md.append("")
    n_strict = sum(1 for r in su2_runs if r["gate_tier"] == "STRICT_PASS")
    n_lsb = sum(1 for r in su2_runs if r["gate_tier"] == "LSB_DAMPED_PASS")
    n_unres_gate = sum(1 for r in su2_runs if r["gate_tier"] == "UNRESOLVED_NUMERICAL")
    n_green = sum(1 for r in su2_runs if r["placard_level"] == "GREEN")
    n_amber = sum(1 for r in su2_runs if r["placard_level"] == "AMBER")
    n_red = sum(1 for r in su2_runs if r["placard_level"] == "RED")
    yplus_vals = [r["mean_yplus"] for r in su2_runs if r["mean_yplus"] is not None]
    dcds = [abs(r["delta_cd_pct"]) for r in su2_runs if r["delta_cd_pct"] is not None]
    md.append(
        f"- **Runs Audited:** `{su2_total}` (`STRICT_PASS`: {n_strict}, `LSB_DAMPED_PASS`: {n_lsb}, "
        f"`UNRESOLVED_NUMERICAL`: {n_unres_gate}) | **Mean $y^+$ Range:** "
        f"`{_fmt_num(min(yplus_vals) if yplus_vals else None, '.3f')}` – "
        f"`{_fmt_num(max(yplus_vals) if yplus_vals else None, '.3f')}` (gate `<= 1.5`) | "
        f"**Median $|\\Delta C_D|$ vs XFoil:** `{_fmt_num(float(np.median(dcds)) if dcds else None, '.2f')}%`"
    )
    md.append(
        f"- **NASA-STD-7009B `CredibilityEvidenceCard` Placards:** "
        f"`GREEN`: {n_green}, `AMBER`: {n_amber}, `RED`: {n_red} "
        "(Self-assessment ONLY — does NOT constitute NASA certification, FAA airworthiness approval, or a one-shot build guarantee.)"
    )
    md.append("")
    md.append(
        "| Design ID | Scenario | Arm | Re | Mach | XFoil CD | SU2 CD | Delta CD (%) | y+ | Gate Tier | Placard | K_max_tilde |"
    )
    md.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: |")
    for r in su2_runs:
        re_s = f"{r['reynolds']/1e5:.2f}e5" if r["reynolds"] is not None else "N/A"
        md.append(
            f"| `{r['design_id']}` | `{r['scenario_id']}` | {arm_display_name(r['arm'], short=True)} | "
            f"{re_s} | {_fmt_num(r['mach'], '.3f')} | {_fmt_num(r['xfoil_cd'], '.5f')} | "
            f"{_fmt_num(r['su2_cd'], '.5f')} | {_fmt_num(r['delta_cd_pct'], '+.2f')} | "
            f"{_fmt_num(r['mean_yplus'], '.3f')} | `{r['gate_tier']}` | `{r['placard_level']}` | "
            f"{_fmt_num(r['k_max_tilde'], '.3f')} |"
        )
    md.append("")

    # Table 6: CEGIS Pre vs Post Dev-OOD
    md.append("## 6. Stage C Dev-OOD CEGIS Retraining (`Pre-CEGIS` vs `Round 1` vs `Post-CEGIS`)")
    md.append("")
    eval_comp = cegis_data.get("eval_comparison") or {}
    pre_reg = eval_comp.get("pre_cegis") or {}
    r1_reg = eval_comp.get("round_1") or {}
    post_reg = eval_comp.get("post_cegis") or {}
    regimes = list(dict.fromkeys([*pre_reg.keys(), *r1_reg.keys(), *post_reg.keys()]))
    md.append(
        "| Dev Regime | Pre-CEGIS Pass (%) | Round 1 Pass (%) | Post-CEGIS Pass (%) | "
        "Lift (pp) | Post Compat (%) | Post Median m_safe |"
    )
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for reg in regimes:
        p0 = float((pre_reg.get(reg) or {}).get("tier_l_pass_rate", 0.0)) * 100.0
        p1 = float((r1_reg.get(reg) or {}).get("tier_l_pass_rate", 0.0)) * 100.0 if reg in r1_reg else None
        p2 = float((post_reg.get(reg) or {}).get("tier_l_pass_rate", 0.0)) * 100.0
        c2 = float((post_reg.get(reg) or {}).get("compat_ok_rate", 0.0)) * 100.0
        ms2 = (post_reg.get(reg) or {}).get("median_m_safe")
        md.append(
            f"| `{reg}` | {p0:.1f}% | {(_fmt_num(p1, '.1f') + '%') if p1 is not None else 'N/A'} | "
            f"{p2:.1f}% | {p2 - p0:+.1f} | {c2:.1f}% | {_fmt_num(ms2, '+.3f')} |"
        )
    md.append("")
    rounds = cegis_data.get("rounds") or []
    if rounds:
        md.append("### 6b. CEGIS Round Harvest & Fine-Tune Summary")
        md.append("")
        md.append(
            "| Round | Total Rows | Pos / Neg | Arctic Pos / Neg | Falsifier (Tested / Surv / Fals / Unres) | "
            "Best Epoch | Best Val Loss | Wall (s) |"
        )
        md.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for rnd in rounds:
            fs = rnd.get("falsifier_summary") or {}
            fh = rnd.get("finetune_history") or {}
            md.append(
                f"| {rnd.get('round_idx')} | {rnd.get('n_cegis_rows', 0)} | "
                f"{rnd.get('n_pos_rows', 0)} / {rnd.get('n_neg_rows', 0)} | "
                f"{rnd.get('arctic_pos_rows', 0)} / {rnd.get('arctic_neg_rows', 0)} | "
                f"{fs.get('tested', 0)} / {fs.get('survived', 0)} / {fs.get('falsified', 0)} / {fs.get('unresolved', 0)} | "
                f"{fh.get('best_epoch', 'N/A')} | {_fmt_num(fh.get('best_val_loss'), '.5f')} | "
                f"{_fmt_num(fh.get('wall_time_s'), '.1f')} |"
            )
        md.append("")

    md_path = out_path / "freeze_summary_tables.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # Build LaTeX (booktabs)
    # ------------------------------------------------------------------
    tex: list[str] = [
        "% Auto-generated by veriaero.reporting.tables — zero hand-typed numbers.",
        "% Requires \\usepackage{booktabs}",
        "",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Confirmatory 5-Arm Ablation Summary ($n=" + str(len(scenario_ids)) + r"$ Held-Out Scenarios).}",
        r"\label{tab:ablation_summary}",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Arm & HV Mean $\pm$ SD & HV Median (IQR) & Mean Feas. & Unique BOMs & Unres. (\%) \\",
        r"\midrule",
    ]
    for arm in arms:
        st = arm_stats[arm]
        tex.append(
            f"{_latex_escape(arm_display_name(arm))} & "
            f"{st['hv_mean']:,.1f} $\\pm$ {st['hv_std']:,.1f} & "
            f"{st['hv_median']:,.1f} ({st['hv_iqr']:,.1f}) & "
            f"{st['feas_mean']:.1f} & {st['boms_mean']:.1f} & {st['unresolved_rate_pct']:.1f}\\% \\\\"
        )
    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])

    if pairwise:
        tex.extend(
            [
                r"\begin{table}[htbp]",
                r"\centering",
                r"\caption{Paired Nonparametric Statistical Tests (Arm 4 vs.\ Comparators, Holm-Bonferroni Adjusted).}",
                r"\label{tab:ablation_stats}",
                r"\begin{tabular}{llrrrrl}",
                r"\toprule",
                r"Metric & Comparator & Median Diff & Rank-Biserial & Wilcoxon $p$ & Holm $p$ & Sig. \\",
                r"\midrule",
            ]
        )
        for rec in pairwise:
            p_holm = rec["wilcoxon_p_holm"] if rec["wilcoxon_p_holm"] is not None else rec["sign_p_holm"]
            tex.append(
                f"{_latex_escape(rec['metric'])} & {_latex_escape(arm_display_name(rec['comparator'], short=True))} & "
                f"{_fmt_num(rec['median_diff'], '+.2f')} & {_fmt_num(rec['rank_biserial'], '+.3f')} & "
                f"{_fmt_pval(rec['wilcoxon_p'])} & {_fmt_pval(p_holm)} & {_latex_escape(_sig_stars(p_holm))} \\\\"
            )
        tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])

    # Table 4 LaTeX: P_ops 100
    tex.extend(
        [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{100-Scenario Operational Feasibility ($P_{\text{ops}}$) with 95\% Wilson Confidence Intervals.}",
            r"\label{tab:p_ops_100}",
            r"\begin{tabular}{lccc}",
            r"\toprule",
            r"Arm & $P_{\text{ops}}$ Tier-L (95\% CI) & $P_{\text{ops}}$ Tier-H1 (95\% CI) & Median Wall (ms) \\",
            r"\midrule",
        ]
    )
    for arm in pops_arms:
        ps = pops_summary[arm]
        pl = float(ps.get("p_ops_tier_l", 0.0)) * 100.0
        pl_ci = ps.get("p_ops_tier_l_ci95") or [0.0, 0.0]
        ph1 = float(ps.get("p_ops_tier_h1", 0.0)) * 100.0
        ph1_ci = ps.get("p_ops_tier_h1_ci95") or [0.0, 0.0]
        tex.append(
            f"{_latex_escape(arm_display_name(arm))} & "
            f"{pl:.1f}\\% [{100*pl_ci[0]:.1f}, {100*pl_ci[1]:.1f}] & "
            f"{ph1:.1f}\\% [{100*ph1_ci[0]:.1f}, {100*ph1_ci[1]:.1f}] & "
            f"{float(ps.get('median_wall_ms', 0.0)):.1f} \\\\"
        )
    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])

    # Table 6 LaTeX: CEGIS Dev-OOD
    tex.extend(
        [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{Stage C Dev-OOD CEGIS Retraining Zero-Shot Tier-L Pass Rate Lift.}",
            r"\label{tab:cegis_dev_lift}",
            r"\begin{tabular}{lrrrr}",
            r"\toprule",
            r"Dev Regime & Pre-CEGIS (\%) & Round 1 (\%) & Post-CEGIS (\%) & Lift (pp) \\",
            r"\midrule",
        ]
    )
    for reg in regimes:
        p0 = float((pre_reg.get(reg) or {}).get("tier_l_pass_rate", 0.0)) * 100.0
        p1 = float((r1_reg.get(reg) or {}).get("tier_l_pass_rate", 0.0)) * 100.0 if reg in r1_reg else None
        p2 = float((post_reg.get(reg) or {}).get("tier_l_pass_rate", 0.0)) * 100.0
        p1_str = f"{p1:.1f}\\%" if p1 is not None else "N/A"
        tex.append(
            f"{_latex_escape(reg)} & {p0:.1f}\\% & {p1_str} & {p2:.1f}\\% & {p2 - p0:+.1f} \\\\"
        )
    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])

    tex_path = out_path / "freeze_summary_tables.tex"
    tex_path.write_text("\n".join(tex) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # Build Machine-Readable Manifest
    # ------------------------------------------------------------------
    manifest = {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": input_prov,
        "outputs": {
            "md": _sanitize_manifest_path(md_path),
            "tex": _sanitize_manifest_path(tex_path),
        },
        "headline_kpis": {
            "n_ablation_scenarios": len(scenario_ids),
            "ablation_by_arm": arm_stats,
            "p_ops_summary_by_arm": pops_summary,
            "su2_audit": {
                "n_runs": su2_total,
                "resolved_pass": su2_pass,
                "resolved_violation": su2_viol,
                "unresolved_numerical": su2_unres,
                "strict_pass": n_strict,
                "lsb_damped_pass": n_lsb,
                "placard_counts": {"GREEN": n_green, "AMBER": n_amber, "RED": n_red},
            },
            "cegis_dev_regimes": {
                reg: {
                    "pre_pass_rate": float((pre_reg.get(reg) or {}).get("tier_l_pass_rate", 0.0)),
                    "post_pass_rate": float((post_reg.get(reg) or {}).get("tier_l_pass_rate", 0.0)),
                }
                for reg in regimes
            },
        },
    }
    manifest_path = out_path / "freeze_summary_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "md": md_path,
        "tex": tex_path,
        "manifest": manifest_path,
    }
