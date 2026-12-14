"""Confirmatory Nonparametric Statistical Testing & Effect-Size Reporting.

Reads ``confirmatory_5arm_n12.json`` and ``p_ops_100.json`` and computes:
1. Paired two-sided Wilcoxon signed-rank test + exact Binomial Sign test
   across n = 12 held-out scenarios (Arm 4 vs Arms 1, 2, 3a, 3b) for:
   ``hypervolume``, ``feasible_count``, ``unique_feasible_boms``, ``best_range_km``.
2. Holm-Bonferroni step-down FWER adjustment across the 4 pairwise tests per metric.
3. Effect sizes: median paired difference, Hodges-Lehmann pseudomedian,
   matched-pairs rank-biserial correlation, and 95% bootstrap CIs (B=10000, seed=42).
4. Exact McNemar test + Holm-Bonferroni on the 100-scenario P_ops sweep
   (Arm 4 vs Arms 1, 2, 3b) for both Tier-L and Tier-H1 operational feasibility.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from veriaero.contracts.types import HostProvenance  # noqa: E402

ABLATION_METRICS: tuple[str, ...] = (
    "hypervolume",
    "feasible_count",
    "unique_feasible_boms",
    "best_range_km",
)

ABLATION_BASELINES: tuple[str, ...] = (
    "arm1_fixed_bom",
    "arm2_stage_c_only",
    "arm3a_cold_turbo",
    "arm3b_corpus_ret",
)

POPS_BASELINES: tuple[str, ...] = (
    "arm1_fixed_bom",
    "arm2_stage_c_only",
    "arm3b_corpus_ret",
)


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Step-down Holm-Bonferroni FWER-adjusted p-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    p_arr = np.asarray([float(p) for p in p_values], dtype=np.float64)
    order = np.argsort(p_arr, kind="mergesort")
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        scaled = float(p_arr[idx]) * float(m - rank)
        running_max = min(1.0, max(running_max, scaled))
        adj[idx] = running_max
    return [float(v) for v in adj]


def hodges_lehmann_pseudomedian(diffs: Sequence[float] | np.ndarray) -> float:
    """Exact Hodges-Lehmann pseudomedian (median of all Walsh averages (d_i + d_j)/2)."""
    d = np.asarray(diffs, dtype=np.float64)
    if d.size == 0:
        return 0.0
    i_idx, j_idx = np.triu_indices(d.size)
    walsh = 0.5 * (d[i_idx] + d[j_idx])
    return float(np.median(walsh))


def rank_biserial_correlation(diffs: Sequence[float] | np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation r = (W+ - W-) / (W+ + W-) in [-1, 1]."""
    d = np.asarray(diffs, dtype=np.float64)
    nz = d[np.abs(d) > 1e-12]
    if nz.size == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(nz), method="average")
    w_pos = float(np.sum(ranks[nz > 0]))
    w_neg = float(np.sum(ranks[nz < 0]))
    w_tot = w_pos + w_neg
    if w_tot <= 0.0:
        return 0.0
    return float((w_pos - w_neg) / w_tot)


def paired_bootstrap_ci(
    diffs: Sequence[float] | np.ndarray,
    stat_fn: Any,
    n_boot: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> list[float]:
    """Nonparametric percentile bootstrap 95% CI on paired differences."""
    d = np.asarray(diffs, dtype=np.float64)
    if d.size == 0:
        return [0.0, 0.0]
    if np.all(d == d[0]):
        v = float(stat_fn(d))
        return [v, v]
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, d.size, size=(int(n_boot), d.size))
    samples = d[idx]
    if stat_fn is np.median:
        boot_vals = np.median(samples, axis=1)
    else:
        boot_vals = np.array([stat_fn(row) for row in samples], dtype=np.float64)
    lo = float(np.percentile(boot_vals, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_vals, 100.0 * (1.0 - alpha / 2.0)))
    return [lo, hi]


def paired_comparison(
    arm4_vals: Sequence[float] | np.ndarray,
    base_vals: Sequence[float] | np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired Wilcoxon, Binomial Sign test, HL pseudomedian, r_rb, & bootstrap CIs."""
    a4 = np.asarray(arm4_vals, dtype=np.float64)
    b = np.asarray(base_vals, dtype=np.float64)
    if a4.shape != b.shape:
        raise ValueError(f"Mismatched paired shapes: {a4.shape} vs {b.shape}")

    diffs = a4 - b
    nz = diffs[np.abs(diffs) > 1e-12]
    n_pos = int(np.sum(diffs > 1e-12))
    n_neg = int(np.sum(diffs < -1e-12))
    n_ties = int(diffs.size - n_pos - n_neg)
    n_nonzero = n_pos + n_neg

    if n_nonzero == 0:
        w_stat, w_p = 0.0, 1.0
        sign_p = 1.0
    else:
        w_res = stats.wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
        w_stat = float(w_res.statistic)
        w_p = float(w_res.pvalue)
        sign_res = stats.binomtest(n_pos, n=n_nonzero, p=0.5, alternative="two-sided")
        sign_p = float(sign_res.pvalue)

    hl = hodges_lehmann_pseudomedian(diffs)
    med_diff = float(np.median(diffs)) if diffs.size else 0.0
    r_rb = rank_biserial_correlation(diffs)
    ci_med = paired_bootstrap_ci(diffs, np.median, n_boot=n_boot, seed=seed)
    ci_hl = paired_bootstrap_ci(diffs, hodges_lehmann_pseudomedian, n_boot=n_boot, seed=seed)

    return {
        "n_pairs": int(diffs.size),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_ties": n_ties,
        "mean_arm4": float(np.mean(a4)) if a4.size else 0.0,
        "mean_baseline": float(np.mean(b)) if b.size else 0.0,
        "median_arm4": float(np.median(a4)) if a4.size else 0.0,
        "median_baseline": float(np.median(b)) if b.size else 0.0,
        "median_paired_diff": med_diff,
        "hodges_lehmann_pseudomedian": hl,
        "rank_biserial_correlation": r_rb,
        "bootstrap_ci95_median_diff": ci_med,
        "bootstrap_ci95_hl": ci_hl,
        "wilcoxon_stat": w_stat,
        "wilcoxon_p_raw": w_p,
        "sign_test_p_raw": sign_p,
    }


def exact_mcnemar_test(
    arm4_bools: Sequence[bool],
    base_bools: Sequence[bool],
) -> dict[str, Any]:
    """Exact two-sided McNemar test using discordant pairs (b = 10, c = 01)."""
    if len(arm4_bools) != len(base_bools):
        raise ValueError("Mismatched paired boolean lengths for McNemar test")
    n = len(arm4_bools)
    a_11 = sum(1 for x, y in zip(arm4_bools, base_bools) if x and y)
    b_10 = sum(1 for x, y in zip(arm4_bools, base_bools) if x and not y)
    c_01 = sum(1 for x, y in zip(arm4_bools, base_bools) if not x and y)
    d_00 = sum(1 for x, y in zip(arm4_bools, base_bools) if not x and not y)

    n_disc = b_10 + c_01
    if n_disc == 0:
        p_raw = 1.0
    else:
        p_raw = float(stats.binomtest(b_10, n=n_disc, p=0.5, alternative="two-sided").pvalue)

    rate_arm4 = float((a_11 + b_10) / max(n, 1))
    rate_base = float((a_11 + c_01) / max(n, 1))
    return {
        "n_scenarios": int(n),
        "both_pass_11": int(a_11),
        "arm4_only_10": int(b_10),
        "baseline_only_01": int(c_01),
        "both_fail_00": int(d_00),
        "discordant_pairs": int(n_disc),
        "rate_arm4": rate_arm4,
        "rate_baseline": rate_base,
        "rate_diff": float(rate_arm4 - rate_base),
        "mcnemar_p_raw": p_raw,
    }


def compute_all_stats(
    ablation_data: Mapping[str, Any] | None,
    pops_data: Mapping[str, Any] | None,
    n_boot: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute full confirmatory ablation and P_ops statistical suite."""
    ablation_pairwise: dict[str, Any] = {}
    if ablation_data is not None:
        results = ablation_data.get("results", {})
        scen_ids = sorted(results.keys())
        for metric in ABLATION_METRICS:
            per_base: dict[str, dict[str, Any]] = {}
            raw_w_ps: list[float] = []
            raw_s_ps: list[float] = []
            valid_baselines: list[str] = []

            for base_arm in ABLATION_BASELINES:
                if not all("arm4_veriaero" in results[s] and base_arm in results[s] for s in scen_ids):
                    continue
                a4_raw = [results[s]["arm4_veriaero"].get(metric) for s in scen_ids]
                b_raw = [results[s][base_arm].get(metric) for s in scen_ids]
                n_null_a4 = sum(1 for v in a4_raw if v is None)
                n_null_b = sum(1 for v in b_raw if v is None)
                # For best_range_km when feasible_count == 0, infeasible designs achieve 0.0 km range
                a4_vec = [0.0 if v is None else float(v) for v in a4_raw]
                b_vec = [0.0 if v is None else float(v) for v in b_raw]

                comp = paired_comparison(a4_vec, b_vec, n_boot=n_boot, seed=seed)
                comp["n_imputed_infeasible_arm4"] = int(n_null_a4)
                comp["n_imputed_infeasible_baseline"] = int(n_null_b)
                per_base[base_arm] = comp
                raw_w_ps.append(comp["wilcoxon_p_raw"])
                raw_s_ps.append(comp["sign_test_p_raw"])
                valid_baselines.append(base_arm)

            adj_w = holm_bonferroni(raw_w_ps)
            adj_s = holm_bonferroni(raw_s_ps)
            for base_arm, pw_h, ps_h in zip(valid_baselines, adj_w, adj_s):
                per_base[base_arm]["wilcoxon_p_holm"] = float(pw_h)
                per_base[base_arm]["sign_test_p_holm"] = float(ps_h)
                per_base[base_arm]["significant_holm_05"] = bool(pw_h < alpha)
            ablation_pairwise[metric] = per_base

    p_ops_mcnemar: dict[str, Any] = {}
    if pops_data is not None:
        per_scen = pops_data.get("per_scenario", [])
        for tier_field in ("tier_l_feasible_any", "tier_h1_feasible_any"):
            per_base_mc: dict[str, dict[str, Any]] = {}
            raw_ps: list[float] = []
            valid_b: list[str] = []
            for base_arm in POPS_BASELINES:
                rows = [
                    r for r in per_scen if "arm4_veriaero" in r.get("arms", {}) and base_arm in r.get("arms", {})
                ]
                if not rows:
                    continue
                a4_b = [bool(r["arms"]["arm4_veriaero"][tier_field]) for r in rows]
                bs_b = [bool(r["arms"][base_arm][tier_field]) for r in rows]
                mc = exact_mcnemar_test(a4_b, bs_b)
                per_base_mc[base_arm] = mc
                raw_ps.append(mc["mcnemar_p_raw"])
                valid_b.append(base_arm)

            adj_mc = holm_bonferroni(raw_ps)
            for base_arm, p_h in zip(valid_b, adj_mc):
                per_base_mc[base_arm]["mcnemar_p_holm"] = float(p_h)
                per_base_mc[base_arm]["significant_holm_05"] = bool(p_h < alpha)
            p_ops_mcnemar[tier_field] = per_base_mc

    provenance = HostProvenance.capture()
    return {
        "schema_version": "1.0.0",
        "host_provenance": provenance.model_dump(),
        "config": {
            "alpha": float(alpha),
            "bootstrap_resamples": int(n_boot),
            "bootstrap_seed": int(seed),
            "fwer_method": "holm-bonferroni",
        },
        "ablation_pairwise": ablation_pairwise,
        "p_ops_mcnemar": p_ops_mcnemar,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute confirmatory nonparametric stats and effect sizes.")
    parser.add_argument(
        "--ablation-json",
        type=Path,
        default=REPO_ROOT / "eval_quarantine" / "results" / "confirmatory_5arm_n12.json",
    )
    parser.add_argument(
        "--pops-json",
        type=Path,
        default=REPO_ROOT / "eval_quarantine" / "results" / "p_ops_100.json",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "eval_quarantine" / "results" / "confirmatory_stats.json",
    )
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ablation_data = (
        json.loads(args.ablation_json.read_text(encoding="utf-8"))
        if args.ablation_json.is_file()
        else None
    )
    pops_data = (
        json.loads(args.pops_json.read_text(encoding="utf-8"))
        if args.pops_json.is_file()
        else None
    )
    if ablation_data is None and pops_data is None:
        raise FileNotFoundError(
            f"Neither {args.ablation_json} nor {args.pops_json} exists."
        )

    stats_payload = compute_all_stats(
        ablation_data=ablation_data,
        pops_data=pops_data,
        n_boot=int(args.n_boot),
        seed=int(args.seed),
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(stats_payload, indent=2), encoding="utf-8")
    print(f"[DONE] Saved confirmatory statistics to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
