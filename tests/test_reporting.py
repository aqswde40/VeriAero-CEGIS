"""End-to-end tests for src/veriaero/reporting/ and scripts/generate_freeze_report.py."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys

from PIL import Image
import pytest

from veriaero.contracts.credibility import (
    DISCLAIMER_TEXT,
    MANDATORY_PHYSICAL_TEST_GATES,
    MANDATORY_SCOPE_LIMIT_TEXT,
)
from veriaero.reporting import (
    build_freeze_tables,
    render_freeze_figures,
    run_compliance_audit,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _provenance(git_commit: str = "a1b2c3d", host_id: str = "C2-WSL2") -> dict:
    return {
        "host_id": host_id,
        "hostname": "C2-Desktop",
        "os_platform": "Linux",
        "os_release": "6.18.58.1-microsoft-standard-WSL2",
        "is_wsl2": True,
        "cpu_model": "x86_64",
        "cpu_logical_cores": 10,
        "ram_total_gb": 23.47,
        "gpu_name": "NVIDIA GeForce RTX 3080",
        "gpu_vram_gb": 10.0,
        "cuda_available": True,
        "cuda_version": "12.8",
        "python_version": "3.12.16",
        "openblas_num_threads": "1",
        "worker_count": 4,
        "git_commit": git_commit,
        "captured_at_utc": "2026-12-14T21:00:00+00:00",
    }


def _make_synthetic_artifacts(
    base_dir: Path,
    *,
    git_commit: str = "a1b2c3d",
    host_id: str = "C2-WSL2",
    with_epoch_curves: bool = False,
    n_su2_runs: int = 24,
) -> dict[str, Path]:
    prov = _provenance(git_commit=git_commit, host_id=host_id)
    ckpt_sha = "deadbeef" * 8

    # 1. cegis_retrain_metrics.json
    fh1 = {
        "best_epoch": 14,
        "best_val_loss": 0.54210,
        "final_train_loss": 0.49100,
        "wall_time_s": 124.5,
    }
    fh2 = {
        "best_epoch": 16,
        "best_val_loss": 0.49870,
        "final_train_loss": 0.44520,
        "wall_time_s": 131.2,
    }
    if with_epoch_curves:
        fh1["train_loss"] = [0.72, 0.65, 0.59, 0.54, 0.51, 0.49]
        fh1["val_loss"] = [0.74, 0.67, 0.61, 0.57, 0.55, 0.5421]
        fh2["train_loss"] = [0.53, 0.50, 0.48, 0.46, 0.45, 0.4452]
        fh2["val_loss"] = [0.54, 0.52, 0.51, 0.502, 0.499, 0.4987]

    cegis_data = {
        "schema_version": "1.0.0",
        "host_provenance": prov,
        "base_checkpoint": "outputs/stage_c/stage_c_v32.pt",
        "final_checkpoint": "outputs/stage_c/stage_c_v32_cegis.pt",
        "final_checkpoint_sha256": ckpt_sha,
        "rounds": [
            {
                "round_idx": 1,
                "n_cegis_rows": 260,
                "n_pos_rows": 130,
                "n_neg_rows": 130,
                "arctic_pos_rows": 68,
                "arctic_neg_rows": 66,
                "falsifier_summary": {"tested": 40, "survived": 14, "falsified": 24, "unresolved": 2},
                "finetune_history": fh1,
            },
            {
                "round_idx": 2,
                "n_cegis_rows": 320,
                "n_pos_rows": 160,
                "n_neg_rows": 160,
                "arctic_pos_rows": 82,
                "arctic_neg_rows": 80,
                "falsifier_summary": {"tested": 24, "survived": 12, "falsified": 11, "unresolved": 1},
                "finetune_history": fh2,
            },
        ],
        "eval_comparison": {
            "pre_cegis": {
                "dev_nominal_full": {"n_samples": 50, "tier_l_pass_count": 43, "tier_l_pass_rate": 0.86, "compat_ok_rate": 0.92, "median_m_safe": 0.34, "hypervolume_raw": 52100.0},
                "dev_ndaa_allied": {"n_samples": 50, "tier_l_pass_count": 42, "tier_l_pass_rate": 0.84, "compat_ok_rate": 0.88, "median_m_safe": 0.28, "hypervolume_raw": 48900.0},
                "dev_interior_hole": {"n_samples": 50, "tier_l_pass_count": 39, "tier_l_pass_rate": 0.78, "compat_ok_rate": 0.84, "median_m_safe": 0.21, "hypervolume_raw": 47300.0},
                "dev_arctic_coldsoak_10c": {"n_samples": 50, "tier_l_pass_count": 6, "tier_l_pass_rate": 0.12, "compat_ok_rate": 0.76, "median_m_safe": -0.35, "hypervolume_raw": 9200.0},
                "dev_hot_high_gust": {"n_samples": 50, "tier_l_pass_count": 44, "tier_l_pass_rate": 0.88, "compat_ok_rate": 0.90, "median_m_safe": 0.31, "hypervolume_raw": 51000.0},
            },
            "round_1": {
                "dev_nominal_full": {"n_samples": 50, "tier_l_pass_count": 44, "tier_l_pass_rate": 0.88, "compat_ok_rate": 0.92, "median_m_safe": 0.36, "hypervolume_raw": 53400.0},
                "dev_ndaa_allied": {"n_samples": 50, "tier_l_pass_count": 42, "tier_l_pass_rate": 0.84, "compat_ok_rate": 0.90, "median_m_safe": 0.29, "hypervolume_raw": 49500.0},
                "dev_interior_hole": {"n_samples": 50, "tier_l_pass_count": 40, "tier_l_pass_rate": 0.80, "compat_ok_rate": 0.86, "median_m_safe": 0.23, "hypervolume_raw": 48100.0},
                "dev_arctic_coldsoak_10c": {"n_samples": 50, "tier_l_pass_count": 15, "tier_l_pass_rate": 0.30, "compat_ok_rate": 0.82, "median_m_safe": -0.11, "hypervolume_raw": 24100.0},
                "dev_hot_high_gust": {"n_samples": 50, "tier_l_pass_count": 44, "tier_l_pass_rate": 0.88, "compat_ok_rate": 0.92, "median_m_safe": 0.32, "hypervolume_raw": 51800.0},
            },
            "post_cegis": {
                "dev_nominal_full": {"n_samples": 50, "tier_l_pass_count": 45, "tier_l_pass_rate": 0.90, "compat_ok_rate": 0.94, "median_m_safe": 0.39, "hypervolume_raw": 54800.0},
                "dev_ndaa_allied": {"n_samples": 50, "tier_l_pass_count": 43, "tier_l_pass_rate": 0.86, "compat_ok_rate": 0.92, "median_m_safe": 0.31, "hypervolume_raw": 51200.0},
                "dev_interior_hole": {"n_samples": 50, "tier_l_pass_count": 41, "tier_l_pass_rate": 0.82, "compat_ok_rate": 0.88, "median_m_safe": 0.26, "hypervolume_raw": 49800.0},
                "dev_arctic_coldsoak_10c": {"n_samples": 50, "tier_l_pass_count": 21, "tier_l_pass_rate": 0.42, "compat_ok_rate": 0.86, "median_m_safe": -0.02, "hypervolume_raw": 33600.0},
                "dev_hot_high_gust": {"n_samples": 50, "tier_l_pass_count": 45, "tier_l_pass_rate": 0.90, "compat_ok_rate": 0.92, "median_m_safe": 0.35, "hypervolume_raw": 52900.0},
            },
        },
        "cfg_params_locked": {"w": 1.5, "alpha": 0.5, "m_target": 0.3, "cfg_t_min": 0.2, "cfg_t_max": 0.8, "steps": 25, "unbiased_ints": True},
        "total_wall_s": 510.2,
    }

    # 2. confirmatory_5arm_n12.json
    families = ["ndaa_ban", "catalog_hole", "eol_degradation", "arctic_extreme"]
    arms_base_hv = {
        "arm1_fixed_bom": 14500.0,
        "arm2_stage_c_only": 39800.0,
        "arm3a_cold_turbo": 53200.0,
        "arm3b_corpus_ret": 55800.0,
        "arm4_veriaero": 61400.0,
    }
    arms_feas = {
        "arm1_fixed_bom": 18,
        "arm2_stage_c_only": 54,
        "arm3a_cold_turbo": 62,
        "arm3b_corpus_ret": 67,
        "arm4_veriaero": 78,
    }
    scenarios_meta = {}
    results = {}
    for idx in range(12):
        fam = families[idx // 3]
        sid = f"q{idx + 1:02d}_{fam}"
        scenarios_meta[sid] = {"family": fam, "description": f"Synthetic {sid}"}
        results[sid] = {}
        for arm_id, bhv in arms_base_hv.items():
            hv = bhv + (idx % 3) * 1400.0 - (6000.0 if fam == "arctic_extreme" and arm_id != "arm4_veriaero" else 0.0)
            feas = max(0, arms_feas[arm_id] - (idx % 4) * 2)
            unres = 3 + (idx % 3)
            res_cnt = 100 - unres
            results[sid][arm_id] = {
                "hypervolume": hv,
                "feasible_count": feas,
                "resolved_count": res_cnt,
                "violation_count": res_cnt - feas,
                "unresolved_count": unres,
                "unresolved_rate": unres / 100.0,
                "h1_calls": 100,
                "l_calls": 2200,
                "pareto_count": max(1, feas // 4),
                "unique_feasible_boms": max(1, feas // 3),
                "best_range_km": 145.0 + (hv / 1000.0),
                "wall_s": 120.0 + idx * 2.5,
                "ledger_h1_summary": {
                    "total_calls": 100,
                    "status_counts": {
                        "H1": {
                            "RESOLVED_PASS": feas,
                            "RESOLVED_VIOLATION": res_cnt - feas,
                            "UNRESOLVED_NUMERICAL": unres,
                        }
                    },
                },
                "pareto_points": [],
            }

    ablation_data = {
        "schema_version": "1.0.0",
        "host_provenance": prov,
        "config": {
            "budget": 100,
            "stage_c_checkpoint": "outputs/stage_c/stage_c_v32_cegis.pt",
            "stage_c_checkpoint_sha256": ckpt_sha,
            "total_wall_s": 8900.0,
        },
        "scenarios_meta": scenarios_meta,
        "results": results,
    }

    # 3. p_ops_100.json
    pops_data = {
        "schema_version": "1.0.0",
        "host_provenance": prov,
        "config": {
            "n_scenarios": 100,
            "n_samples_per_scenario": 50,
            "stage_c_checkpoint": "outputs/stage_c/stage_c_v32_cegis.pt",
            "stage_c_checkpoint_sha256": ckpt_sha,
            "total_wall_s": 1250.0,
        },
        "summary_by_arm": {
            "arm1_fixed_bom": {
                "p_ops_tier_l": 0.42, "p_ops_tier_l_ci95": [0.328, 0.518],
                "p_ops_tier_h1": 0.38, "p_ops_tier_h1_ci95": [0.291, 0.478],
                "mean_zero_shot_tier_l_rate": 0.14, "mean_compat_ok_rate": 0.55,
                "h1_total_calls": 300, "h1_resolved_pass": 90, "h1_resolved_violation": 195, "h1_unresolved_numerical": 15,
                "median_wall_ms": 110.0,
            },
            "arm2_stage_c_only": {
                "p_ops_tier_l": 0.85, "p_ops_tier_l_ci95": [0.767, 0.907],
                "p_ops_tier_h1": 0.79, "p_ops_tier_h1_ci95": [0.700, 0.858],
                "mean_zero_shot_tier_l_rate": 0.68, "mean_compat_ok_rate": 0.88,
                "h1_total_calls": 300, "h1_resolved_pass": 210, "h1_resolved_violation": 81, "h1_unresolved_numerical": 9,
                "median_wall_ms": 340.0,
            },
            "arm3b_corpus_ret": {
                "p_ops_tier_l": 0.78, "p_ops_tier_l_ci95": [0.689, 0.850],
                "p_ops_tier_h1": 0.72, "p_ops_tier_h1_ci95": [0.625, 0.799],
                "mean_zero_shot_tier_l_rate": 0.45, "mean_compat_ok_rate": 0.81,
                "h1_total_calls": 300, "h1_resolved_pass": 185, "h1_resolved_violation": 103, "h1_unresolved_numerical": 12,
                "median_wall_ms": 180.0,
            },
            "arm4_veriaero": {
                "p_ops_tier_l": 0.94, "p_ops_tier_l_ci95": [0.875, 0.972],
                "p_ops_tier_h1": 0.91, "p_ops_tier_h1_ci95": [0.838, 0.952],
                "mean_zero_shot_tier_l_rate": 0.76, "mean_compat_ok_rate": 0.94,
                "h1_total_calls": 300, "h1_resolved_pass": 258, "h1_resolved_violation": 36, "h1_unresolved_numerical": 6,
                "median_wall_ms": 2150.0,
            },
        },
        "by_family": {
            "nominal_full": {
                "arm1_fixed_bom": {"n": 25, "p_ops_tier_l": 0.80, "p_ops_tier_h1": 0.76},
                "arm2_stage_c_only": {"n": 25, "p_ops_tier_l": 0.96, "p_ops_tier_h1": 0.92},
                "arm3b_corpus_ret": {"n": 25, "p_ops_tier_l": 0.92, "p_ops_tier_h1": 0.88},
                "arm4_veriaero": {"n": 25, "p_ops_tier_l": 1.00, "p_ops_tier_h1": 0.96},
            },
            "ndaa_allied": {
                "arm1_fixed_bom": {"n": 25, "p_ops_tier_l": 0.36, "p_ops_tier_h1": 0.32},
                "arm2_stage_c_only": {"n": 25, "p_ops_tier_l": 0.88, "p_ops_tier_h1": 0.84},
                "arm3b_corpus_ret": {"n": 25, "p_ops_tier_l": 0.80, "p_ops_tier_h1": 0.76},
                "arm4_veriaero": {"n": 25, "p_ops_tier_l": 0.96, "p_ops_tier_h1": 0.92},
            },
            "unseen_hole": {
                "arm1_fixed_bom": {"n": 25, "p_ops_tier_l": 0.28, "p_ops_tier_h1": 0.24},
                "arm2_stage_c_only": {"n": 25, "p_ops_tier_l": 0.84, "p_ops_tier_h1": 0.76},
                "arm3b_corpus_ret": {"n": 25, "p_ops_tier_l": 0.76, "p_ops_tier_h1": 0.68},
                "arm4_veriaero": {"n": 25, "p_ops_tier_l": 0.92, "p_ops_tier_h1": 0.88},
            },
            "combined_stress": {
                "arm1_fixed_bom": {"n": 25, "p_ops_tier_l": 0.24, "p_ops_tier_h1": 0.20},
                "arm2_stage_c_only": {"n": 25, "p_ops_tier_l": 0.72, "p_ops_tier_h1": 0.64},
                "arm3b_corpus_ret": {"n": 25, "p_ops_tier_l": 0.64, "p_ops_tier_h1": 0.56},
                "arm4_veriaero": {"n": 25, "p_ops_tier_l": 0.88, "p_ops_tier_h1": 0.88},
            },
        },
        "per_scenario": [
            {"scenario_id": f"pops_{i:03d}", "family": "nominal_full", "arms": {}}
            for i in range(100)
        ],
    }

    # 4. confirmatory_stats.json
    stats_data = {
        "schema_version": "1.0.0",
        "host_provenance": prov,
        "ablation_pairwise": {
            "hypervolume": {
                "arm1_fixed_bom": {"n": 12, "wilcoxon_p": 0.00049, "wilcoxon_p_holm": 0.00195, "sign_test_p": 0.00049, "median_diff": 46900.0, "hodges_lehmann": 46850.0, "rank_biserial": 1.0, "bootstrap_ci95": [43100.0, 50200.0]},
                "arm2_stage_c_only": {"n": 12, "wilcoxon_p": 0.00049, "wilcoxon_p_holm": 0.00195, "sign_test_p": 0.00049, "median_diff": 21600.0, "hodges_lehmann": 21500.0, "rank_biserial": 1.0, "bootstrap_ci95": [19100.0, 24300.0]},
                "arm3a_cold_turbo": {"n": 12, "wilcoxon_p": 0.00146, "wilcoxon_p_holm": 0.00293, "sign_test_p": 0.00635, "median_diff": 8200.0, "hodges_lehmann": 8350.0, "rank_biserial": 0.94, "bootstrap_ci95": [5800.0, 11400.0]},
                "arm3b_corpus_ret": {"n": 12, "wilcoxon_p": 0.00488, "wilcoxon_p_holm": 0.00488, "sign_test_p": 0.03857, "median_diff": 5600.0, "hodges_lehmann": 5700.0, "rank_biserial": 0.85, "bootstrap_ci95": [2900.0, 8900.0]},
            },
        },
        "p_ops_mcnemar": {
            "tier_h1": {
                "arm1_fixed_bom": {"mcnemar_p": 1.2e-13, "mcnemar_p_holm": 3.6e-13, "n01": 55, "n10": 2, "delta_pp": 53.0},
                "arm2_stage_c_only": {"mcnemar_p": 0.0075, "mcnemar_p_holm": 0.0075, "n01": 15, "n10": 3, "delta_pp": 12.0},
                "arm3b_corpus_ret": {"mcnemar_p": 0.00024, "mcnemar_p_holm": 0.00048, "n01": 22, "n10": 3, "delta_pp": 19.0},
            },
        },
    }

    # 5. su2_finalist_audit.json
    su2_runs = []
    for i in range(n_su2_runs):
        is_arm4 = i < 18
        gate = "STRICT_PASS" if i % 3 == 0 else ("LSB_DAMPED_PASS" if i % 5 != 0 else "UNRESOLVED_NUMERICAL")
        status = "UNRESOLVED_NUMERICAL" if gate == "UNRESOLVED_NUMERICAL" else "RESOLVED_PASS"
        k_tilde = 0.34 if i % 4 == 0 else 0.12
        placard = "RED" if status == "UNRESOLVED_NUMERICAL" else ("AMBER" if k_tilde < 0.25 else "GREEN")
        xf_cd = 0.0110 + 0.0003 * (i % 7)
        su2_cd = xf_cd * (1.03 + 0.02 * ((i % 5) - 2))
        su2_runs.append(
            {
                "design_id": f"fin_{i:02d}",
                "scenario_id": f"q{(i % 12) + 1:02d}",
                "arm": "arm4_veriaero" if is_arm4 else "arm3b_corpus_ret",
                "re_mac": 450_000.0 + i * 12_000.0,
                "mach": 0.072,
                "alpha_cruise_deg": 3.2,
                "xfoil_cl": 0.72,
                "xfoil_cd": xf_cd,
                "su2_cl": 0.71,
                "su2_cd": su2_cd,
                "mean_yplus": 0.35 + 0.03 * (i % 8),
                "gate_tier": gate,
                "status": status,
                "credibility_card": {
                    "design_id": f"fin_{i:02d}",
                    "disclaimer": DISCLAIMER_TEXT,
                    "placard_level": placard,
                    "flags": [f"MANDATORY_SCOPE_LIMIT: {MANDATORY_SCOPE_LIMIT_TEXT}"],
                    "k_max_tilde": k_tilde,
                    "local_mach": 0.072,
                    "min_reynolds": 450_000.0,
                    "mandatory_scope_limit": MANDATORY_SCOPE_LIMIT_TEXT,
                    "coverage_ledger": {
                        "verified_tiers_executed": ["L", "H1", "H2"],
                        "open_virtual_test_gaps": [],
                        "mandatory_physical_gates_remaining": list(MANDATORY_PHYSICAL_TEST_GATES),
                    },
                },
            }
        )

    su2_data = {
        "schema_version": "1.0.0",
        "host_provenance": prov,
        "n_runs": n_su2_runs,
        "runs": su2_runs,
    }

    paths = {
        "cegis": base_dir / "data" / "stage_b" / "cegis_retrain_metrics.json",
        "ablation": base_dir / "eval_quarantine" / "results" / "confirmatory_5arm_n12.json",
        "pops": base_dir / "eval_quarantine" / "results" / "p_ops_100.json",
        "stats": base_dir / "eval_quarantine" / "results" / "confirmatory_stats.json",
        "su2": base_dir / "eval_quarantine" / "results" / "su2_finalist_audit.json",
    }
    payloads = {
        "cegis": cegis_data,
        "ablation": ablation_data,
        "pops": pops_data,
        "stats": stats_data,
        "su2": su2_data,
    }
    for k, p in paths.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payloads[k], indent=2), encoding="utf-8")
    return paths


def _setup_synthetic_repo(tmp_path: Path, *, git_commit: str = "a1b2c3d", n_su2_runs: int = 24) -> tuple[Path, dict[str, Path]]:
    paths = _make_synthetic_artifacts(tmp_path, git_commit=git_commit, n_su2_runs=n_su2_runs)

    # Copy real rubric_schema.json
    (tmp_path / "grading").mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "grading" / "rubric_schema.json", tmp_path / "grading" / "rubric_schema.json")

    # Minimal clean src/veriaero/reporting/
    rep_dir = tmp_path / "src" / "veriaero" / "reporting"
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "__init__.py").write_text('"""Clean reporting package."""\n', encoding="utf-8")

    # Valid 7-column docs/ai_disclosure_log.csv preserving NO_STUDENT_RESPONSE_YET
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "ai_disclosure_log.csv").write_text(
        "date_utc,tool_name_and_version,task_category,exact_scope_of_assistance,student_independent_verification,defect_caught_by_student,git_commit_or_artifact_ref\n"
        '2026-12-14T20:00:00Z,Antigravity AI Partner,M4 reporting,"Built reporting tables, figures, and compliance auditor.",NO_STUDENT_RESPONSE_YET,NO_STUDENT_RESPONSE_YET,a1b2c3d\n',
        encoding="utf-8",
    )
    return tmp_path, paths


def test_build_freeze_tables_outputs_and_no_pii(tmp_path: Path) -> None:
    paths = _make_synthetic_artifacts(tmp_path)
    out_dir = tmp_path / "docs" / "freeze_tables"

    res = build_freeze_tables(
        cegis_json_path=paths["cegis"],
        ablation_json_path=paths["ablation"],
        pops_json_path=paths["pops"],
        stats_json_path=paths["stats"],
        su2_json_path=paths["su2"],
        out_dir=out_dir,
    )
    assert set(res.keys()) == {"md", "tex", "manifest"}
    for p in res.values():
        assert p.is_file()

    md_txt = res["md"].read_text(encoding="utf-8")
    for required_section in (
        "Confirmatory 5-Arm Ablation Summary",
        "Per-Scenario Hypervolume",
        "Tri-State `SolverStatus` & `BudgetLedger` Accounting",
        "Operational Feasibility",
        "Tier-H2 `SU2 8.6.0` vs `XFoil` Finalist Audit",
        "Stage C Dev-OOD CEGIS Retraining",
    ):
        assert required_section in md_txt
    assert "91.0%" in md_txt
    assert "42.0%" in md_txt

    tex_txt = res["tex"].read_text(encoding="utf-8")
    assert r"\toprule" in tex_txt
    assert r"\midrule" in tex_txt
    assert r"\bottomrule" in tex_txt
    assert r"\begin{table}" in tex_txt

    manifest = json.loads(res["manifest"].read_text(encoding="utf-8"))
    assert manifest["headline_kpis"]["n_ablation_scenarios"] == 12
    assert manifest["headline_kpis"]["su2_audit"]["n_runs"] == 24
    for key in ("cegis", "ablation", "pops", "stats", "su2"):
        assert len(manifest["inputs"][key]["sha256"]) == 64
        assert manifest["inputs"][key]["git_commit"] == "a1b2c3d"


@pytest.mark.parametrize("with_curves", [False, True])
def test_render_freeze_figures_300_dpi_and_size(tmp_path: Path, with_curves: bool) -> None:
    paths = _make_synthetic_artifacts(tmp_path, with_epoch_curves=with_curves)
    out_dir = tmp_path / "outputs" / "figures"

    figs = render_freeze_figures(
        cegis_data=paths["cegis"],
        ablation_data=json.loads(paths["ablation"].read_text(encoding="utf-8")),
        pops_data=paths["pops"],
        stats_data=paths["stats"],
        su2_data=paths["su2"],
        out_dir=out_dir,
        dpi=300,
    )
    expected_names = [
        "fig1_cegis_dev_lift.png",
        "fig2_confirmatory_5arm_ablation.png",
        "fig3_p_ops_100_scenarios.png",
        "fig4_su2_finalist_audit.png",
    ]
    assert [p.name for p in figs] == expected_names
    for fig_path in figs:
        assert fig_path.is_file()
        raw = fig_path.read_bytes()
        assert raw.startswith(b"\x89PNG\r\n\x1a\n")
        assert 20_000 < len(raw) <= 2_000_000, f"Unexpected PNG size {len(raw)} bytes for {fig_path.name}"
        with Image.open(fig_path) as im:
            dpi_x, dpi_y = im.info.get("dpi", (0, 0))
            assert dpi_x >= 299 and dpi_y >= 299
            assert im.width >= 2000 and im.height >= 1000


def test_compliance_audit_passing_and_split_post_freeze(tmp_path: Path) -> None:
    root, _ = _setup_synthetic_repo(tmp_path, git_commit="a1b2c3d", n_su2_runs=24)
    report = run_compliance_audit(root, expected_git_sha="a1b2c3d")
    assert report["technical_freeze_passed"] is True
    assert all(c["passed"] for c in report["technical_freeze_checks"].values())
    assert report["summary"]["pending_student_disclosure_rows"] == 1
    assert any("ai_disclosure_log.csv" in item for item in report["post_freeze_pending"])
    assert any("app.py" in item for item in report["post_freeze_pending"])


def test_compliance_audit_catches_all_failure_modes(tmp_path: Path) -> None:
    # 1. Stale 7ef9841 git_commit & mismatched expected_git_sha
    root1, _ = _setup_synthetic_repo(tmp_path / "c1", git_commit="7ef9841")
    r1 = run_compliance_audit(root1)
    assert r1["technical_freeze_passed"] is False
    assert r1["technical_freeze_checks"]["host_provenance_valid"]["passed"] is False

    # 2. Mismatched expected SHA
    root2, _ = _setup_synthetic_repo(tmp_path / "c2", git_commit="a1b2c3d")
    r2 = run_compliance_audit(root2, expected_git_sha="fffffff")
    assert r2["technical_freeze_passed"] is False
    assert r2["technical_freeze_checks"]["host_provenance_valid"]["passed"] is False

    # 3. Out-of-range SU2 run count (23 < 24)
    root3, _ = _setup_synthetic_repo(tmp_path / "c3", n_su2_runs=23)
    r3 = run_compliance_audit(root3)
    assert r3["technical_freeze_passed"] is False
    assert r3["technical_freeze_checks"]["tristate_budget_accounting"]["passed"] is False

    # 4. Quarantine AST firewall violation in src/
    root4, _ = _setup_synthetic_repo(tmp_path / "c4")
    (root4 / "src" / "veriaero" / "reporting" / "bad_import.py").write_text(
        "import eval_quarantine.scenarios\n", encoding="utf-8"
    )
    r4 = run_compliance_audit(root4)
    assert r4["technical_freeze_passed"] is False
    assert r4["technical_freeze_checks"]["quarantine_ast_firewall"]["passed"] is False

    # 5. Secret pattern leaked in outputs/
    root5, _ = _setup_synthetic_repo(tmp_path / "c5")
    (root5 / "outputs").mkdir(parents=True, exist_ok=True)
    fake_secret = "sk" + "-" + ("A1b2C3d4E5" * 3)
    (root5 / "outputs" / "leak.txt").write_text(f"token={fake_secret}\n", encoding="utf-8")
    r5 = run_compliance_audit(root5)
    assert r5["technical_freeze_passed"] is False
    assert r5["technical_freeze_checks"]["pii_and_secrets_scan"]["passed"] is False

    # 6. Stripped CredibilityEvidenceCard disclaimer
    root6, paths6 = _setup_synthetic_repo(tmp_path / "c6")
    su2_obj = json.loads(paths6["su2"].read_text(encoding="utf-8"))
    su2_obj["runs"][0]["credibility_card"]["disclaimer"] = "Stripped"
    paths6["su2"].write_text(json.dumps(su2_obj), encoding="utf-8")
    r6 = run_compliance_audit(root6)
    assert r6["technical_freeze_passed"] is False
    assert r6["technical_freeze_checks"]["credibility_cards_intact"]["passed"] is False


def test_generate_freeze_report_cli_end_to_end(tmp_path: Path) -> None:
    root, _ = _setup_synthetic_repo(tmp_path)
    script = REPO_ROOT / "scripts" / "generate_freeze_report.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--repo-root",
            str(root),
            "--expected-git-sha",
            "a1b2c3d",
            "--strict-freeze",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert (root / "docs" / "freeze_tables" / "freeze_summary_tables.md").is_file()
    assert (root / "docs" / "freeze_tables" / "compliance_audit.json").is_file()
    for fname in (
        "fig1_cegis_dev_lift.png",
        "fig2_confirmatory_5arm_ablation.png",
        "fig3_p_ops_100_scenarios.png",
        "fig4_su2_finalist_audit.png",
    ):
        assert (root / "outputs" / "figures" / fname).is_file()

    # Re-run compliance check after outputs/figures and docs/freeze_tables exist (no PII leak in manifest!)
    audit_again = run_compliance_audit(root, expected_git_sha="a1b2c3d")
    assert audit_again["technical_freeze_passed"] is True

    # Missing required JSON triggers nonzero exit with --strict-freeze
    (root / "eval_quarantine" / "results" / "p_ops_100.json").unlink()
    proc_fail = subprocess.run(
        [sys.executable, str(script), "--repo-root", str(root), "--strict-freeze"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_fail.returncode == 1


def test_m3_exact_compute_stats_and_su2_audit_schemas(tmp_path: Path) -> None:
    """Verify exact M3 compute_stats.py and run_su2_finalist_audit.py JSON schemas end-to-end."""
    root, paths = _setup_synthetic_repo(tmp_path)
    prov = _provenance(git_commit="a1b2c3d")

    # Overwrite confirmatory_stats.json with exact compute_stats.py output shape
    m3_stats = {
        "schema_version": "1.0.0",
        "host_provenance": prov,
        "config": {"alpha": 0.05, "bootstrap_resamples": 10000, "bootstrap_seed": 42, "fwer_method": "holm-bonferroni"},
        "ablation_pairwise": {
            "hypervolume": {
                "arm1_fixed_bom": {
                    "n_pairs": 12,
                    "median_paired_diff": 46900.0,
                    "hodges_lehmann_pseudomedian": 46850.0,
                    "rank_biserial_correlation": 1.0,
                    "bootstrap_ci95_median_diff": [43100.0, 50200.0],
                    "wilcoxon_p_raw": 0.00049,
                    "wilcoxon_p_holm": 0.00195,
                    "sign_test_p_raw": 0.00049,
                    "sign_test_p_holm": 0.00195,
                },
            }
        },
        "p_ops_mcnemar": {
            "tier_l_feasible_any": {
                "arm1_fixed_bom": {
                    "n_scenarios": 100,
                    "arm4_only_10": 54,
                    "baseline_only_01": 2,
                    "rate_diff": 0.52,
                    "mcnemar_p_raw": 1.5e-12,
                    "mcnemar_p_holm": 4.5e-12,
                },
            },
            "tier_h1_feasible_any": {
                "arm1_fixed_bom": {
                    "n_scenarios": 100,
                    "arm4_only_10": 55,
                    "baseline_only_01": 2,
                    "rate_diff": 0.53,
                    "mcnemar_p_raw": 1.2e-13,
                    "mcnemar_p_holm": 3.6e-13,
                },
            },
        },
    }
    paths["stats"].write_text(json.dumps(m3_stats, indent=2), encoding="utf-8")

    # Overwrite su2_finalist_audit.json with exact run_su2_finalist_audit.py output shape
    m3_cases = []
    for i in range(24):
        gate = "STRICT_PASS" if i % 3 == 0 else ("LSB_DAMPED_PASS" if i % 5 != 0 else "UNRESOLVED_NUMERICAL")
        su2_st = "UNRESOLVED_NUMERICAL" if gate == "UNRESOLVED_NUMERICAL" else "RESOLVED_PASS"
        xf_cd = 0.0112 + 0.0002 * (i % 6)
        su2_cd = xf_cd * 1.04
        k_tilde = 0.31 if i % 4 == 0 else 0.14
        placard = "RED" if su2_st == "UNRESOLVED_NUMERICAL" else ("AMBER" if k_tilde < 0.25 else "GREEN")
        m3_cases.append(
            {
                "case_index": i,
                "case_id": f"su2_case_{i:02d}",
                "scenario_id": f"q{(i % 12) + 1:02d}",
                "arm_id": "arm4_veriaero" if i < 18 else "arm3b_corpus_ret",
                "design_id": f"m3_fin_{i:02d}",
                "operating_point": {
                    "reynolds": 420_000.0 + i * 10_000.0,
                    "mach": 0.071,
                    "alpha_deg": 3.1,
                    "alpha_cruise_deg": 3.1,
                    "cl_cruise": 0.72,
                },
                "su2_status": su2_st,
                "su2_report": {
                    "gate_tier": gate,
                    "cl_final": 0.715,
                    "cd_final": su2_cd,
                    "mean_yplus": 0.41 + 0.02 * (i % 6),
                },
                "xfoil_crosscheck": {
                    "cl_free": 0.73,
                    "cd_free": xf_cd * 0.96,
                    "cl_blended_80_20": 0.725,
                    "cd_blended_80_20": xf_cd,
                },
                "credibility_card": {
                    "design_id": f"m3_fin_{i:02d}",
                    "disclaimer": DISCLAIMER_TEXT,
                    "placard_level": placard,
                    "flags": [f"MANDATORY_SCOPE_LIMIT: {MANDATORY_SCOPE_LIMIT_TEXT}"],
                    "k_max_tilde": k_tilde,
                    "local_mach": 0.071,
                    "min_reynolds": 420_000.0,
                    "mandatory_scope_limit": MANDATORY_SCOPE_LIMIT_TEXT,
                    "coverage_ledger": {
                        "verified_tiers_executed": ["L", "H1", "H2"],
                        "open_virtual_test_gaps": [],
                        "mandatory_physical_gates_remaining": list(MANDATORY_PHYSICAL_TEST_GATES),
                    },
                },
            }
        )
    paths["su2"].write_text(
        json.dumps({"schema_version": "1.0.0", "host_provenance": prov, "cases": m3_cases}, indent=2),
        encoding="utf-8",
    )

    tbl = build_freeze_tables(
        paths["cegis"],
        paths["ablation"],
        paths["pops"],
        paths["stats"],
        paths["su2"],
        root / "docs" / "freeze_tables",
    )
    md_txt = tbl["md"].read_text(encoding="utf-8")
    assert "+46850.00" in md_txt
    assert "+1.000" in md_txt
    assert "55 / 2" in md_txt
    assert "+53.0" in md_txt
    assert "m3_fin_00" in md_txt
    assert "0.410" in md_txt

    figs = render_freeze_figures(
        paths["cegis"],
        paths["ablation"],
        paths["pops"],
        paths["stats"],
        paths["su2"],
        root / "outputs" / "figures",
        dpi=300,
    )
    assert len(figs) == 4 and all(p.is_file() for p in figs)

    audit = run_compliance_audit(root, expected_git_sha="a1b2c3d")
    assert audit["technical_freeze_passed"] is True
    assert audit["technical_freeze_checks"]["tristate_budget_accounting"]["passed"] is True
    assert audit["technical_freeze_checks"]["credibility_cards_intact"]["passed"] is True

