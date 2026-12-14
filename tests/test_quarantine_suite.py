"""Fast unit and integrity tests for eval_quarantine/ harness & statistical suite."""

from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import sys
from unittest.mock import MagicMock

import numpy as np
import pytest
from scipy import stats
from scipy.stats.qmc import Sobol

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from eval_quarantine.compute_stats import (  # noqa: E402
    compute_all_stats,
    exact_mcnemar_test,
    hodges_lehmann_pseudomedian,
    holm_bonferroni,
    paired_comparison,
    rank_biserial_correlation,
)
from eval_quarantine.run_su2_finalist_audit import (  # noqa: E402
    run_single_su2_case,
    select_su2_finalists,
)
from eval_quarantine.scenarios import (  # noqa: E402
    DEV_HOLE_EXCLUDED_SKUS,
    DEV_INTERIOR_HOLE_EXCLUDED_SKUS,
    DEV_OOD_SCENARIO_IDS,
    HELD_OUT_12_SCENARIOS,
    apply_scenario_spec,
    generate_100_p_ops_scenarios,
    validate_catalog_mask_nonempty,
)
from veriaero.baselines.arm1_fixed_bom import resolve_arm1_locked_skus  # noqa: E402
from veriaero.contracts.schema import DesignIR, ProblemSchema  # noqa: E402
from veriaero.contracts.types import SolverStatus  # noqa: E402
from veriaero.physics.tier_l_uav import TierLUAVOracle  # noqa: E402
from veriaero.solvers.su2_runner import CGridQualityReport, SU2ConvergenceReport  # noqa: E402
from veriaero.solvers.xfoil_runner import XFoilPolarPoint, XFoilRunResult  # noqa: E402

SCHEMA_PATH = REPO_ROOT / "configs" / "uav25kg_schema.json"


@pytest.fixture(scope="module")
def schema() -> ProblemSchema:
    return ProblemSchema.from_json_file(SCHEMA_PATH)


def test_held_out_12_scenarios_disjoint_and_valid_masks(schema: ProblemSchema) -> None:
    """All 12 held-out scenarios are disjoint from Dev-OOD, retain >=1 SKU/cat, and resolve Arm 1."""
    assert len(HELD_OUT_12_SCENARIOS) == 12
    fam_counts = Counter(s.family for s in HELD_OUT_12_SCENARIOS)
    assert fam_counts == {
        "ndaa_ban": 3,
        "catalog_hole": 3,
        "eol_degradation": 3,
        "arctic_extreme": 3,
    }

    ids = [s.scenario_id for s in HELD_OUT_12_SCENARIOS]
    assert len(set(ids)) == 12
    assert set(ids).isdisjoint(set(DEV_OOD_SCENARIO_IDS))

    base_dcir_before = {
        it.sku_id: it.specs["cell_dcir_25c_mohm"]
        for it in schema.catalog.by_category("cell")
    }

    for spec in HELD_OUT_12_SCENARIOS:
        if spec.excluded_skus is not None:
            assert spec.excluded_skus != DEV_HOLE_EXCLUDED_SKUS
            assert spec.excluded_skus != DEV_INTERIOR_HOLE_EXCLUDED_SKUS

        s_schema, scen, allowed, excluded = apply_scenario_spec(schema, spec)
        assert validate_catalog_mask_nonempty(s_schema, allowed, excluded)
        assert "cold_soak_takeoff" in scen

        # Verify EoL mutation did not mutate base_schema and preserves V*Ah/m energy consistency
        if spec.eol_dcir_mult != 1.0 or spec.eol_cap_mult != 1.0:
            for item in s_schema.catalog.by_category("cell"):
                calc_wh_kg = (
                    item.specs["cell_v_nom"]
                    * item.specs["cell_capacity_ah"]
                    / item.specs["cell_mass_kg"]
                )
                assert abs(item.specs["cell_specific_energy_wh_kg"] - calc_wh_kg) < 1e-6

        locked_skus, anchor_u = resolve_arm1_locked_skus(
            schema=s_schema,
            allowed_origins=allowed,
            excluded_skus=excluded,
            allow_one_time_resnap=True,
        )
        assert set(locked_skus.keys()) == set(s_schema.catalog_categories())
        assert anchor_u.shape == (s_schema.dim,)
        for cat, sid in locked_skus.items():
            sku_obj = s_schema.catalog.get(sid)
            if allowed is not None:
                assert sku_obj.origin_tier in allowed
            if excluded is not None:
                assert sid not in excluded

    # Base schema must remain completely untouched
    for it in schema.catalog.by_category("cell"):
        assert it.specs["cell_dcir_25c_mohm"] == base_dcir_before[it.sku_id]


def test_held_out_12_scenarios_nonempty_tier_l_feasible_set(schema: ProblemSchema) -> None:
    """Every held-out scenario (including -20C cold-soak q11) has >= 1 Tier-L feasible design."""
    sobol = Sobol(d=schema.dim, scramble=True, seed=123)
    u_sobol = sobol.random_base2(m=9)  # 512 probes max; breaks early on first feasible

    # Targeted Arctic/high-stress probe seeds (high N_p, large lift rotor, 120A/integrated ESC)
    idx = {v.name: v.index for v in schema.variables}
    arctic_candidates: list[np.ndarray] = []
    for np_val in (9, 10):
        for ns_val in (11, 12):
            for d_rot in (0.62, 0.66):
                for spec_e, dcir in ((232.0, 14.0), (212.0, 14.0), (220.0, 18.0)):
                    x = schema.baseline_vector().copy()
                    x[idx["batt_n_series"]] = float(ns_val)
                    x[idx["batt_n_parallel"]] = float(np_val)
                    x[idx["lift_rotor_diameter_m"]] = d_rot
                    x[idx["wing_area_m2"]] = 1.20
                    x[idx["aspect_ratio"]] = 12.5
                    x[idx["lift_motor_mass_per_thrust_kg_n"]] = 0.0028
                    x[idx["lift_motor_kv"]] = 110.0
                    x[idx["esc_thermal_t_max_c"]] = 120.0
                    x[idx["cell_specific_energy_wh_kg"]] = spec_e
                    x[idx["cell_dcir_25c_mohm"]] = dcir
                    x[idx["cell_max_c_rate"]] = 10.0
                    arctic_candidates.append(schema.normalize(x))

    for spec in HELD_OUT_12_SCENARIOS:
        s_schema, scen, allowed, excluded = apply_scenario_spec(schema, spec)
        tl = TierLUAVOracle(schema=s_schema)
        n_arctic = len(arctic_candidates) if spec.family == "arctic_extreme" else 0
        probes = list(arctic_candidates) if n_arctic else []
        probes.extend(list(u_sobol))

        found_feas = False
        for i, u in enumerate(probes):
            raw_x = s_schema.denormalize(u, unbiased_ints=(i >= n_arctic))
            ir = s_schema.snap_design(
                raw_x,
                design_id=f"probe_{spec.scenario_id}_{i}",
                allowed_origins=allowed,
                excluded_skus=excluded,
                tie_break_policy="headroom" if spec.family == "arctic_extreme" else "cost",
            )
            res = tl.evaluate(ir, scenario=scen)
            if res.status == SolverStatus.RESOLVED_PASS and bool(ir.metadata.get("compat_ok", True)):
                found_feas = True
                break
        assert found_feas, f"Scenario {spec.scenario_id} had empty Tier-L feasible set in probe!"


def test_generate_100_p_ops_scenarios_stratified_and_deterministic(schema: ProblemSchema) -> None:
    """100 P_ops scenarios: 25/family, non-empty masks, cold_soak wired, deterministic."""
    s1 = generate_100_p_ops_scenarios(schema, seed=202612)
    s2 = generate_100_p_ops_scenarios(schema, seed=202612)
    assert len(s1) == 100
    assert s1 == s2

    fam_counts = Counter(sp.family for sp in s1)
    assert fam_counts == {
        "nominal_full": 25,
        "ndaa_allied": 25,
        "random_catalog_hole": 25,
        "combined_stress_eol_allied": 25,
    }
    for sp in s1:
        s_schema, scen, allowed, excluded = apply_scenario_spec(schema, sp)
        assert validate_catalog_mask_nonempty(s_schema, allowed, excluded)
        assert scen["cold_soak_takeoff"] in (0.0, 1.0)


def test_compute_stats_nonparametric_and_mcnemar() -> None:
    """Verify Wilcoxon, Binomial Sign, Holm-Bonferroni, Hodges-Lehmann, rank-biserial, and McNemar."""
    # Holm-Bonferroni check
    adj = holm_bonferroni([0.01, 0.04, 0.03, 0.20])
    # Sorted: 0.01 (*4 = 0.04), 0.03 (*3 = 0.09), 0.04 (*2 = 0.08 -> monotonic max = 0.09), 0.20 (*1 = 0.20)
    assert adj == pytest.approx([0.04, 0.09, 0.09, 0.20], abs=1e-12)

    # Hodges-Lehmann & rank-biserial check
    diffs = np.array([1.0, 2.0, 3.0, 4.0])
    assert hodges_lehmann_pseudomedian(diffs) == pytest.approx(2.5, abs=1e-12)
    assert rank_biserial_correlation(diffs) == pytest.approx(1.0, abs=1e-12)
    assert rank_biserial_correlation(np.array([-2.0, -4.0, -6.0])) == pytest.approx(-1.0, abs=1e-12)

    # All-zero ties must not crash Wilcoxon
    tie_comp = paired_comparison([5.0, 5.0, 5.0], [5.0, 5.0, 5.0], n_boot=200, seed=42)
    assert tie_comp["wilcoxon_p_raw"] == 1.0
    assert tie_comp["sign_test_p_raw"] == 1.0

    # Exact McNemar check
    a4_b = [True] * 12 + [False] * 2 + [True] * 6 + [False] * 5  # b=12, c=2
    bs_b = [False] * 12 + [True] * 2 + [True] * 6 + [False] * 5
    mc = exact_mcnemar_test(a4_b, bs_b)
    expected_p = float(stats.binomtest(12, 14, 0.5, alternative="two-sided").pvalue)
    assert mc["arm4_only_10"] == 12 and mc["baseline_only_01"] == 2
    assert mc["mcnemar_p_raw"] == pytest.approx(expected_p, abs=1e-12)

    # End-to-end compute_all_stats on synthetic n=12 ablation + n=100 P_ops
    rng = np.random.default_rng(7)
    ablation_mock = {"results": {}}
    for i in range(12):
        sid = f"q{i+1:02d}"
        ablation_mock["results"][sid] = {
            "arm4_veriaero": {
                "hypervolume": 200000.0 + i * 5000.0,
                "feasible_count": 20 + i,
                "unique_feasible_boms": 5 + (i % 3),
                "best_range_km": 165.0 + i * 0.5,
            },
            "arm1_fixed_bom": {
                "hypervolume": 90000.0 + i * 2000.0,
                "feasible_count": 6,
                "unique_feasible_boms": 1,
                "best_range_km": None if i < 3 else 145.0,
            },
            "arm2_stage_c_only": {
                "hypervolume": 130000.0 + i * 3000.0,
                "feasible_count": 10,
                "unique_feasible_boms": 3,
                "best_range_km": 152.0,
            },
            "arm3a_cold_turbo": {
                "hypervolume": 150000.0 + i * 2500.0,
                "feasible_count": 12,
                "unique_feasible_boms": 4,
                "best_range_km": 155.0,
            },
            "arm3b_corpus_ret": {
                "hypervolume": 160000.0 + i * 2500.0,
                "feasible_count": 14,
                "unique_feasible_boms": 4,
                "best_range_km": 157.0,
            },
        }

    pops_mock = {"per_scenario": []}
    for i in range(100):
        a4_ok = i < 95
        a1_ok = i < 65
        a2_ok = i < 82
        a3b_ok = i < 78
        pops_mock["per_scenario"].append(
            {
                "scenario_id": f"pops_{i:03d}",
                "family": "nominal_full",
                "arms": {
                    "arm4_veriaero": {"tier_l_feasible_any": a4_ok, "tier_h1_feasible_any": a4_ok},
                    "arm1_fixed_bom": {"tier_l_feasible_any": a1_ok, "tier_h1_feasible_any": a1_ok},
                    "arm2_stage_c_only": {"tier_l_feasible_any": a2_ok, "tier_h1_feasible_any": a2_ok},
                    "arm3b_corpus_ret": {"tier_l_feasible_any": a3b_ok, "tier_h1_feasible_any": a3b_ok},
                },
            }
        )

    out = compute_all_stats(ablation_mock, pops_mock, n_boot=500, seed=42)
    assert out["ablation_pairwise"]["hypervolume"]["arm1_fixed_bom"]["wilcoxon_p_holm"] < 0.01
    assert out["ablation_pairwise"]["best_range_km"]["arm1_fixed_bom"]["n_imputed_infeasible_baseline"] == 3
    assert out["p_ops_mcnemar"]["tier_h1_feasible_any"]["arm1_fixed_bom"]["mcnemar_p_holm"] < 1e-5


def test_su2_finalist_selection_and_phase1_timeout_guard(
    schema: ProblemSchema,
    tmp_path: Path,
) -> None:
    """Verify 24 finalist selection + dedup fallback + Phase-1 timeout guard (mocked SU2/XFoil)."""
    base_ir = schema.snap_design(schema.baseline_vector(), design_id="fin_base")

    def _make_pt(design_id: str, x_shift: float, rng_km: float) -> dict:
        x = schema.baseline_vector().copy()
        x[0] = float(np.clip(x[0] + x_shift, 0.85, 1.55))
        ir = schema.snap_design(x, design_id=design_id)
        return {
            "design_id": design_id,
            "selected_skus": dict(ir.selected_skus),
            "topology": dict(ir.topology),
            "objectives": {
                "verified_range_km": rng_km,
                "domestic_bom_cost_usd": 2500.0,
                "cold_oei_margin": 0.12,
            },
            "design_ir": ir.model_dump(),
            "alpha_cruise_deg": 2.4,
            "re_mac": 450_000.0,
            "mach": 0.0705,
            "cl_cruise": 0.58,
            "k_max_tilde": 0.62,
            "res_h1_status": "RESOLVED_PASS",
            "xfoil_gl8_summary": {
                "cd_wing_prof_h1": 0.0105,
                "cl_oas": 0.58,
                "l_over_d_h1": 14.2,
                "alpha_2d_deg": 2.1,
                "cl_2d_target": 0.59,
                "xfoil_cd_free": 0.0095,
                "xfoil_cd_tripped": 0.0140,
                "xfoil_cd_blended": 0.0104,
                "re_station": 445_000.0,
            },
        }

    # Build 12 scenarios with enough points (including an intentional duplicate)
    results = {}
    for s_idx in range(12):
        sid = f"q{s_idx+1:02d}"
        p_a4_1 = _make_pt(f"a4_{sid}_1", 0.02 * s_idx, 165.0 + s_idx)
        p_a4_dup = _make_pt(f"a4_{sid}_dup", 0.02 * s_idx, 164.0 + s_idx)  # identical geometry -> same snap_key
        p_a4_2 = _make_pt(f"a4_{sid}_2", -0.02 * (s_idx + 1), 160.0 + s_idx)
        results[sid] = {
            "arm4_veriaero": {"pareto_points": [p_a4_1, p_a4_dup, p_a4_2]},
            "arm1_fixed_bom": {"pareto_points": [_make_pt(f"a1_{sid}", 0.15 + 0.01 * s_idx, 145.0)]},
            "arm2_stage_c_only": {"pareto_points": [_make_pt(f"a2_{sid}", 0.25 + 0.01 * s_idx, 152.0)]},
            "arm3b_corpus_ret": {"pareto_points": [_make_pt(f"a3b_{sid}", 0.35 + 0.01 * s_idx, 155.0)]},
        }

    finalists = select_su2_finalists({"results": results}, n_runs=24)
    assert len(finalists) == 24
    assert sum(1 for f in finalists if f["arm_id"] == "arm4_veriaero") == 18
    assert sum(1 for f in finalists if f["arm_id"] != "arm4_veriaero") == 6
    assert len({(f["snap_key"], f["scenario_id"]) for f in finalists}) == 24

    def _fake_cgrid(airfoil_coords, out_su2_path, **kwargs):
        Path(out_su2_path).write_text("NDIME= 2\n", encoding="utf-8")
        return CGridQualityReport(
            mesh_path=Path(out_su2_path),
            n_quads=51852,
            min_scaled_jacobian=0.45,
            first_layer_dy=2e-5,
            progression_normal=1.08,
            estimated_yplus=0.52,
        )

    fake_xf = MagicMock()
    fake_xf.run_polar.side_effect = [
        XFoilRunResult(
            status=SolverStatus.RESOLVED_PASS,
            points=(XFoilPolarPoint(2.1, 0.59, 0.0095, 0.002, -0.05, 0.4, 0.9),),
        ),
        XFoilRunResult(
            status=SolverStatus.RESOLVED_PASS,
            points=(XFoilPolarPoint(2.1, 0.57, 0.0140, 0.004, -0.05, 0.05, 0.05),),
        ),
        XFoilRunResult(
            status=SolverStatus.RESOLVED_PASS,
            points=(XFoilPolarPoint(2.1, 0.59, 0.0095, 0.002, -0.05, 0.4, 0.9),),
        ),
        XFoilRunResult(
            status=SolverStatus.RESOLVED_PASS,
            points=(XFoilPolarPoint(2.1, 0.57, 0.0140, 0.004, -0.05, 0.05, 0.05),),
        ),
    ]

    # Case A: Phase-1 timeout/fail WITHOUT restart.dat -> MUST NOT call run_case_with_continuation
    mock_su2_timeout = MagicMock()
    mock_su2_timeout.run_case.return_value = (
        SolverStatus.UNRESOLVED_NUMERICAL,
        None,
        "SU2 timed out after 900.0s",
    )
    out_timeout = run_single_su2_case(
        finalist=finalists[0],
        workdir=tmp_path / "su2_timeout",
        su2_runner=mock_su2_timeout,
        xfoil_runner=fake_xf,
        cgrid_fn=_fake_cgrid,
    )
    mock_su2_timeout.run_case.assert_called_once()
    mock_su2_timeout.run_case_with_continuation.assert_not_called()
    assert out_timeout["su2_status"] == SolverStatus.UNRESOLVED_NUMERICAL.value
    assert out_timeout["phase_used"] == "phase1_mg3_aborted_no_restart"
    assert out_timeout["credibility_card"]["placard_level"] == "RED"

    # Case B: Phase-1 writes restart.dat but misses gate -> MUST call run_case_with_continuation(..., skip_phase1_if_restart_exists=True)
    case_b_dir = tmp_path / "su2_polish" / finalists[1]["case_id"]
    case_b_dir.mkdir(parents=True, exist_ok=True)
    mock_su2_polish = MagicMock()

    def _phase1_writes_restart(workdir, cfg_filename):
        (Path(workdir) / "restart.dat").write_text("RESTART", encoding="utf-8")
        return SolverStatus.UNRESOLVED_NUMERICAL, None, "Failed dual low-Re gate"

    mock_su2_polish.run_case.side_effect = _phase1_writes_restart
    mock_su2_polish.run_case_with_continuation.return_value = (
        SolverStatus.RESOLVED_PASS,
        SU2ConvergenceReport(
            gate_tier="STRICT_PASS",
            passed=True,
            final_log10_rms_rho=-6.4,
            cl_final=0.585,
            cd_final=0.0108,
            cl_delta_window=2e-5,
            cd_delta_window=1e-5,
            mean_yplus=0.61,
            iterations_completed=1200,
            reason="STRICT_PASS",
            final_log10_rms_rhou=-4.8,
        ),
        None,
    )
    out_polish = run_single_su2_case(
        finalist=finalists[1],
        workdir=tmp_path / "su2_polish",
        su2_runner=mock_su2_polish,
        xfoil_runner=fake_xf,
        cgrid_fn=_fake_cgrid,
    )
    mock_su2_polish.run_case.assert_called_once()
    mock_su2_polish.run_case_with_continuation.assert_called_once()
    assert mock_su2_polish.run_case_with_continuation.call_args.kwargs["skip_phase1_if_restart_exists"] is True
    assert out_polish["su2_status"] == SolverStatus.RESOLVED_PASS.value
    assert out_polish["phase_used"] == "phase1_plus_phase2_mg0"
    assert out_polish["credibility_card"]["placard_level"] == "GREEN"
    assert out_polish["credibility_card"]["coverage_ledger"]["verified_tiers_executed"] == ["L", "H1", "H2"]
    assert out_polish["xfoil_crosscheck"]["cd_blended_80_20"] == pytest.approx(0.8 * 0.0095 + 0.2 * 0.0140)
