"""Comprehensive tests for Step 1 fixes, Stage B optimizer, Falsifier, and Baselines."""

from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from veriaero.baselines import (
    DEFAULT_PRC_ANCHOR_SKUS,
    resolve_arm1_locked_skus,
    retrieve_train_corpus_seeds,
    run_arm1_fixed_bom,
    run_arm2_stage_c_only,
    run_arm3a_cold_turbo,
)
from veriaero.contracts.schema import (
    CompatibilityGraph,
    ConstraintSpec,
    DesignIR,
    ObjectiveSpec,
    ProblemSchema,
    SKUItem,
    SubsystemCatalog,
    VariableKind,
    VariableSpec,
)
from veriaero.contracts.types import BudgetLedger, EvalResult, OracleTier, SolverStatus
from veriaero.physics.tier_h1_uav import TierH1UAVOracle
from veriaero.solvers.xfoil_runner import XFoilPolarPoint, XFoilRunResult, XFoilRunner
from veriaero.stage_b import (
    AdversarialCornerFalsifier,
    CornerSpec,
    ResidualGPEnsemble,
    StageBConfig,
    StageBOptimizer,
)
from veriaero.stage_c.catalog_encoder import CatalogFeatureTable
from veriaero.stage_c.dataset import Stage0FlowDataset
from veriaero.stage_c.model import StageCCFMModel, StageCModelConfig
from veriaero.stage_c.sampler import StageCSampler

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = REPO_ROOT / "configs" / "uav25kg_schema.json"


def _build_synthetic_6d_schema() -> ProblemSchema:
    """Create a 6-D non-UAV synthetic ProblemSchema with integer + 2 catalog categories."""
    skus = {
        "ACT_A": SKUItem(
            sku_id="ACT_A",
            category="actuator",
            display_name="Actuator Alpha",
            manufacturer="AlliedWorks",
            origin_country="US",
            origin_tier="ALLIED",
            unit_cost_usd=120.0,
            specs={"force_kn": 4.0, "mass_kg": 1.2},
        ),
        "ACT_B": SKUItem(
            sku_id="ACT_B",
            category="actuator",
            display_name="Actuator Beta",
            manufacturer="PacificCo",
            origin_country="CN",
            origin_tier="PRC",
            unit_cost_usd=70.0,
            specs={"force_kn": 5.2, "mass_kg": 1.5},
        ),
        "PACK_1": SKUItem(
            sku_id="PACK_1",
            category="pack",
            display_name="Pack Light",
            manufacturer="AlliedCells",
            origin_country="US",
            origin_tier="ALLIED",
            unit_cost_usd=200.0,
            specs={"energy_kwh": 2.0, "mass_kg": 2.0},
        ),
        "PACK_2": SKUItem(
            sku_id="PACK_2",
            category="pack",
            display_name="Pack Heavy",
            manufacturer="AlliedCells",
            origin_country="US",
            origin_tier="ALLIED",
            unit_cost_usd=360.0,
            specs={"energy_kwh": 3.5, "mass_kg": 3.4},
        ),
    }
    variables = [
        VariableSpec(
            name="stroke_m",
            index=0,
            kind=VariableKind.CONTINUOUS,
            lower=0.2,
            upper=1.0,
            baseline=0.5,
            group="mech",
        ),
        VariableSpec(
            name="arm_ratio",
            index=1,
            kind=VariableKind.CONTINUOUS,
            lower=1.0,
            upper=3.0,
            baseline=1.8,
            group="mech",
        ),
        VariableSpec(
            name="stage_count",
            index=2,
            kind=VariableKind.INTEGER,
            lower=1.0,
            upper=4.0,
            baseline=2.0,
            group="topology",
        ),
        VariableSpec(
            name="act_force_kn",
            index=3,
            kind=VariableKind.CATALOG_FEATURE,
            lower=3.5,
            upper=6.0,
            baseline=4.0,
            group="hardware",
            catalog_category="actuator",
            catalog_field="force_kn",
        ),
        VariableSpec(
            name="pack_energy_kwh",
            index=4,
            kind=VariableKind.CATALOG_FEATURE,
            lower=1.5,
            upper=4.0,
            baseline=2.0,
            group="hardware",
            catalog_category="pack",
            catalog_field="energy_kwh",
        ),
        VariableSpec(
            name="unit_budget_index",
            index=5,
            kind=VariableKind.CONTINUOUS,
            lower=0.0,
            upper=1.0,
            baseline=0.35,
            group="finance",
            is_derived=False,
        ),
    ]
    return ProblemSchema(
        schema_id="synthetic_6d_robot_v1",
        version="1.0",
        domain="synthetic_robot_arm",
        catalog_categories_order=["actuator", "pack"],
        variables=variables,
        objectives=[
            ObjectiveSpec(
                name="throughput_score",
                sense="maximize",
                hv_ref_point=1.0,
            ),
            ObjectiveSpec(
                name="system_mass_kg",
                sense="minimize",
                hv_ref_point=20.0,
            ),
        ],
        constraints=[
            ConstraintSpec(name="thermal_margin_g", tolerance=0.0, m_safe_scale=1.0),
            ConstraintSpec(name="fixed_bom_gap_g", tolerance=0.0, m_safe_scale=1.0),
        ],
        catalog=SubsystemCatalog(items=skus),
        compatibility=CompatibilityGraph(),
        scenario_defaults={"ambient_load": 1.0, "duty_cycle": 0.5},
    )


class _MockSyntheticOracle:
    """Domain-agnostic synthetic oracle supporting Tier L and nonlinear Tier H1."""

    def __init__(
        self,
        schema: ProblemSchema,
        tier: OracleTier,
        crash_every_n: int = 0,
    ) -> None:
        self._schema = schema
        self._tier = tier
        self._crash_every_n = crash_every_n
        self._calls = 0

    @property
    def name(self) -> str:
        return f"mock_synth_{self._tier.value}"

    @property
    def tier(self) -> OracleTier:
        return self._tier

    @property
    def schema_id(self) -> str:
        return self._schema.schema_id

    @property
    def approx_cost_s(self) -> float:
        return 0.01

    @property
    def provides_outputs(self) -> tuple[str, ...]:
        return ("throughput_score", "system_mass_kg")

    @property
    def sub_oracles(self) -> tuple[Any, ...]:
        return ()

    def evaluate(
        self,
        design: DesignIR,
        scenario: dict[str, float] | None = None,
        ledger: BudgetLedger | None = None,
    ) -> EvalResult:
        self._calls += 1
        scen = dict(self._schema.scenario_defaults)
        if scenario:
            scen.update(scenario)

        if self._tier == OracleTier.H1 and self._crash_every_n > 0 and (self._calls % self._crash_every_n == 0):
            res = EvalResult(
                design_id=design.design_id,
                oracle_name=self.name,
                tier=self._tier,
                status=SolverStatus.UNRESOLVED_NUMERICAL,
                failure_reason="Injected synthetic H1 numerical timeout",
            )
            if ledger is not None:
                ledger.debit(res)
            return res

        p = design.params
        load = float(scen.get("ambient_load", 1.0))
        duty = float(scen.get("duty_cycle", 0.5))
        stroke = float(p["stroke_m"])
        ratio = float(p["arm_ratio"])
        stages = float(p["stage_count"])
        force = float(p["act_force_kn"])
        energy = float(p["pack_energy_kwh"])
        act_sku = self._schema.catalog.get(design.selected_skus["actuator"])
        pack_sku = self._schema.catalog.get(design.selected_skus["pack"])

        # Base Tier-L model
        throughput_l = 1.5 * stroke * force + 0.6 * energy + 0.4 * stages - 0.15 * ratio
        mass_l = act_sku.specs["mass_kg"] + pack_sku.specs["mass_kg"] + 1.8 * ratio * stroke + 0.8 * stages
        thermal_l = (0.75 * duty + 0.35 * load + 0.15 * ratio) - (0.35 * energy + 0.25 * stroke)
        # Zero-residual constraint across tiers to test Dirac-0 gating
        fixed_gap = (0.5 - energy * 0.2) if False else (1.5 - force * 0.5)

        if self._tier == OracleTier.H1:
            # Smooth continuous residual on throughput, mass, and thermal_margin_g;
            # fixed_bom_gap_g intentionally has IDENTICAL value (0.0 residual).
            throughput = throughput_l + 0.35 * math.sin(2.5 * stroke) + 0.15 * (energy - 2.0)
            mass = mass_l + 0.4 * (ratio - 1.5) ** 2
            thermal = thermal_l + 0.22 * (duty * ratio - 0.8)
        else:
            throughput = throughput_l
            mass = mass_l
            thermal = thermal_l

        cons = {
            "thermal_margin_g": float(thermal),
            "fixed_bom_gap_g": float(fixed_gap),
        }
        m_safe = self._schema.compute_m_safe(cons)
        compat_ok = bool(design.metadata.get("compat_ok", True))
        passed = compat_ok and all(v <= 0.0 for v in cons.values())
        status = SolverStatus.RESOLVED_PASS if passed else SolverStatus.RESOLVED_VIOLATION
        res = EvalResult(
            design_id=design.design_id,
            oracle_name=self.name,
            tier=self._tier,
            status=status,
            objectives={
                "throughput_score": float(throughput),
                "system_mass_kg": float(mass),
            },
            constraints=cons,
            m_safe=float(m_safe),
        )
        if ledger is not None:
            ledger.debit(res)
        return res


def test_stage_b_and_baselines_domain_agnostic_ast_firewall() -> None:
    """Verify stage_b and baselines never import domain physics/solvers or quarantine."""
    forbidden = ("veriaero.physics", "veriaero.solvers", "eval_quarantine")
    uav_literals = ("wing_span_m", "cold_soak_takeoff", "CELL_PRC", "TMOTOR", "HOBBYWING")
    for folder in (REPO_ROOT / "src" / "veriaero" / "stage_b", REPO_ROOT / "src" / "veriaero" / "baselines"):
        for py_path in sorted(folder.glob("*.py")):
            src = py_path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not any(alias.name.startswith(f) for f in forbidden), (
                            f"{py_path.name} imports forbidden module {alias.name}"
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert not any(node.module.startswith(f) for f in forbidden), (
                        f"{py_path.name} imports from forbidden module {node.module}"
                    )
            if folder.name == "stage_b":
                for lit in uav_literals:
                    assert lit not in src, f"stage_b/{py_path.name} contains UAV literal {lit!r}"


def test_xfoil_gl_high_alpha_and_cl_target_guards() -> None:
    """Confirm Direction 1 (aseq alpha >= 5.5) and Direction 2 (|cl - cl_i| <= 0.05) catch silent XFoil bugs."""
    schema = ProblemSchema.from_json_file(SCHEMA_PATH)
    base_ir = schema.snap_design(schema.baseline_vector(), design_id="xfoil_guard_test")

    class MissingHighAlphaXFoil(XFoilRunner):
        def is_available(self) -> bool:
            return True

        def run_polar(self, airfoil_coords, reynolds, mach, alphas_deg=None, x_tr_trip=None, cl_targets=None, aseq=None) -> XFoilRunResult:
            cl_v = cl_targets[0] if cl_targets else 0.64
            # Always stops at alpha=2.5 (never reaches alpha >= 5.5 from aseq!)
            return XFoilRunResult(
                status=SolverStatus.RESOLVED_PASS,
                points=(XFoilPolarPoint(2.5, cl_v, 0.0074, 0.0020, -0.08, 0.45, 0.98),),
            )

    ledger1 = BudgetLedger()
    oracle1 = TierH1UAVOracle(schema=schema, xfoil_runner=MissingHighAlphaXFoil())
    res1 = oracle1.evaluate(base_ir, ledger=ledger1)
    assert res1.status == SolverStatus.UNRESOLVED_NUMERICAL
    assert "alpha >= 5.5" in (res1.failure_reason or "")
    assert ledger1.total_calls() == 1 and ledger1.unresolved_count() == 1

    class WrongClXFoil(XFoilRunner):
        def is_available(self) -> bool:
            return True

        def run_polar(self, airfoil_coords, reynolds, mach, alphas_deg=None, x_tr_trip=None, cl_targets=None, aseq=None) -> XFoilRunResult:
            # Returns far off-target CL (= 1.15 vs target ~0.64)
            return XFoilRunResult(
                status=SolverStatus.RESOLVED_PASS,
                points=(
                    XFoilPolarPoint(2.5, 1.15, 0.0090, 0.0020, -0.08, 0.45, 0.98),
                    XFoilPolarPoint(10.0, 1.45, 0.0250, 0.0180, -0.06, 0.05, 1.00),
                ),
            )

    ledger2 = BudgetLedger()
    oracle2 = TierH1UAVOracle(schema=schema, xfoil_runner=WrongClXFoil())
    res2 = oracle2.evaluate(base_ir, ledger=ledger2)
    assert res2.status == SolverStatus.UNRESOLVED_NUMERICAL
    assert "missed target cl" in (res2.failure_reason or "")
    assert ledger2.total_calls() == 1 and ledger2.unresolved_count() == 1


def test_stage_c_sampler_eol_cache_invalidates_on_sku_spec_mutation() -> None:
    """Mutating DCIR / cell_mass_kg with identical SKU IDs must invalidate StageCSampler._table_cache."""
    schema = ProblemSchema.from_json_file(SCHEMA_PATH)
    feat_dim = CatalogFeatureTable.from_schema(schema).feature_dim
    cfg = StageCModelConfig(
        state_dim=schema.dim,
        mission_dim=len(schema.scenario_defaults),
        sku_feat_dim=feat_dim,
        n_categories=len(schema.catalog_categories()),
        hidden_dim=32,
        num_blocks=1,
    )
    model = StageCCFMModel(cfg)
    mission_bounds = {k: (float(v) * 0.8 - 1.0, float(v) * 1.2 + 1.0) for k, v in schema.scenario_defaults.items()}
    sampler = StageCSampler(model=model, mission_bounds=mission_bounds, device="cpu", steps=2)

    table_before, feats_before = sampler._get_catalog_table(schema)
    assert len(sampler._table_cache) == 1

    # Deep copy and mutate cell dcir_mohm & unit_cost_usd keeping IDENTICAL SKU IDs
    mutated = ProblemSchema.model_validate(schema.model_dump())
    first_cell_id = sorted(mutated.catalog.by_category("cell"), key=lambda s: s.sku_id)[0].sku_id
    mutated.catalog.items[first_cell_id].specs["cell_dcir_25c_mohm"] *= 1.5
    mutated.catalog.items[first_cell_id].unit_cost_usd += 1.25

    table_after, feats_after = sampler._get_catalog_table(mutated)
    assert len(sampler._table_cache) == 2
    assert not torch.allclose(feats_before, feats_after)
    assert table_before.sku_ids == table_after.sku_ids


def test_residual_gp_dirac_zero_gating_and_warmstart() -> None:
    """Zero-variance channel stays Dirac-0; smooth channel fits and warm-starts."""
    rng = np.random.default_rng(7)
    x = rng.uniform(0.0, 1.0, size=(12, 4))
    r_smooth = np.sin(3.0 * x[:, 0]) + 0.4 * x[:, 1] ** 2
    r_zero = np.zeros(12, dtype=np.float64)

    gp = ResidualGPEnsemble(dim=4, warmstart_maxiter=20)
    diag1 = gp.fit(x, {"smooth": r_smooth, "zero_ch": r_zero})
    assert "zero_ch" in diag1["dirac_zero_channels"]
    assert "smooth" in diag1["fitted_gp_channels"]

    means, stds = gp.predict(x[:5])
    assert np.allclose(means["zero_ch"], 0.0)
    assert np.allclose(stds["zero_ch"], 0.0)
    assert np.max(np.abs(means["smooth"] - r_smooth[:5])) < 0.25

    # Warm-start fit with 4 additional points
    x2 = rng.uniform(0.0, 1.0, size=(16, 4))
    r2 = np.sin(3.0 * x2[:, 0]) + 0.4 * x2[:, 1] ** 2
    diag2 = gp.fit(x2, {"smooth": r2, "zero_ch": np.zeros(16)})
    assert "smooth" in diag2["fitted_gp_channels"]
    assert gp.channels["smooth"].fit_status == "warm_start"


def test_stage_b_6d_synthetic_domain_cts_and_qlogei_plus_crash_debit() -> None:
    """Verify StageBOptimizer on a non-UAV 6-D schema under CTS & qLogEI with crash debits."""
    schema = _build_synthetic_6d_schema()
    tier_l = _MockSyntheticOracle(schema, OracleTier.L)

    for acqf in ("cts", "qlogei"):
        tier_h1 = _MockSyntheticOracle(schema, OracleTier.H1, crash_every_n=5)
        cfg = StageBConfig(
            total_h1_budget=20,
            n_init_h1=8,
            batch_size=4,
            n_trust_regions=4,
            acqf=acqf,
            n_stage_c_seeds=0,
            n_cand_per_tr=24,
            seed=123,
            workers=1,
            anchor_h1_x_norm=np.array([schema.normalize(schema.baseline_vector())]),
        )
        opt = StageBOptimizer(
            schema=schema,
            tier_l_oracle=tier_l,
            tier_h1_oracle=tier_h1,
            config=cfg,
        )
        res = opt.optimize()
        assert res.ledger_h1.total_calls() == 20
        # Crash injected every 5th H1 call -> 4 unresolved debited and excluded from GP
        assert res.unresolved_count == 4
        assert res.resolved_count == 16
        assert res.gp_diagnostics["n_samples"] == 16
        assert "con::fixed_bom_gap_g" in res.gp_diagnostics["dirac_zero_channels"]
        assert "obj::throughput_score" in res.gp_diagnostics["fitted_gp_channels"]
        assert res.feasible_count >= 1
        assert res.hypervolume > 0.0
        assert len(res.credibility_cards) == len(res.pareto_designs) >= 1
        assert len(res.gp_diagnostics["prior_proximity_scores"]) == len(res.pareto_designs)


def test_adversarial_corner_falsifier_conservative_dominance_and_cegis_df() -> None:
    """Check FALSIFIED_L, SURVIVED, UNRESOLVED handling and Stage0FlowDataset compatibility."""
    schema = _build_synthetic_6d_schema()
    tier_l = _MockSyntheticOracle(schema, OracleTier.L)
    tier_h1 = _MockSyntheticOracle(schema, OracleTier.H1)
    mission_bounds = {"ambient_load": (0.5, 1.5), "duty_cycle": (0.2, 0.95)}

    ir_strong = schema.snap_design(np.array([0.95, 1.05, 2.0, 5.2, 3.5, 0.5]), design_id="strong")
    ir_h1_victim = schema.snap_design(np.array([0.85, 1.15, 2.0, 5.2, 3.5, 0.5]), design_id="h1_victim")
    ir_fragile = schema.snap_design(np.array([0.25, 2.8, 1.0, 4.0, 2.0, 0.5]), design_id="fragile")

    corners = [
        CornerSpec(corner_id="nominal"),
        CornerSpec(corner_id="heavy_duty", overrides={"duty_cycle": 0.95, "ambient_load": 1.5}),
    ]
    falsifier = AdversarialCornerFalsifier(
        schema=schema,
        tier_l_oracle=tier_l,
        tier_h1_oracle=tier_h1,
        mission_bounds=mission_bounds,
    )
    report = falsifier.falsify([ir_strong, ir_h1_victim, ir_fragile], corners=corners)
    assert report.survived_count == 1
    assert report.falsified_count == 2
    assert {r.status for r in report.records} == {"SURVIVED", "FALSIFIED_H1", "FALSIFIED_L"}

    df = report.to_cegis_dataframe(schema, mission_bounds)
    assert len(df) == 3
    assert set(df["y_feasible"].tolist()) == {0, 1}
    # Confirm Stage0FlowDataset ingests exported CEGIS rows cleanly
    ds = Stage0FlowDataset(df=df, schema=schema, mission_bounds=mission_bounds)
    assert len(ds) == 3

    # Unresolved H1 crash must NOT emit fake y=0/y=1 label
    tier_h1_crash = _MockSyntheticOracle(schema, OracleTier.H1, crash_every_n=1)
    report_crash = AdversarialCornerFalsifier(
        schema=schema,
        tier_l_oracle=tier_l,
        tier_h1_oracle=tier_h1_crash,
        mission_bounds=mission_bounds,
    ).falsify([ir_strong], corners=[CornerSpec(corner_id="nominal")])
    assert report_crash.unresolved_count == 1
    assert report_crash.ledger_h1.unresolved_count() == 1
    assert len(report_crash.to_cegis_dataframe(schema, mission_bounds)) == 0


def test_baselines_arm1_arm2_arm3a_arm3b_smoke() -> None:
    """Verify Arm 1 PRC anchor logic, Arm 2, Arm 3a, and Arm 3b train+integrated-ESC filter."""
    uav_schema = ProblemSchema.from_json_file(SCHEMA_PATH)

    # Arm 1 PRC-to-NDAA anchor should attempt PRC SKUs and one-time snap to ALLIED
    locked_prc, _ = resolve_arm1_locked_skus(
        uav_schema, allowed_origins={"ALLIED"}, allow_one_time_resnap=True
    )
    assert all(uav_schema.catalog.get(sid).origin_tier == "ALLIED" for sid in locked_prc.values())
    # If resnap disabled with PRC banned, should retain PRC SKUs verbatim for failure auditing
    locked_raw, _ = resolve_arm1_locked_skus(
        uav_schema, allowed_origins={"ALLIED"}, allow_one_time_resnap=False
    )
    assert locked_raw["cell"] == DEFAULT_PRC_ANCHOR_SKUS["cell"]

    # Without origin ban, should lock baseline_vector() SKUs cleanly
    locked_base, _ = resolve_arm1_locked_skus(uav_schema, allowed_origins=None)
    assert locked_base == uav_schema.snap_design(uav_schema.baseline_vector()).selected_skus

    # Arm 1 & Arm 3a full smoke on 6-D synthetic schema
    s6 = _build_synthetic_6d_schema()
    tl = _MockSyntheticOracle(s6, OracleTier.L)
    th1 = _MockSyntheticOracle(s6, OracleTier.H1)
    r1 = run_arm1_fixed_bom(s6, tl, th1, total_h1_budget=12, n_tier_l_trials=60, seed=5)
    assert r1.ledger_h1.total_calls() <= 12
    r3a = run_arm3a_cold_turbo(
        s6,
        tl,
        th1,
        config=StageBConfig(total_h1_budget=12, n_init_h1=4, batch_size=4, n_cand_per_tr=16, seed=6),
    )
    assert r3a.ledger_h1.total_calls() == 12 and r3a.feasible_count >= 1

    # Arm 2 smoke on synthetic 6-D schema using a tiny mock sampler
    class _MiniSampler:
        def sample_designs(self, schema, scenario=None, n_samples=16, **kwargs):
            rng = np.random.default_rng(1)
            out = []
            for idx in range(n_samples):
                u = rng.uniform(0.0, 1.0, size=schema.dim)
                out.append(schema.snap_design(schema.denormalize(u), design_id=f"mini_{idx}"))
            return out, {"n": len(out)}

    r2 = run_arm2_stage_c_only(s6, _MiniSampler(), tl, th1, total_h1_budget=10, n_stage_c_samples=20)
    assert r2.ledger_h1.total_calls() <= 10 and r2.feasible_count >= 1

    # Arm 3b retrieval test: must keep train only and allow Vertiq + PRC placeholder ESC exemption
    base_ir = uav_schema.snap_design(uav_schema.baseline_vector())
    var_cols = {f"x_norm_{v.name}": float(base_ir.x_norm[v.index]) for v in uav_schema.variables}
    vertiq_row = {
        **var_cols,
        "c_mission_payload_mass_kg": 1.0,
        "c_mission_wind_head_mps": 8.0,
        "sku_cell": "CELL_ALLIED_MOLICEL_P45B",
        "sku_lift_motor": "MOTOR_LIFT_ALLIED_VERTIQ_8108_G2",
        "sku_esc": "ESC_PRC_HOBBYWING_XROTOR_80HV",
        "sku_cruise_motor": "MOTOR_CRUISE_ALLIED_SCORPION_SII_4020",
        "y_feasible": 1,
        "split": "train",
    }
    test_row = {**vertiq_row, "sku_lift_motor": "MOTOR_LIFT_ALLIED_TMOTOR_P60_KV170", "split": "test"}
    df_corp = pd.DataFrame([vertiq_row, test_row])
    seeds = retrieve_train_corpus_seeds(
        schema=uav_schema,
        corpus_df=df_corp,
        scenario=uav_schema.scenario_defaults,
        mission_bounds={"payload_mass_kg": (0.0, 3.0), "wind_head_mps": (0.0, 15.0)},
        top_k=5,
        allowed_origins={"ALLIED"},
    )
    assert len(seeds) == 1
    assert seeds[0].selected_skus["lift_motor"] == "MOTOR_LIFT_ALLIED_VERTIQ_8108_G2"
