"""Unit & integration tests for domain-agnostic Stage C DeepSets CFM + CFG."""

from __future__ import annotations

import ast
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from veriaero.contracts.schema import (
    CompatibilityGraph,
    ConstraintSpec,
    ObjectiveSpec,
    ProblemSchema,
    SKUItem,
    SubsystemCatalog,
    VariableKind,
    VariableSpec,
)
from veriaero.stage_c import (
    CatalogFeatureTable,
    CatalogHoleDropout,
    CategoryDeepSetsEncoder,
    Stage0FlowDataset,
    StageCCFMModel,
    StageCModelConfig,
    StageCSampler,
    StageCTrainConfig,
    StageCTrainer,
    compute_balanced_sample_weights,
    normalize_mission_vector,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = REPO_ROOT / "configs" / "uav25kg_schema.json"


@pytest.fixture(scope="module")
def schema() -> ProblemSchema:
    return ProblemSchema.from_json_file(SCHEMA_PATH)


def test_stage_c_domain_agnostic_ast_and_no_uav_hardcoding() -> None:
    """Nothing in stage_c/ may import physics/solvers/quarantine or hardcode UAV symbols."""
    stage_c_dir = REPO_ROOT / "src" / "veriaero" / "stage_c"
    forbidden_imports = ("veriaero.physics", "veriaero.solvers", "eval_quarantine")
    forbidden_literals = (
        "batt_n_series",
        "batt_n_parallel",
        "wing_area_m2",
        "vertiq",
        "molicel",
        "epropelled",
        "lift_motor",
        "cruise_motor",
    )

    violations: list[str] = []
    for py_file in sorted(stage_c_dir.rglob("*.py")):
        src_text = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src_text, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if any(
                        alias.name == p or alias.name.startswith(p + ".")
                        for p in forbidden_imports
                    ):
                        violations.append(f"{py_file.name}:{node.lineno} imports {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if any(mod == p or mod.startswith(p + ".") for p in forbidden_imports):
                    violations.append(f"{py_file.name}:{node.lineno} imports from {mod}")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                low = node.value.lower()
                for tok in forbidden_literals:
                    if tok in low:
                        violations.append(f"{py_file.name}:{node.lineno} hardcoded {tok!r}")
            elif isinstance(node, ast.Constant) and isinstance(node.value, int) and node.value == 26:
                violations.append(f"{py_file.name}:{node.lineno} hardcoded dim 26")

    assert not violations, "Stage C domain-agnostic boundary violated:\n" + "\n".join(violations)


def test_deepsets_permutation_invariance_empty_cat_and_zero_shot_extension(
    schema: ProblemSchema,
) -> None:
    """DeepSets is permutation-invariant (< 1e-5), safe at count==0, and extends N -> N+2."""
    torch.manual_seed(7)
    table = CatalogFeatureTable.from_schema(schema)
    assert table.num_skus == 44
    assert table.num_categories == 4

    encoder = CategoryDeepSetsEncoder(
        sku_feat_dim=table.feature_dim,
        n_categories=table.num_categories,
        cat_embed_dim=64,
    )
    encoder.eval()

    sku_feats = table.to_tensor()
    bsz = 6
    rng = np.random.default_rng(42)
    mask_np = (rng.random((bsz, table.num_skus)) > 0.35).astype(np.float32)
    # Row 0 has an entire category masked out (count == 0) to verify zero-NaN safety
    mask_np[0, table.by_category[table.categories[0]]] = 0.0
    sku_mask = torch.from_numpy(mask_np)

    with torch.no_grad():
        out_orig = encoder(sku_feats, sku_mask)
        assert torch.all(torch.isfinite(out_orig))
        assert out_orig.shape == (bsz, 64)

        # Random permutation of all SKUs (both [N, D] and batched [B, N, D])
        perm = torch.randperm(table.num_skus)
        out_perm = encoder(sku_feats[perm], sku_mask[:, perm])
        max_diff = float(torch.max(torch.abs(out_orig - out_perm)).item())
        assert max_diff < 1e-5, f"DeepSets permutation error {max_diff:.2e} >= 1e-5"

        batched_feats = sku_feats.unsqueeze(0).expand(bsz, -1, -1)
        out_batched = encoder(batched_feats, sku_mask)
        assert float(torch.max(torch.abs(out_orig - out_batched)).item()) < 1e-5

    # Backward gradient safety when an entire category has count == 0
    encoder.train()
    grad_mask = sku_mask.clone()
    out_grad = encoder(sku_feats, grad_mask)
    out_grad.sum().backward()
    for p in encoder.parameters():
        assert p.grad is not None and torch.all(torch.isfinite(p.grad))
    encoder.eval()

    # Zero-shot new-SKU extension (N -> N+2) using frozen normalization stats
    extended_schema = copy.deepcopy(schema)
    new_cell = SKUItem(
        sku_id="CELL_ALLIED_FUTURE_SI_999",
        category="cell",
        display_name="Future Silicon Cell",
        manufacturer="FutureCell Co",
        origin_country="USA",
        origin_tier="ALLIED",
        unit_cost_usd=14.0,
        price_source="parametric_estimate",
        specs={
            "cell_specific_energy_wh_kg": 410.0,
            "cell_dcir_25c_mohm": 12.0,
            "cell_max_c_rate": 6.0,
            "cell_capacity_ah": 7.0,
            "cell_mass_kg": 0.061,
            "cell_v_nom": 3.6,
            "cell_v_min": 2.5,
            "cell_v_max_charge": 4.2,
            "max_temp_c": 60.0,
        },
        provenance_note="Synthetic future cell for zero-shot extension test",
    )
    new_esc = SKUItem(
        sku_id="ESC_ALLIED_FUTURE_200HV",
        category="esc",
        display_name="Future 200A HV ESC",
        manufacturer="FutureESC Co",
        origin_country="USA",
        origin_tier="ALLIED",
        unit_cost_usd=240.0,
        price_source="parametric_estimate",
        specs={
            "drive_elec_eff": 0.98,
            "esc_thermal_t_max_c": 115.0,
            "esc_mass_kg": 0.075,
            "v_min_v": 20.0,
            "v_max_v": 67.2,
            "i_max_a": 200.0,
        },
        provenance_note="Synthetic future ESC for zero-shot extension test",
    )
    extended_schema.catalog.items[new_cell.sku_id] = new_cell
    extended_schema.catalog.items[new_esc.sku_id] = new_esc

    ext_table = CatalogFeatureTable.from_schema(extended_schema, stats=table.export_stats())
    assert ext_table.num_skus == table.num_skus + 2
    assert ext_table.feature_dim == table.feature_dim

    ext_feats = ext_table.to_tensor()
    # Mask out the 2 new SKUs -> output must match original table exactly (< 1e-5)
    ext_mask = torch.zeros((bsz, ext_table.num_skus), dtype=torch.float32)
    for orig_idx, sid in enumerate(table.sku_ids):
        ext_mask[:, ext_table.sku_to_idx[sid]] = sku_mask[:, orig_idx]

    with torch.no_grad():
        out_ext_masked = encoder(ext_feats, ext_mask)
        diff_masked = float(torch.max(torch.abs(out_orig - out_ext_masked)).item())
        assert diff_masked < 1e-5

        # Unmask the 2 new SKUs -> encoder processes N+2 SKUs smoothly without weight change
        ext_mask[:, ext_table.sku_to_idx[new_cell.sku_id]] = 1.0
        ext_mask[:, ext_table.sku_to_idx[new_esc.sku_id]] = 1.0
        out_ext_active = encoder(ext_feats, ext_mask)
        assert torch.all(torch.isfinite(out_ext_active))
        assert float(torch.max(torch.abs(out_orig - out_ext_active)).item()) > 1e-5


def test_catalog_hole_dropout_4_modes_active_preservation_and_bounds(
    schema: ProblemSchema,
) -> None:
    """4-mode CatalogHoleDropout keeps active SKUs=1.0, drops 20-60%, and handles exemptions."""
    table = CatalogFeatureTable.from_schema(schema)
    dropout = CatalogHoleDropout(table, min_drop_frac=0.20, max_drop_frac=0.60)

    # Build a mix of: (a) strictly ALLIED rows, (b) Vertiq integrated-ESC + PRC ESC rows, (c) PRC rows
    allied_row = {
        "cell": "CELL_ALLIED_MOLICEL_P45B",
        "lift_motor": "MOTOR_LIFT_ALLIED_EPROPELLED_EM5215",
        "esc": "ESC_ALLIED_APD_80F3X",
        "cruise_motor": "MOTOR_CRUISE_ALLIED_EPROPELLED_EM3520",
    }
    vertiq_prc_esc_row = {
        "cell": "CELL_ALLIED_MOLICEL_P45B",
        "lift_motor": "MOTOR_LIFT_ALLIED_VERTIQ_8108_G2",
        "esc": "ESC_PRC_HOBBYWING_XROTOR_80HV",
        "cruise_motor": "MOTOR_CRUISE_ALLIED_EPROPELLED_EM3520",
    }
    prc_row = {
        "cell": "CELL_PRC_EVE_40PL",
        "lift_motor": "MOTOR_LIFT_PRC_TMOTOR_P60_170KV",
        "esc": "ESC_PRC_HOBBYWING_XROTOR_80HV",
        "cruise_motor": "MOTOR_CRUISE_PRC_TMOTOR_MN5008",
    }
    rows = [allied_row] * 80 + [vertiq_prc_esc_row] * 40 + [prc_row] * 80
    active_idx = torch.from_numpy(table.encode_selected_skus(rows))

    gen = torch.Generator().manual_seed(123)
    masks = dropout.sample(active_idx, generator=gen)
    assert masks.shape == (len(rows), table.num_skus)

    # 1. Every sample's own active SKUs MUST stay unmasked (1.0)
    gathered_active = torch.gather(masks, 1, active_idx)
    assert torch.all(gathered_active == 1.0)

    # 2. Drop fraction per row MUST lie strictly in [0.20, 0.60] (allowing integer rounding of 1/N)
    drop_fracs = 1.0 - masks.mean(dim=1)
    tol = 1.0 / table.num_skus
    assert float(drop_fracs.min().item()) >= 0.20 - tol
    assert float(drop_fracs.max().item()) <= 0.60 + tol

    # 3. Verify Mode 3 (NDAA ALLIED-only) triggers cleanly on ALLIED + Vertiq-exempt rows
    #    while keeping non-ALLIED active rows cleanly valid
    masks_mode3_check = dropout.sample(active_idx[:120], generator=torch.Generator().manual_seed(999))
    assert torch.all(torch.gather(masks_mode3_check, 1, active_idx[:120]) == 1.0)
    non_allied_idx = [
        i for i, orig in enumerate(table.sku_origin_tiers) if orig != "ALLIED"
    ]
    # Across 120 ALLIED/Vertiq-exempt samples, Mode 3 (~20%) should appear multiple times
    # where every non-active non-ALLIED SKU is masked to 0.0
    strict_allied_masks = masks_mode3_check[:80]
    n_pure_ndaa = int((strict_allied_masks[:, non_allied_idx].sum(dim=1) == 0).sum().item())
    assert n_pure_ndaa >= 5, f"Expected Mode 3 NDAA masks on ALLIED rows, got {n_pure_ndaa}/80"

    # 4. Mode 1 must sample BOTH 1-category AND 2-category contiguous spec bands cleanly
    m1_only_dropout = CatalogHoleDropout(table, min_drop_frac=0.20, max_drop_frac=0.60)
    m1_cat_hits = []
    # Check _single_band_masks & _cat_band_counts are populated and balanced
    assert m1_only_dropout._single_band_masks.shape[0] > 0
    assert int((m1_only_dropout._cat_band_counts > 0).sum()) == table.num_categories
    assert m1_only_dropout.sample(active_idx[:0]).shape == (0, table.num_skus)
    # Verify non-empty Mode 1 masks hit both 1-cat and 2-cat patterns
    cat_slices = [table.by_category[c] for c in table.categories]
    # Simulate pure Mode 1 via monkeypatched MODE_PROBS on a fresh instance
    m1_probe = CatalogHoleDropout(table, min_drop_frac=0.20, max_drop_frac=0.60)
    m1_probe.MODE_PROBS = (0.0, 1.0, 0.0, 0.0)
    m1_masks = m1_probe.sample(active_idx[:120], generator=torch.Generator().manual_seed(321))
    # Active rows touch all 4 categories; dropped SKUs should cover 1-cat and 2-cat bands
    for row_m in m1_masks:
        dropped = row_m < 0.5
        n_cats_touched = sum(1 for cs in cat_slices if bool(torch.any(dropped[cs]).item()))
        m1_cat_hits.append(n_cats_touched)
    assert any(c == 1 for c in m1_cat_hits) and any(c >= 2 for c in m1_cat_hits)


def test_limited_interval_cfg_nfe_determinism_bounds_and_checkpoint_roundtrip(
    schema: ProblemSchema, tmp_path: Path
) -> None:
    """Limited-interval CFG cuts NFE by exact 20%, stays deterministic, bounds [0,1]^d, roundtrips."""
    table = CatalogFeatureTable.from_schema(schema)
    mission_bounds = {
        "cruise_speed_mps": [21.0, 27.0],
        "gust_u_de_mps": [6.0, 14.0],
        "headwind_mps": [0.0, 8.0],
        "mtow_limit_kg": [23.0, 27.0],
        "payload_kg": [2.0, 4.5],
        "rho_air": [0.95, 1.32],
        "t_amb_c": [-15.0, 40.0],
    }
    cfg = StageCModelConfig(
        state_dim=schema.dim,
        mission_dim=len(mission_bounds),
        sku_feat_dim=table.feature_dim,
        n_categories=table.num_categories,
    )
    torch.manual_seed(11)
    model = StageCCFMModel(cfg)
    assert 588_000 <= model.num_parameters() <= 1_500_000

    # Spy on model.forward call count directly
    call_counter = {"count": 0}
    orig_forward = model.forward

    def counted_forward(*args, **kwargs):  # type: ignore[no-untyped-def]
        call_counter["count"] += 1
        return orig_forward(*args, **kwargs)

    model.forward = counted_forward  # type: ignore[method-assign]

    sampler = StageCSampler(
        model=model,
        mission_bounds=mission_bounds,
        catalog_stats=table.export_stats(),
        device="cpu",
        steps=25,
        w=2.0,
        alpha=0.6,
        m_target=0.30,
        cfg_t_min=0.2,
        cfg_t_max=0.8,
    )

    x_lim, tel_lim = sampler.sample_x_norm(
        schema=schema, scenario=schema.scenario_defaults, n_samples=12, seed=42
    )
    lim_calls = call_counter["count"]
    assert tel_lim["nfe_total"] == lim_calls == 80

    call_counter["count"] = 0
    x_full, tel_full = sampler.sample_x_norm(
        schema=schema,
        scenario=schema.scenario_defaults,
        n_samples=12,
        cfg_t_min=0.0,
        cfg_t_max=1.01,
        seed=42,
    )
    full_calls = call_counter["count"]
    assert tel_full["nfe_total"] == full_calls == 100
    assert tel_lim["nfe_reduction_frac"] == pytest.approx(0.20, abs=1e-9)
    assert (full_calls - lim_calls) / full_calls == pytest.approx(0.20, abs=1e-9)

    # Determinism when seeded + distinct stochastic draws when seed=None + strict [0, 1]^d bounds
    x_lim2, _ = sampler.sample_x_norm(
        schema=schema, scenario=schema.scenario_defaults, n_samples=12, seed=42
    )
    assert torch.allclose(x_lim, x_lim2, atol=1e-6)
    assert float(x_lim.min().item()) >= 0.0
    assert float(x_lim.max().item()) <= 1.0
    assert torch.all(torch.isfinite(x_lim))

    x_unseed1, _ = sampler.sample_x_norm(
        schema=schema, scenario=schema.scenario_defaults, n_samples=6, seed=None
    )
    x_unseed2, _ = sampler.sample_x_norm(
        schema=schema, scenario=schema.scenario_defaults, n_samples=6, seed=None
    )
    assert float(torch.max(torch.abs(x_unseed1 - x_unseed2)).item()) > 1e-4

    with pytest.raises(ValueError):
        sampler.sample_x_norm(schema=schema, scenario=schema.scenario_defaults, steps=0)

    # Restore real forward before testing [B, 1] shape resilience & checkpoint save/load
    model.forward = orig_forward  # type: ignore[method-assign]
    with torch.no_grad():
        sf = table.to_tensor()
        sm = torch.ones((4, table.num_skus))
        z_t = torch.zeros((4, schema.dim))
        c_m = torch.zeros((4, len(mission_bounds)))
        v_1d = model(z_t, torch.full((4,), 0.5), c_m, sf, sm, torch.ones((4,)), torch.zeros((4,)), torch.zeros((4,), dtype=torch.bool))
        v_2d = model(z_t, torch.full((4, 1), 0.5), c_m, sf, sm, torch.ones((4, 1)), torch.zeros((4, 1)), torch.zeros((4, 1), dtype=torch.bool))
        assert v_1d.shape == v_2d.shape == (4, schema.dim)
        assert torch.allclose(v_1d, v_2d, atol=1e-6)
    ckpt_path = tmp_path / "stage_c_test.pt"
    model.save_checkpoint(
        ckpt_path,
        metadata={
            "schema_id": schema.schema_id,
            "catalog_stats": table.export_stats(),
            "mission_bounds": mission_bounds,
            "cfg_params": {
                "w": 2.0,
                "alpha": 0.6,
                "m_target": 0.30,
                "cfg_t_min": 0.2,
                "cfg_t_max": 0.8,
                "steps": 25,
            },
        },
    )
    loaded_sampler = StageCSampler.from_checkpoint(ckpt_path, device="cpu")
    assert loaded_sampler.model.metadata["schema_id"] == schema.schema_id
    assert "host_provenance" in loaded_sampler.model.metadata
    x_loaded, _ = loaded_sampler.sample_x_norm(
        schema=schema, scenario=schema.scenario_defaults, n_samples=12, seed=42
    )
    assert torch.allclose(x_lim, x_loaded, atol=1e-6)


def _build_synthetic_corpus_df(schema: ProblemSchema, n_rows: int = 96) -> tuple[pd.DataFrame, dict[str, list[float]]]:
    rng = np.random.default_rng(2026)
    mission_bounds = {
        "cruise_speed_mps": [21.0, 27.0],
        "gust_u_de_mps": [6.0, 14.0],
        "headwind_mps": [0.0, 8.0],
        "mtow_limit_kg": [23.0, 27.0],
        "payload_kg": [2.0, 4.5],
        "rho_air": [0.95, 1.32],
        "t_amb_c": [-15.0, 40.0],
    }
    cats = schema.catalog_categories()
    pools = {c: [it.sku_id for it in schema.catalog.by_category(c)] for c in cats}

    rows = []
    for i in range(n_rows):
        u = rng.random(schema.dim)
        x_raw = schema.denormalize(u, unbiased_ints=True)
        ir = schema.snap_design(x_raw, design_id=f"syn_{i:03d}")
        if i % 3 == 0:
            y_f, m_s = 1, float(rng.uniform(0.05, 0.8))
        elif i % 3 == 1:
            y_f, m_s = 0, float(rng.uniform(-0.85, -0.05))
        else:
            y_f, m_s = 0, float(rng.uniform(-3.5, -1.2))

        rec: dict[str, object] = {
            "design_id": ir.design_id,
            "split": "train" if i < 72 else "val",
            "tier_l_status": "RESOLVED_PASS" if y_f == 1 else "RESOLVED_VIOLATION",
            "y_feasible": y_f,
            "m_safe": m_s,
        }
        for v in schema.variables:
            rec[f"x_norm_{v.name}"] = float(ir.x_norm[v.index])
        for c in cats:
            rec[f"sku_{c}"] = ir.selected_skus[c]
        for mk, (lo, hi) in mission_bounds.items():
            rec[f"c_mission_{mk}"] = float(rng.uniform(lo, hi))
        rows.append(rec)
    return pd.DataFrame(rows), mission_bounds


def test_smoke_train_cegis_finetune_and_hole_mask_sampling(
    schema: ProblemSchema, tmp_path: Path
) -> None:
    """2-epoch smoke train + 2-step CEGIS finetune + ALLIED/hole sampling emit 0 banned SKUs."""
    df, mission_bounds = _build_synthetic_corpus_df(schema, n_rows=96)
    table = CatalogFeatureTable.from_schema(schema)

    train_ds = Stage0FlowDataset(df, schema=schema, mission_bounds=mission_bounds, catalog_table=table, split="train")
    val_ds = Stage0FlowDataset(df, schema=schema, mission_bounds=mission_bounds, catalog_table=table, split="val")

    stats = train_ds.stats_summary()
    assert stats["feasible_weight_mass"] == pytest.approx(0.5, abs=1e-6)
    assert stats["counterexample_weight_mass"] == pytest.approx(0.5, abs=1e-6)
    assert stats["near_vs_deep_weight_ratio"] == pytest.approx(2.0, abs=1e-6)

    mcfg = StageCModelConfig(
        state_dim=schema.dim,
        mission_dim=len(mission_bounds),
        sku_feat_dim=table.feature_dim,
        n_categories=table.num_categories,
    )
    model = StageCCFMModel(mcfg)
    tcfg = StageCTrainConfig(epochs=2, batch_size=24, seed=42)
    trainer = StageCTrainer(model=model, catalog_table=table, config=tcfg, device="cpu")

    ckpt_path = tmp_path / "smoke_stage_c.pt"
    hist = trainer.fit(train_ds, val_ds, checkpoint_path=ckpt_path)
    assert len(hist["train_loss"]) == 2
    assert len(hist["val_loss"]) == 2
    assert np.isfinite(hist["best_val_loss"])
    assert ckpt_path.is_file()

    # 2-step CEGIS counterexample replay fine-tune
    cegis_df = df[df["split"] == "train"].iloc[:16].copy()
    cegis_hist = trainer.finetune_cegis(
        new_data=cegis_df,
        replay_dataset=train_ds,
        epochs=2,
        lr=1e-4,
        batch_size=16,
        samples_per_epoch=32,
        val_dataset=val_ds,
        checkpoint_path=ckpt_path,
    )
    assert len(cegis_hist["train_loss"]) == 2
    assert np.isfinite(cegis_hist["best_val_loss"])

    # Sample under ALLIED + interior hole exclusions: ZERO banned/non-Allied SKUs allowed
    excluded = {
        "CELL_ALLIED_MOLICEL_P45B",
        "CELL_ALLIED_MOLICEL_P42A",
        "MOTOR_LIFT_ALLIED_EPROPELLED_EM4215",
        "ESC_ALLIED_APD_80F3X",
    }
    sampler = StageCSampler.from_checkpoint(ckpt_path, device="cpu")
    designs, telemetry = sampler.sample_designs(
        schema=schema,
        scenario=schema.scenario_defaults,
        n_samples=16,
        allowed_origins={"ALLIED"},
        excluded_skus=excluded,
        rotate_tie_policies=True,
        seed=77,
    )
    assert len(designs) == 16
    assert telemetry["nfe_reduction_frac"] == pytest.approx(0.20, abs=1e-9)
    for ir in designs:
        assert all(0.0 - 1e-6 <= v <= 1.0 + 1e-6 for v in ir.x_norm)
        for cat, sku_id in ir.selected_skus.items():
            assert sku_id not in excluded, f"Emitted banned SKU {sku_id}"
            item = schema.catalog.get(sku_id)
            assert item.origin_tier == "ALLIED", f"Emitted non-ALLIED SKU {cat}:{sku_id}"

    # Verify normalize_mission_vector aligns with mission bounds midpoint & m_safe==0 boundary weight
    mid_scen = {k: 0.5 * (lo + hi) for k, (lo, hi) in mission_bounds.items()}
    assert np.allclose(normalize_mission_vector(mid_scen, mission_bounds), 0.0, atol=1e-6)
    w_bd = compute_balanced_sample_weights(
        y_feasible=np.array([1.0, 0.0, 0.0]),
        raw_m_safe=np.array([0.5, 0.0, -2.0]),
    )
    assert w_bd[1] / w_bd[2] == pytest.approx(2.0, abs=1e-6)


def test_stage_c_runs_end_to_end_on_non_uav_synthetic_domain() -> None:
    """Verify Stage C operates end-to-end on an arbitrary non-UAV 6-D 2-category schema."""
    items = {}
    for i in range(6):
        items[f"PUMP_{i}"] = SKUItem(
            sku_id=f"PUMP_{i}",
            category="pump",
            display_name=f"Pump {i}",
            manufacturer=f"MfrP{i % 2}",
            origin_country="USA",
            origin_tier="ALLIED" if i < 4 else "OTHER",
            unit_cost_usd=100.0 + 25.0 * i,
            specs={"flow_lpm": 20.0 + 10.0 * i, "head_m": 5.0 + 2.0 * i, "mass_kg": 1.0 + 0.2 * i},
            provenance_note="Synthetic pump",
        )
    for j in range(6):
        items[f"RAD_{j}"] = SKUItem(
            sku_id=f"RAD_{j}",
            category="radiator",
            display_name=f"Radiator {j}",
            manufacturer=f"MfrR{j % 3}",
            origin_country="USA",
            origin_tier="ALLIED" if j < 4 else "PRC",
            unit_cost_usd=150.0 + 20.0 * j,
            specs={"ua_w_k": 300.0 + 100.0 * j, "mass_kg": 2.0 + 0.3 * j},
            provenance_note="Synthetic radiator",
        )

    synth_schema = ProblemSchema(
        schema_id="datacenter_cooling_test",
        version="1.0.0",
        domain="liquid_cooling",
        catalog_categories_order=["pump", "radiator"],
        variables=[
            VariableSpec(name="fin_pitch_mm", index=0, kind=VariableKind.CONTINUOUS, lower=1.0, upper=4.0, baseline=2.0),
            VariableSpec(name="plate_thick_mm", index=1, kind=VariableKind.CONTINUOUS, lower=2.0, upper=8.0, baseline=4.0),
            VariableSpec(name="flow_lpm", index=2, kind=VariableKind.CATALOG_FEATURE, lower=20.0, upper=70.0, baseline=40.0, catalog_category="pump", catalog_field="flow_lpm"),
            VariableSpec(name="head_m", index=3, kind=VariableKind.CATALOG_FEATURE, lower=5.0, upper=15.0, baseline=9.0, catalog_category="pump", catalog_field="head_m"),
            VariableSpec(name="ua_w_k", index=4, kind=VariableKind.CATALOG_FEATURE, lower=300.0, upper=800.0, baseline=500.0, catalog_category="radiator", catalog_field="ua_w_k"),
            VariableSpec(name="n_loops", index=5, kind=VariableKind.INTEGER, lower=1, upper=4, baseline=2),
        ],
        objectives=[
            ObjectiveSpec(name="thermal_margin_k", sense="maximize", hv_ref_point=0.0),
            ObjectiveSpec(name="bom_usd", sense="minimize", hv_ref_point=1000.0),
        ],
        constraints=[ConstraintSpec(name="t_junction_excess_c", m_safe_scale=10.0)],
        catalog=SubsystemCatalog(items=items),
        compatibility=CompatibilityGraph(),
        scenario_defaults={"rack_kw": 120.0, "coolant_c": 35.0},
    )

    s_table = CatalogFeatureTable.from_schema(synth_schema)
    s_bounds = {"rack_kw": (80.0, 200.0), "coolant_c": (20.0, 45.0)}
    rng = np.random.default_rng(7)
    rows = []
    for idx in range(40):
        ir = synth_schema.snap_design(
            synth_schema.denormalize(rng.random(synth_schema.dim), unbiased_ints=True),
            design_id=f"dc_{idx}",
        )
        yf = 1 if idx % 2 == 0 else 0
        ms = float(rng.uniform(0.1, 0.8)) if yf else float(rng.uniform(-1.5, -0.1))
        row: dict[str, object] = {
            "design_id": ir.design_id,
            "split": "train" if idx < 30 else "val",
            "tier_l_status": "RESOLVED_PASS" if yf else "RESOLVED_VIOLATION",
            "y_feasible": yf,
            "m_safe": ms,
        }
        for v in synth_schema.variables:
            row[f"x_norm_{v.name}"] = ir.x_norm[v.index]
        for c in synth_schema.catalog_categories():
            row[f"sku_{c}"] = ir.selected_skus[c]
        for mk, (lo, hi) in s_bounds.items():
            row[f"c_mission_{mk}"] = float(rng.uniform(lo, hi))
        rows.append(row)

    df_s = pd.DataFrame(rows)
    tr_ds = Stage0FlowDataset(df_s, synth_schema, s_bounds, catalog_table=s_table, split="train")
    va_ds = Stage0FlowDataset(df_s, synth_schema, s_bounds, catalog_table=s_table, split="val")
    model = StageCCFMModel(
        StageCModelConfig(
            state_dim=synth_schema.dim,
            mission_dim=2,
            sku_feat_dim=s_table.feature_dim,
            n_categories=s_table.num_categories,
            hidden_dim=64,
            num_blocks=2,
            time_embed_dim=32,
            cat_embed_dim=32,
        )
    )
    trainer = StageCTrainer(
        model, s_table, config=StageCTrainConfig(epochs=2, batch_size=10, seed=1), device="cpu"
    )
    trainer.fit(tr_ds, va_ds)
    sampler = StageCSampler(trainer.ema_model, s_bounds, s_table.export_stats(), device="cpu")
    designs, tel = sampler.sample_designs(
        synth_schema,
        {"rack_kw": 150.0},
        n_samples=1,
        allowed_origins={"ALLIED"},
        excluded_skus={"PUMP_0"},
        seed=9,
    )
    assert len(designs) == 1
    assert designs[0].selected_skus["pump"] != "PUMP_0"
    assert synth_schema.catalog.get(designs[0].selected_skus["pump"]).origin_tier == "ALLIED"
    assert synth_schema.catalog.get(designs[0].selected_skus["radiator"]).origin_tier == "ALLIED"
    assert tel["nfe_total"] == 80
