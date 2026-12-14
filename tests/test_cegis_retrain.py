"""Unit and integration tests for Milestone M2 Dev CEGIS retraining."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_cegis_retrain import (  # noqa: E402
    DEV_REGIME_GATES,
    balance_cegis_dataframe,
    build_dev_corners,
    build_dev_regimes,
    extract_tier_l_cegis_rows,
    render_cegis_retrain_plot,
    sha256_file,
)
from veriaero.contracts.schema import ProblemSchema  # noqa: E402
from veriaero.contracts.types import SolverStatus  # noqa: E402
from veriaero.stage_c.catalog_encoder import CatalogFeatureTable  # noqa: E402
from veriaero.stage_c.dataset import Stage0FlowDataset  # noqa: E402
from veriaero.stage_c.model import StageCCFMModel  # noqa: E402

SCHEMA_PATH = REPO_ROOT / "configs" / "uav25kg_schema.json"
METRICS_PATH = REPO_ROOT / "data" / "stage_b" / "cegis_retrain_metrics.json"
CKPT_PATH = REPO_ROOT / "outputs" / "stage_c" / "stage_c_v32_cegis.pt"


@pytest.fixture(scope="module")
def schema() -> ProblemSchema:
    return ProblemSchema.from_json_file(SCHEMA_PATH)


def _make_synthetic_cegis_pool(
    schema: ProblemSchema,
    n_arc_pos: int = 90,
    n_arc_neg_near: int = 80,
    n_arc_neg_deep: int = 40,
    n_other_pos: int = 120,
    n_other_neg: int = 120,
) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    m_keys = ["cruise_speed_mps", "gust_u_de_mps", "headwind_mps", "mtow_limit_kg", "payload_kg", "rho_air", "t_amb_c"]
    cats = schema.catalog_categories()
    skus_by_cat = {cat: [s.sku_id for s in schema.catalog.by_category(cat)] for cat in cats}
    rows: list[dict[str, Any]] = []

    def _add_rows(count: int, y_val: int, m_lo: float, m_hi: float, t_amb: float, corner: str) -> None:
        for i in range(count):
            row: dict[str, Any] = {
                "design_id": f"{corner}_{y_val}_{i}",
                "y_feasible": y_val,
                "m_safe": float(rng.uniform(m_lo, m_hi)),
                "tier_l_status": SolverStatus.RESOLVED_PASS.value if y_val == 1 else SolverStatus.RESOLVED_VIOLATION.value,
                "source_corner": corner,
            }
            for v in schema.variables:
                row[f"x_norm_{v.name}"] = float(rng.uniform(0.05, 0.95))
            for k in m_keys:
                row[f"c_mission_{k}"] = float(schema.scenario_defaults[k])
            row["c_mission_t_amb_c"] = float(t_amb)
            for cat in cats:
                row[f"sku_{cat}"] = str(rng.choice(skus_by_cat[cat]))
            rows.append(row)

    _add_rows(n_arc_pos, 1, 0.02, 0.40, -10.0, "tier_l_arctic_10c")
    _add_rows(n_arc_neg_near, 0, -0.55, -0.02, -10.0, "tier_l_arctic_10c")
    _add_rows(n_arc_neg_deep, 0, -2.50, -0.80, -5.0, "tier_l_arctic_5c")
    _add_rows(n_other_pos // 2, 1, 0.02, 0.45, 35.0, "tier_l_dev_hot_high_gust")
    _add_rows(n_other_pos - n_other_pos // 2, 1, 0.02, 0.45, 25.0, "tier_l_dev_ndaa_allied")
    _add_rows(n_other_neg // 2, 0, -0.50, -0.02, 35.0, "tier_l_dev_hot_high_gust")
    _add_rows(n_other_neg - n_other_neg // 2, 0, -0.50, -0.02, 25.0, "tier_l_dev_interior_hole")
    return pd.DataFrame(rows)


def test_run_cegis_retrain_has_zero_quarantine_imports() -> None:
    src = (REPO_ROOT / "scripts" / "run_cegis_retrain.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("eval_quarantine")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("eval_quarantine")


def test_dev_regimes_and_cold_soak_corners(schema: ProblemSchema) -> None:
    regimes = build_dev_regimes(schema)
    assert set(regimes.keys()) == {
        "dev_nominal_full",
        "dev_ndaa_allied",
        "dev_interior_hole",
        "dev_arctic_coldsoak_10c",
        "dev_hot_high_gust",
    }
    arc_scen, arc_org, arc_excl = regimes["dev_arctic_coldsoak_10c"]
    assert arc_scen["t_amb_c"] == -10.0
    assert arc_scen["cold_soak_takeoff"] == 1.0
    assert arc_org == {"ALLIED"}
    assert arc_excl is None

    corners = build_dev_corners(schema)
    corner_map = {c.corner_id: c for c in corners}
    assert "arctic_cold_soak" in corner_map
    assert corner_map["arctic_cold_soak"].overrides["cold_soak_takeoff"] == 1.0
    assert corner_map["arctic_cold_soak"].overrides["t_amb_c"] == -10.0


def test_balance_cegis_dataframe_guarantees_arctic_and_near_boundary(schema: ProblemSchema) -> None:
    pool = _make_synthetic_cegis_pool(schema)
    balanced = balance_cegis_dataframe(
        [pool],
        target_total=280,
        min_arctic_pos=65,
        min_arctic_neg=65,
        seed=42,
    )
    assert 200 <= len(balanced) <= 350
    pos_frac = float((balanced["y_feasible"] == 1).mean())
    assert 0.40 <= pos_frac <= 0.60

    is_arc = balanced["c_mission_t_amb_c"] <= -5.0
    arc_pos = int((is_arc & (balanced["y_feasible"] == 1)).sum())
    arc_neg = int((is_arc & (balanced["y_feasible"] == 0)).sum())
    assert arc_pos >= 60
    assert arc_neg >= 60

    # Near-boundary m_safe in [-0.6, 0.0) should be strongly preferred over deep violations
    arc_neg_rows = balanced[is_arc & (balanced["y_feasible"] == 0)]
    near_frac = float(((arc_neg_rows["m_safe"] >= -0.6) & (arc_neg_rows["m_safe"] < 0.0)).mean())
    assert near_frac >= 0.90

    # Verify compatibility with Stage0FlowDataset
    manifest = json.loads((REPO_ROOT / "data" / "stage0" / "stage0_manifest.json").read_text(encoding="utf-8"))
    ds = Stage0FlowDataset(
        df=balanced,
        schema=schema,
        mission_bounds=manifest["config"]["mission_bounds"],
        catalog_table=CatalogFeatureTable.from_schema(schema),
        split=None,
    )
    assert len(ds) == len(balanced)


def test_extract_tier_l_cegis_rows_filters_unresolved(schema: ProblemSchema) -> None:
    manifest = json.loads((REPO_ROOT / "data" / "stage0" / "stage0_manifest.json").read_text(encoding="utf-8"))
    mission_bounds = manifest["config"]["mission_bounds"]
    base_ir = schema.snap_design(schema.baseline_vector(), design_id="t_base")
    evals = [
        {"status": SolverStatus.RESOLVED_PASS.value, "m_safe": 0.25, "compat_ok": True},
        {"status": SolverStatus.RESOLVED_VIOLATION.value, "m_safe": -0.15, "compat_ok": True},
        {"status": SolverStatus.UNRESOLVED_NUMERICAL.value, "m_safe": float("nan"), "compat_ok": True},
    ]
    df = extract_tier_l_cegis_rows(
        schema=schema,
        mission_bounds=mission_bounds,
        designs=[base_ir, base_ir, base_ir],
        eval_rows=evals,
        scenario=dict(schema.scenario_defaults),
        source_corner="unit_test",
    )
    assert len(df) == 2
    assert list(df["y_feasible"]) == [1, 0]


def test_render_cegis_retrain_plot_synthetic(tmp_path: Path) -> None:
    def _reg(rate: float) -> dict[str, Any]:
        return {
            "n_samples": 50,
            "tier_l_pass_count": int(round(50 * rate)),
            "tier_l_pass_rate": rate,
            "compat_ok_rate": 0.95,
            "median_m_safe": 0.1,
            "hypervolume_raw": 40000.0,
        }

    syn_metrics = {
        "cfg_params_locked": {"w": 1.5, "alpha": 0.5, "m_target": 0.3},
        "rounds": [
            {
                "round_idx": 1,
                "finetune_history": {
                    "best_epoch": 10,
                    "best_val_loss": 0.22,
                    "train_loss": [0.30, 0.26, 0.23],
                    "val_loss": [0.28, 0.24, 0.22],
                },
            },
            {
                "round_idx": 2,
                "finetune_history": {
                    "best_epoch": 12,
                    "best_val_loss": 0.20,
                    "train_loss": [0.22, 0.20, 0.19],
                    "val_loss": [0.22, 0.20, 0.205],
                },
            },
        ],
        "eval_comparison": {
            "pre_cegis": {k: _reg(0.12 if "arctic" in k else 0.85) for k in DEV_REGIME_GATES},
            "round_1": {k: _reg(0.32 if "arctic" in k else 0.86) for k in DEV_REGIME_GATES},
            "post_cegis": {k: _reg(0.42 if "arctic" in k else 0.88) for k in DEV_REGIME_GATES},
        },
    }
    out_png = tmp_path / "cegis_curve.png"
    render_cegis_retrain_plot(syn_metrics, out_png)
    assert out_png.is_file() and out_png.stat().st_size > 10_000


def test_locked_cegis_outputs_and_acceptance_gates() -> None:
    if not METRICS_PATH.is_file() or not CKPT_PATH.is_file():
        pytest.skip("CEGIS retraining artifacts not yet generated.")

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    assert metrics["schema_version"] == "1.0.0"
    assert metrics["host_provenance"]["host_id"] == "C2-WSL2"
    assert metrics["final_checkpoint"] == "outputs/stage_c/stage_c_v32_cegis.pt"
    assert metrics["final_checkpoint_sha256"] == sha256_file(CKPT_PATH)

    _, ckpt_meta = StageCCFMModel.load_checkpoint(CKPT_PATH, map_location="cpu")
    assert ckpt_meta["cfg_params"] == metrics["cfg_params_locked"]
    assert len(metrics["rounds"]) == 2
    for rnd in metrics["rounds"]:
        assert rnd["arctic_pos_rows"] >= 60
        assert rnd["arctic_neg_rows"] >= 60
        assert 200 <= rnd["n_cegis_rows"] <= 350

    post = metrics["eval_comparison"]["post_cegis"]
    pre = metrics["eval_comparison"]["pre_cegis"]
    for reg, gate in DEV_REGIME_GATES.items():
        assert post[reg]["tier_l_pass_rate"] >= gate, (
            f"Dev regime {reg} pass rate {post[reg]['tier_l_pass_rate']:.3f} < gate {gate:.3f}"
        )
    assert (
        post["dev_arctic_coldsoak_10c"]["tier_l_pass_rate"]
        >= pre["dev_arctic_coldsoak_10c"]["tier_l_pass_rate"] + 0.13
    )
