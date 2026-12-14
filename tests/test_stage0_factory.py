"""Tests for domain-agnostic Stage 0 Data Factory (`veriaero.data_factory`)."""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from veriaero.contracts.schema import DesignIR, ProblemSchema
from veriaero.contracts.types import BudgetLedger, EvalResult, OracleTier, SolverStatus
from veriaero.data_factory import Stage0Config, Stage0DataFactory
from veriaero.physics.tier_l_uav import TierLUAVOracle

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = REPO_ROOT / "configs" / "uav25kg_schema.json"


def _make_l(schema: ProblemSchema) -> TierLUAVOracle:
    return TierLUAVOracle(schema=schema)


def test_stage0_data_factory_domain_agnostic_firewall() -> None:
    """data_factory.py must NEVER import UAV physics, external solvers, or eval_quarantine."""
    target = REPO_ROOT / "src" / "veriaero" / "data_factory.py"
    tree = ast.parse(target.read_text(encoding="utf-8"), filename=str(target))
    forbidden = ("veriaero.physics", "veriaero.solvers", "eval_quarantine")
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(alias.name == p or alias.name.startswith(p + ".") for p in forbidden):
                    violations.append(f"line {node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if any(mod == p or mod.startswith(p + ".") for p in forbidden):
                violations.append(f"line {node.lineno}: from {mod}")
    assert not violations, "Domain-agnostic boundary breached:\n" + "\n".join(violations)


def test_stage0_factory_smoke_determinism_and_sha256_manifest(tmp_path: Path) -> None:
    """Stage 0 produces deterministic 80/10/10 Parquet corpus + SHA-256 locked manifest."""
    schema = ProblemSchema.from_json_file(SCHEMA_PATH)
    cfg = Stage0Config(n_total=40, n_h1_coupled=0, workers=1, seed=123)

    out_a = tmp_path / "run_a"
    man_a = Stage0DataFactory(schema=schema, tier_l_factory=_make_l, config=cfg).run(
        out_dir=out_a, manifest_path=out_a / "manifest.json"
    )
    out_b = tmp_path / "run_b"
    man_b = Stage0DataFactory(schema=schema, tier_l_factory=_make_l, config=cfg).run(
        out_dir=out_b, manifest_path=out_b / "manifest.json"
    )

    assert man_a["corpus_stats"]["n_total"] == 40
    split_counts = man_a["corpus_stats"]["split_counts"]
    assert sum(split_counts.values()) == 40
    for sp in ("train", "val", "test"):
        assert split_counts[sp] >= 2, f"Expected non-empty split '{sp}' >= 2, got {split_counts}"
    assert man_a["corpus_stats"]["y_feasible_count"] >= 1
    assert man_a["budget_ledger"]["total_calls"] == 40

    parquet_a = out_a / "stage0_corpus.parquet"
    parquet_b = out_b / "stage0_corpus.parquet"
    assert parquet_a.is_file()

    # SHA-256 lock verification
    sha = hashlib.sha256(parquet_a.read_bytes()).hexdigest()
    assert man_a["files_sha256"][str(parquet_a)] == sha

    # Deterministic feature & split reproducibility for identical seed
    df_a = pd.read_parquet(parquet_a)
    df_b = pd.read_parquet(parquet_b)
    assert "lineage_group_id" in df_a.columns
    assert list(df_a["lineage_group_id"]) == list(df_b["lineage_group_id"])
    assert list(df_a["split"]) == list(df_b["split"])
    assert list(df_a["y_feasible"]) == list(df_b["y_feasible"])
    assert np.allclose(
        df_a["x_norm_wing_area_m2"].to_numpy(),
        df_b["x_norm_wing_area_m2"].to_numpy(),
        atol=1e-7,
    )
    assert man_a["corpus_stats"]["y_feasible_count"] == man_b["corpus_stats"]["y_feasible_count"]

    # Zero-leakage lineage-grouped split: strictly pairwise disjoint lineage_group_id across train/val/test
    split_groups = {
        sp: set(df_a.loc[df_a["split"] == sp, "lineage_group_id"])
        for sp in ("train", "val", "test")
    }
    assert split_groups["train"].isdisjoint(split_groups["val"])
    assert split_groups["train"].isdisjoint(split_groups["test"])
    assert split_groups["val"].isdisjoint(split_groups["test"])

    # Live mission payload_kg persisted (zero rows with 0.0)
    assert int((df_a["c_mission_payload_kg"] == 0.0).sum()) == 0
    assert float(df_a["c_mission_payload_kg"].min()) >= 2.0


def test_stage0_phase1_all_44_skus_covered(tmp_path: Path) -> None:
    """Phase-1 pure+allied+balanced Sobol covers all 44 SKUs naturally without Phase 2."""
    schema = ProblemSchema.from_json_file(SCHEMA_PATH)
    cfg = Stage0Config(n_total=320, n_global_frac=1.0, n_h1_coupled=0, workers=1, seed=7)
    out_dir = tmp_path / "phase1_44skus"
    man = Stage0DataFactory(schema=schema, tier_l_factory=_make_l, config=cfg).run(
        out_dir=out_dir, manifest_path=out_dir / "manifest.json"
    )

    stats = man["corpus_stats"]
    assert stats["n_total"] == 320
    assert stats["all_skus_covered"] is True
    assert sum(len(cat_counts) for cat_counts in stats["sku_coverage_counts"].values()) == 44
    for cat, cat_counts in stats["sku_coverage_counts"].items():
        for sku_id, cnt in cat_counts.items():
            assert cnt >= 1, f"Phase-1 global_sobol missed {cat}:{sku_id}"

    df = pd.read_parquet(out_dir / "stage0_corpus.parquet")
    assert set(df["sample_phase"]) == {"global_sobol"}


class _MockTriStateH1Oracle:
    """Mock Tier-H1 oracle injecting 1 UNRESOLVED_NUMERICAL and 1 RESOLVED_VIOLATION on Tier-L feasible anchors."""

    def __init__(self, schema: ProblemSchema) -> None:
        self._schema = schema
        self._tier_l = TierLUAVOracle(schema=schema)
        self._feasible_seen = 0

    @property
    def name(self) -> str:
        return "mock_tristate_h1"

    @property
    def tier(self) -> OracleTier:
        return OracleTier.H1

    @property
    def schema_id(self) -> str:
        return self._schema.schema_id

    @property
    def approx_cost_s(self) -> float:
        return 0.01

    @property
    def provides_outputs(self) -> tuple[str, ...]:
        return ("verified_range_km", "domestic_bom_cost_usd", "cold_oei_margin")

    @property
    def sub_oracles(self) -> tuple[()]:
        return ()

    def evaluate(
        self,
        design: DesignIR,
        scenario: dict[str, float] | None = None,
        ledger: BudgetLedger | None = None,
    ) -> EvalResult:
        l_res = self._tier_l.evaluate(design, scenario=scenario, ledger=None)
        if l_res.status == SolverStatus.RESOLVED_PASS:
            self._feasible_seen += 1
            if self._feasible_seen == 1:
                res = EvalResult(
                    design_id=design.design_id,
                    oracle_name=self.name,
                    tier=OracleTier.H1,
                    status=SolverStatus.UNRESOLVED_NUMERICAL,
                    wall_time_s=0.01,
                    failure_reason="MockXFoilTimeout: timed out on GL station 3",
                )
            elif self._feasible_seen == 2:
                viol_cons = dict(l_res.constraints)
                viol_cons["maneuver_stress_margin_mpa"] = 25.0
                res = EvalResult(
                    design_id=design.design_id,
                    oracle_name=self.name,
                    tier=OracleTier.H1,
                    status=SolverStatus.RESOLVED_VIOLATION,
                    objectives=dict(l_res.objectives),
                    constraints=viol_cons,
                    m_safe=-0.25,
                    wall_time_s=0.01,
                )
            else:
                res = EvalResult(
                    design_id=design.design_id,
                    oracle_name=self.name,
                    tier=OracleTier.H1,
                    status=SolverStatus.RESOLVED_PASS,
                    objectives=dict(l_res.objectives),
                    constraints=dict(l_res.constraints),
                    m_safe=l_res.m_safe,
                    wall_time_s=0.01,
                )
        else:
            res = EvalResult(
                design_id=design.design_id,
                oracle_name=self.name,
                tier=OracleTier.H1,
                status=SolverStatus.RESOLVED_VIOLATION,
                objectives=dict(l_res.objectives),
                constraints=dict(l_res.constraints),
                m_safe=l_res.m_safe,
                wall_time_s=0.01,
            )

        if ledger is not None:
            ledger.debit(res)
        return res


def test_stage0_tristate_h1_label_flip_and_failure_reason(tmp_path: Path) -> None:
    """label_flip_count excludes UNRESOLVED_NUMERICAL; resolved_count & tier_h1_failure_reason persist cleanly."""
    schema = ProblemSchema.from_json_file(SCHEMA_PATH)
    cfg = Stage0Config(n_total=60, n_h1_coupled=5, workers=1, seed=123)
    out_dir = tmp_path / "tristate_h1"

    man = Stage0DataFactory(
        schema=schema,
        tier_l_factory=_make_l,
        tier_h1_factory=lambda s: _MockTriStateH1Oracle(s),
        config=cfg,
    ).run(out_dir=out_dir, manifest_path=out_dir / "manifest.json")

    h1 = man["tier_h1_anchors"]
    assert h1["enabled"] is True
    assert h1["n_anchors"] == 5
    assert h1["resolved_count"] == 4
    assert h1["label_flip_count"] == 1
    assert h1["unresolved_on_tier_l_feasible_count"] == 1

    df_h1 = pd.read_parquet(out_dir / "stage0_tier_h1_anchors.parquet")
    assert "tier_h1_failure_reason" in df_h1.columns
    unres_rows = df_h1[df_h1["tier_h1_status"] == SolverStatus.UNRESOLVED_NUMERICAL.value]
    assert len(unres_rows) == 1
    assert "MockXFoilTimeout" in str(unres_rows["tier_h1_failure_reason"].iloc[0])
    res_rows = df_h1[df_h1["tier_h1_status"] != SolverStatus.UNRESOLVED_NUMERICAL.value]
    assert all(str(val) == "" for val in res_rows["tier_h1_failure_reason"])
