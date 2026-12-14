"""Domain-agnostic Adversarial Corner Falsifier & CEGIS Dataset Exporter.

Stress-tests verified Pareto/elite designs across scenario corner perturbations
(Tier L screening -> Tier H1 coupled verification on tightest margins), applies
conservative dominance labeling for CEGIS replay, and exports DataFrames matching
``Stage0FlowDataset`` columns without hardcoding domain literals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

import pandas as pd

from veriaero.contracts.schema import DesignIR, DisciplineOracle, ProblemSchema
from veriaero.contracts.types import BudgetLedger, EvalResult, SolverStatus


@dataclass
class CornerSpec:
    """Named scenario perturbation corner (overrides or bounded deltas)."""

    corner_id: str
    overrides: dict[str, float] = field(default_factory=dict)
    additive_deltas: dict[str, float] = field(default_factory=dict)
    scale_factors: dict[str, float] = field(default_factory=dict)
    min_abs_values: dict[str, float] = field(default_factory=dict)


def build_mission_extreme_corners(
    base_scenario: Mapping[str, float],
    mission_bounds: Mapping[str, tuple[float, float] | Sequence[float]],
    max_corners: int = 4,
) -> list[CornerSpec]:
    """Derive generic scenario stress corners directly from ``mission_bounds``."""
    keys = sorted(mission_bounds.keys())
    if not keys:
        return [CornerSpec(corner_id="nominal", overrides=dict(base_scenario))]

    hi_overrides = {k: float(mission_bounds[k][1]) for k in keys}
    lo_overrides = {k: float(mission_bounds[k][0]) for k in keys}
    corners = [
        CornerSpec(corner_id="all_upper_bounds", overrides=hi_overrides),
        CornerSpec(corner_id="all_lower_bounds", overrides=lo_overrides),
    ]
    for k in keys:
        if len(corners) >= max_corners:
            break
        lo, hi = float(mission_bounds[k][0]), float(mission_bounds[k][1])
        base_v = float(base_scenario.get(k, 0.5 * (lo + hi)))
        target = hi if abs(hi - base_v) >= abs(lo - base_v) else lo
        corners.append(CornerSpec(corner_id=f"extreme_{k}", overrides={k: target}))
    return corners[:max_corners]


def apply_corner_spec(
    base_scenario: Mapping[str, float],
    corner: CornerSpec,
    mission_bounds: Mapping[str, tuple[float, float] | Sequence[float]] | None = None,
) -> dict[str, float]:
    """Instantiate a concrete scenario dict while clamping safely inside bounds."""
    scen = {k: float(v) for k, v in base_scenario.items()}
    for k, factor in corner.scale_factors.items():
        if k in scen:
            scen[k] = scen[k] * float(factor)
    for k, delta in corner.additive_deltas.items():
        scen[k] = scen.get(k, 0.0) + float(delta)
    for k, val in corner.overrides.items():
        scen[k] = float(val)
    for k, min_abs in corner.min_abs_values.items():
        cur = scen.get(k, 0.0)
        sign = 1.0 if cur >= 0.0 else -1.0
        if abs(cur) < float(min_abs):
            scen[k] = sign * float(min_abs)

    if mission_bounds:
        for k, (lo_raw, hi_raw) in mission_bounds.items():
            if k in scen:
                lo, hi = float(lo_raw), float(hi_raw)
                scen[k] = min(max(scen[k], lo), hi)
    return scen


@dataclass
class FalsificationRecord:
    """Single design's conservative-dominance corner verification record."""

    design_id: str
    ir: DesignIR
    worst_corner_id: str
    worst_corner_scenario: dict[str, float]
    corner_results_l: dict[str, EvalResult]
    verified_result_h1: EvalResult | None
    h1_corner_id: str | None
    status: str  # "SURVIVED", "FALSIFIED_L", "FALSIFIED_H1", "UNRESOLVED"
    y_feasible: int | None
    m_safe_conservative: float | None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "design_id": self.design_id,
            "worst_corner_id": self.worst_corner_id,
            "h1_corner_id": self.h1_corner_id,
            "status": self.status,
            "y_feasible": self.y_feasible,
            "m_safe_conservative": self.m_safe_conservative,
            "selected_skus": dict(self.ir.selected_skus),
        }


@dataclass
class FalsifierReport:
    """Aggregate report + conservative-dominance CEGIS replay rows."""

    records: list[FalsificationRecord]
    ledger_l: BudgetLedger
    ledger_h1: BudgetLedger

    @property
    def survived_count(self) -> int:
        return sum(1 for r in self.records if r.status == "SURVIVED")

    @property
    def falsified_count(self) -> int:
        return sum(1 for r in self.records if r.status.startswith("FALSIFIED"))

    @property
    def unresolved_count(self) -> int:
        return sum(1 for r in self.records if r.status == "UNRESOLVED")

    def to_cegis_dataframe(
        self,
        schema: ProblemSchema,
        mission_bounds: Mapping[str, tuple[float, float] | Sequence[float]],
    ) -> pd.DataFrame:
        """Build resolved CEGIS training/replay rows matching Stage0FlowDataset."""
        mission_keys = sorted(mission_bounds.keys())
        cats = schema.catalog_categories()
        rows: list[dict[str, Any]] = []

        for rec in self.records:
            if rec.y_feasible is None or rec.m_safe_conservative is None:
                continue
            if not math.isfinite(rec.m_safe_conservative):
                continue
            row: dict[str, Any] = {
                "design_id": rec.design_id,
                "y_feasible": int(rec.y_feasible),
                "m_safe": float(rec.m_safe_conservative),
                "tier_l_status": (
                    SolverStatus.RESOLVED_PASS.value
                    if rec.y_feasible == 1
                    else SolverStatus.RESOLVED_VIOLATION.value
                ),
                "source_corner": rec.h1_corner_id or rec.worst_corner_id,
            }
            for v in schema.variables:
                row[f"x_norm_{v.name}"] = float(rec.ir.x_norm[v.index])
            for k in mission_keys:
                lo, hi = float(mission_bounds[k][0]), float(mission_bounds[k][1])
                raw_val = float(
                    rec.worst_corner_scenario.get(
                        k, schema.scenario_defaults.get(k, 0.5 * (lo + hi))
                    )
                )
                # Preserve physical units in Stage0 parquet schema (dataset normalizes c_mission_*)
                row[f"c_mission_{k}"] = raw_val
            for cat in cats:
                row[f"sku_{cat}"] = str(rec.ir.selected_skus.get(cat, ""))
            rows.append(row)

        return pd.DataFrame(rows)


class AdversarialCornerFalsifier:
    """Conservative-dominance stress tester for Stage B winners."""

    def __init__(
        self,
        schema: ProblemSchema,
        tier_l_oracle: DisciplineOracle,
        tier_h1_oracle: DisciplineOracle,
        mission_bounds: Mapping[str, tuple[float, float] | Sequence[float]] | None = None,
    ) -> None:
        self.schema = schema
        self.tier_l_oracle = tier_l_oracle
        self.tier_h1_oracle = tier_h1_oracle
        self.mission_bounds = (
            {k: (float(v[0]), float(v[1])) for k, v in sorted(mission_bounds.items())}
            if mission_bounds
            else {}
        )

    def _extract_m_safe(self, res: EvalResult) -> float | None:
        if res.status == SolverStatus.UNRESOLVED_NUMERICAL:
            return None
        if res.m_safe is not None and math.isfinite(res.m_safe):
            return float(res.m_safe)
        return float(self.schema.compute_m_safe(res.constraints))

    def falsify(
        self,
        designs: Sequence[DesignIR],
        base_scenario: Mapping[str, float] | None = None,
        corners: Sequence[CornerSpec] | None = None,
        max_h1_checks_per_design: int = 1,
        verify_l_falsified_in_h1: bool = False,
    ) -> FalsifierReport:
        """Evaluate every design across corners and emit CEGIS labels."""
        scen_base = dict(self.schema.scenario_defaults)
        if base_scenario:
            scen_base.update({k: float(v) for k, v in base_scenario.items()})

        corner_list = (
            list(corners)
            if corners is not None
            else build_mission_extreme_corners(scen_base, self.mission_bounds)
        )
        ledger_l = BudgetLedger()
        ledger_h1 = BudgetLedger()
        records: list[FalsificationRecord] = []

        for ir in designs:
            corner_res_l: dict[str, EvalResult] = {}
            corner_scens: dict[str, dict[str, float]] = {}
            resolved_l_margins: list[tuple[str, float, SolverStatus]] = []
            has_unresolved_l = False

            for corner in corner_list:
                c_scen = apply_corner_spec(
                    scen_base,
                    corner,
                    mission_bounds=self.mission_bounds if self.mission_bounds else None,
                )
                corner_scens[corner.corner_id] = c_scen
                res_l = self.tier_l_oracle.evaluate(ir, scenario=c_scen, ledger=ledger_l)
                corner_res_l[corner.corner_id] = res_l
                m_l = self._extract_m_safe(res_l)
                if m_l is None:
                    has_unresolved_l = True
                else:
                    resolved_l_margins.append((corner.corner_id, m_l, res_l.status))

            if not resolved_l_margins:
                fallback_id = corner_list[0].corner_id if corner_list else "nominal"
                records.append(
                    FalsificationRecord(
                        design_id=ir.design_id,
                        ir=ir,
                        worst_corner_id=fallback_id,
                        worst_corner_scenario=corner_scens.get(fallback_id, scen_base),
                        corner_results_l=corner_res_l,
                        verified_result_h1=None,
                        h1_corner_id=None,
                        status="UNRESOLVED",
                        y_feasible=None,
                        m_safe_conservative=None,
                    )
                )
                continue

            resolved_l_margins.sort(key=lambda item: item[1])
            worst_cid, worst_m_l, _ = resolved_l_margins[0]
            min_l_all = float(worst_m_l)
            l_failed = any(st == SolverStatus.RESOLVED_VIOLATION for _, _, st in resolved_l_margins)

            if l_failed and not verify_l_falsified_in_h1:
                records.append(
                    FalsificationRecord(
                        design_id=ir.design_id,
                        ir=ir,
                        worst_corner_id=worst_cid,
                        worst_corner_scenario=corner_scens[worst_cid],
                        corner_results_l=corner_res_l,
                        verified_result_h1=None,
                        h1_corner_id=None,
                        status="FALSIFIED_L",
                        y_feasible=0,
                        m_safe_conservative=min(min_l_all, -1e-6),
                    )
                )
                continue

            # Verify tightest-margin corner(s) on Tier H1
            checks = resolved_l_margins[: max(1, int(max_h1_checks_per_design))]
            worst_h1_res: EvalResult | None = None
            worst_h1_cid: str | None = None
            worst_h1_m: float | None = None
            any_h1_unresolved = False

            for cid, _, _ in checks:
                res_h1 = self.tier_h1_oracle.evaluate(
                    ir, scenario=corner_scens[cid], ledger=ledger_h1
                )
                m_h1 = self._extract_m_safe(res_h1)
                if m_h1 is None:
                    any_h1_unresolved = True
                    if worst_h1_res is None:
                        worst_h1_res = res_h1
                        worst_h1_cid = cid
                else:
                    if worst_h1_m is None or m_h1 < worst_h1_m:
                        worst_h1_m = m_h1
                        worst_h1_res = res_h1
                        worst_h1_cid = cid

            if worst_h1_m is None:
                if l_failed:
                    records.append(
                        FalsificationRecord(
                            design_id=ir.design_id,
                            ir=ir,
                            worst_corner_id=worst_cid,
                            worst_corner_scenario=corner_scens[worst_cid],
                            corner_results_l=corner_res_l,
                            verified_result_h1=worst_h1_res,
                            h1_corner_id=worst_h1_cid,
                            status="FALSIFIED_L",
                            y_feasible=0,
                            m_safe_conservative=min(min_l_all, -1e-6),
                        )
                    )
                else:
                    records.append(
                        FalsificationRecord(
                            design_id=ir.design_id,
                            ir=ir,
                            worst_corner_id=worst_cid,
                            worst_corner_scenario=corner_scens[worst_cid],
                            corner_results_l=corner_res_l,
                            verified_result_h1=worst_h1_res,
                            h1_corner_id=worst_h1_cid,
                            status="UNRESOLVED",
                            y_feasible=None,
                            m_safe_conservative=None,
                        )
                    )
                continue

            compat_ok = bool(ir.metadata.get("compat_ok", True))
            conservative_m = min(min_l_all, worst_h1_m)
            if worst_h1_res is not None and (
                worst_h1_res.status == SolverStatus.RESOLVED_VIOLATION or l_failed or not compat_ok
            ):
                status_str = "FALSIFIED_H1" if not l_failed else "FALSIFIED_L"
                records.append(
                    FalsificationRecord(
                        design_id=ir.design_id,
                        ir=ir,
                        worst_corner_id=worst_h1_cid or worst_cid,
                        worst_corner_scenario=corner_scens[worst_h1_cid or worst_cid],
                        corner_results_l=corner_res_l,
                        verified_result_h1=worst_h1_res,
                        h1_corner_id=worst_h1_cid,
                        status=status_str,
                        y_feasible=0,
                        m_safe_conservative=min(conservative_m, -1e-6),
                    )
                )
            elif has_unresolved_l or any_h1_unresolved:
                records.append(
                    FalsificationRecord(
                        design_id=ir.design_id,
                        ir=ir,
                        worst_corner_id=worst_h1_cid or worst_cid,
                        worst_corner_scenario=corner_scens[worst_h1_cid or worst_cid],
                        corner_results_l=corner_res_l,
                        verified_result_h1=worst_h1_res,
                        h1_corner_id=worst_h1_cid,
                        status="UNRESOLVED",
                        y_feasible=None,
                        m_safe_conservative=None,
                    )
                )
            else:
                records.append(
                    FalsificationRecord(
                        design_id=ir.design_id,
                        ir=ir,
                        worst_corner_id=worst_h1_cid or worst_cid,
                        worst_corner_scenario=corner_scens[worst_h1_cid or worst_cid],
                        corner_results_l=corner_res_l,
                        verified_result_h1=worst_h1_res,
                        h1_corner_id=worst_h1_cid,
                        status="SURVIVED",
                        y_feasible=1,
                        m_safe_conservative=max(conservative_m, 0.0),
                    )
                )

        return FalsifierReport(records=records, ledger_l=ledger_l, ledger_h1=ledger_h1)
