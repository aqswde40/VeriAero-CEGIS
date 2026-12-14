"""Milestone M2: Genuine 2-Round Dev CEGIS Retraining for VeriAero-CEGIS v3.2.

Strictly uses ``stage0_corpus.parquet`` ``split in {"train", "val"}`` and Dev-OOD
regimes/corners (zero peek at ``split == "test"`` or ``eval_quarantine/``).
Executes:
1. Pre-CEGIS zero-shot baseline evaluation across 5 Dev regimes (n=50 each).
2. Round 1: Stage B H1 search on ``dev_arctic_coldsoak_10c`` (budget=80) +
   ``AdversarialCornerFalsifier`` across 4 Dev corners + stratified Tier-L
   cold-soak/Dev-OOD harvesting -> balanced 16-epoch ``StageCTrainer.finetune_cegis``.
3. Round 2: Round-1 sampler falsification + short Stage B H1 polish (budget=40)
   + balanced Tier-L cold-soak/Dev-OOD harvesting -> 16-epoch ``finetune_cegis``.
4. Val-only ``cfg_params`` check (``w``, ``alpha``, ``m_target``) on the 5 Dev
   regimes, checkpoint re-save with SHA-256, JSON metrics export, and diagnostic plot.
"""

from __future__ import annotations

import argparse
from collections import Counter
from functools import partial
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_stage_b_gate import (  # noqa: E402
    _build_stage_b_replay_rows,
    _load_resolved_train_h1_anchors,
    _make_h1_oracle,
)
from train_stage_c import (  # noqa: E402
    HV_NORM_SCALE,
    INTERIOR_HOLE_EXCLUDED_SKUS,
    compute_3d_hypervolume,
    evaluate_designs_tier_l,
    summarize_regime_eval,
)
from veriaero.contracts.schema import DesignIR, ProblemSchema  # noqa: E402
from veriaero.contracts.types import HostProvenance, SolverStatus  # noqa: E402
from veriaero.physics.tier_h1_uav import TierH1UAVOracle  # noqa: E402
from veriaero.physics.tier_l_uav import TierLUAVOracle  # noqa: E402
from veriaero.stage_b import (  # noqa: E402
    AdversarialCornerFalsifier,
    CornerSpec,
    StageBConfig,
    StageBOptimizer,
    compute_schema_hypervolume,
    design_snap_key,
)
from veriaero.stage_c.catalog_encoder import CatalogFeatureTable  # noqa: E402
from veriaero.stage_c.dataset import Stage0FlowDataset  # noqa: E402
from veriaero.stage_c.model import StageCCFMModel  # noqa: E402
from veriaero.stage_c.sampler import StageCSampler  # noqa: E402
from veriaero.stage_c.trainer import StageCTrainConfig, StageCTrainer  # noqa: E402


DEV_REGIME_GATES: dict[str, float] = {
    "dev_nominal_full": 0.80,
    "dev_ndaa_allied": 0.78,
    "dev_interior_hole": 0.72,
    "dev_arctic_coldsoak_10c": 0.25,
    "dev_hot_high_gust": 0.84,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_dev_regimes(
    schema: ProblemSchema,
) -> dict[str, tuple[dict[str, float], set[str] | None, set[str] | None]]:
    """Return the 5 locked Dev-only evaluation & replay regimes (disjoint from eval_quarantine)."""
    base = dict(schema.scenario_defaults)
    return {
        "dev_nominal_full": (dict(base), None, None),
        "dev_ndaa_allied": (dict(base), {"ALLIED"}, None),
        "dev_interior_hole": (dict(base), None, set(INTERIOR_HOLE_EXCLUDED_SKUS)),
        "dev_arctic_coldsoak_10c": (
            {
                **base,
                "t_amb_c": -10.0,
                "rho_air": 1.32,
                "cold_soak_takeoff": 1.0,
                "gust_u_de_mps": 11.0,
                "headwind_mps": 3.0,
                "payload_kg": 4.0,
            },
            {"ALLIED"},
            None,
        ),
        "dev_hot_high_gust": (
            {
                **base,
                "t_amb_c": 35.0,
                "rho_air": 1.06,
                "gust_u_de_mps": 13.5,
                "headwind_mps": 5.0,
            },
            {"ALLIED"},
            None,
        ),
    }


def build_dev_corners(schema: ProblemSchema) -> list[CornerSpec]:
    """Return the 4 Dev stress corners for AdversarialCornerFalsifier."""
    return [
        CornerSpec(corner_id="nominal", overrides=dict(schema.scenario_defaults)),
        CornerSpec(
            corner_id="arctic_cold_soak",
            overrides={
                "t_amb_c": -10.0,
                "rho_air": 1.32,
                "cold_soak_takeoff": 1.0,
                "gust_u_de_mps": 11.0,
                "headwind_mps": 3.0,
                "payload_kg": 4.0,
            },
        ),
        CornerSpec(
            corner_id="hot_high_gust",
            overrides={
                "t_amb_c": 35.0,
                "rho_air": 1.06,
                "gust_u_de_mps": 13.5,
                "headwind_mps": 5.0,
            },
        ),
        CornerSpec(
            corner_id="heavy_payload",
            overrides={
                "payload_kg": 4.5,
                "mtow_limit_kg": 25.0,
                "gust_u_de_mps": 12.0,
            },
        ),
    ]


def extract_tier_l_cegis_rows(
    schema: ProblemSchema,
    mission_bounds: dict[str, tuple[float, float]],
    designs: Sequence[DesignIR],
    eval_rows: Sequence[dict[str, Any]],
    scenario: dict[str, float],
    source_corner: str,
) -> pd.DataFrame:
    """Convert evaluated Tier-L DesignIR + result dicts into Stage0FlowDataset-compatible rows."""
    m_keys = sorted(mission_bounds.keys())
    cats = schema.catalog_categories()
    rows: list[dict[str, Any]] = []

    for ir, ev in zip(designs, eval_rows):
        status = ev.get("status")
        if status == SolverStatus.UNRESOLVED_NUMERICAL.value:
            continue
        m_safe = float(ev.get("m_safe", float("nan")))
        if not np.isfinite(m_safe):
            continue
        compat_ok = bool(ev.get("compat_ok", ir.metadata.get("compat_ok", True)))
        y_val = 1 if (status == SolverStatus.RESOLVED_PASS.value and compat_ok) else 0
        if y_val == 0 and m_safe >= 0.0:
            m_safe = -0.05

        row: dict[str, Any] = {
            "design_id": str(ir.design_id),
            "y_feasible": int(y_val),
            "m_safe": float(m_safe),
            "tier_l_status": (
                SolverStatus.RESOLVED_PASS.value
                if y_val == 1
                else SolverStatus.RESOLVED_VIOLATION.value
            ),
            "source_corner": str(source_corner),
        }
        for v in schema.variables:
            row[f"x_norm_{v.name}"] = float(ir.x_norm[v.index])
        for k in m_keys:
            lo, hi = float(mission_bounds[k][0]), float(mission_bounds[k][1])
            row[f"c_mission_{k}"] = float(
                scenario.get(k, schema.scenario_defaults.get(k, 0.5 * (lo + hi)))
            )
        for cat in cats:
            row[f"sku_{cat}"] = str(ir.selected_skus.get(cat, ""))
        rows.append(row)

    return pd.DataFrame(rows)


def _dedup_cegis_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    work = df.copy()
    x_cols = sorted(c for c in work.columns if c.startswith("x_norm_"))
    c_cols = sorted(c for c in work.columns if c.startswith("c_mission_"))
    sku_cols = sorted(c for c in work.columns if c.startswith("sku_"))
    keys: list[str] = []
    for _, row in work.iterrows():
        x_sig = tuple(round(float(row[c]), 3) for c in x_cols)
        c_sig = tuple(round(float(row[c]), 1) for c in c_cols)
        s_sig = tuple(str(row[c]) for c in sku_cols)
        keys.append(f"{x_sig}|{c_sig}|{s_sig}|{int(row['y_feasible'])}")
    work["_dedup_key"] = keys
    work = work.drop_duplicates(subset=["_dedup_key"]).drop(columns=["_dedup_key"])
    return work.reset_index(drop=True)


def _select_near_boundary_first(
    neg_df: pd.DataFrame,
    n_target: int,
    seed: int,
) -> pd.DataFrame:
    if len(neg_df) <= n_target:
        return neg_df
    near = neg_df[(neg_df["m_safe"] >= -0.6) & (neg_df["m_safe"] < 0.0)]
    mid = neg_df[(neg_df["m_safe"] < -0.6) | (neg_df["m_safe"] >= 0.0)]
    if len(near) >= n_target:
        return near.sample(n=n_target, random_state=seed)
    rem = n_target - len(near)
    mid_pick = mid.sample(n=min(rem, len(mid)), random_state=seed + 1)
    return pd.concat([near, mid_pick], ignore_index=True)


def balance_cegis_dataframe(
    dfs: Sequence[pd.DataFrame],
    target_total: int = 280,
    min_arctic_pos: int = 60,
    min_arctic_neg: int = 60,
    seed: int = 42,
) -> pd.DataFrame:
    """Balance CEGIS rows across Dev regimes, guaranteeing Arctic cold-soak coverage and 40-60% pos."""
    non_empty = [d for d in dfs if d is not None and not d.empty]
    if not non_empty:
        return pd.DataFrame()

    raw = _dedup_cegis_df(pd.concat(non_empty, ignore_index=True))
    is_arctic = raw["c_mission_t_amb_c"] <= -5.0

    arctic_pos = raw[is_arctic & (raw["y_feasible"] == 1)]
    arctic_neg = raw[is_arctic & (raw["y_feasible"] == 0)]
    other_pos = raw[(~is_arctic) & (raw["y_feasible"] == 1)]
    other_neg = raw[(~is_arctic) & (raw["y_feasible"] == 0)]

    n_arc_pos = min(len(arctic_pos), max(min_arctic_pos, int(round(0.20 * target_total))))
    n_arc_neg = min(len(arctic_neg), max(min_arctic_neg, int(round(0.20 * target_total))))

    picked_arc_pos = (
        arctic_pos.sample(n=n_arc_pos, random_state=seed)
        if len(arctic_pos) > n_arc_pos
        else arctic_pos
    )
    picked_arc_neg = _select_near_boundary_first(arctic_neg, n_arc_neg, seed=seed + 10)

    half_target = target_total // 2
    rem_pos_budget = max(0, half_target - len(picked_arc_pos))
    rem_neg_budget = max(0, (target_total - half_target) - len(picked_arc_neg))

    def _stratified_pick(df_sub: pd.DataFrame, budget: int, sub_seed: int) -> pd.DataFrame:
        if budget <= 0 or df_sub.empty:
            return df_sub.iloc[0:0]
        if len(df_sub) <= budget:
            return df_sub
        # Give high-stress hot_high_gust ~60% of remaining non-Arctic budget so it is never diluted
        hot_mask = df_sub["source_corner"].astype(str).str.contains("hot_high_gust", na=False)
        hot_df = df_sub[hot_mask]
        rest_df = df_sub[~hot_mask]
        chosen_parts: list[pd.DataFrame] = []
        if not hot_df.empty and not rest_df.empty:
            hot_budget = min(len(hot_df), max(1, int(round(0.60 * budget))))
            chosen_parts.append(
                hot_df.sample(n=hot_budget, random_state=sub_seed)
                if len(hot_df) > hot_budget
                else hot_df
            )
            rem_b = budget - len(chosen_parts[0])
            work_rest = rest_df
        else:
            rem_b = budget
            work_rest = df_sub

        if rem_b > 0 and not work_rest.empty:
            if len(work_rest) <= rem_b:
                chosen_parts.append(work_rest)
            else:
                groups = [g for _, g in work_rest.groupby("source_corner", sort=True)]
                if len(groups) <= 1:
                    chosen_parts.append(work_rest.sample(n=rem_b, random_state=sub_seed + 5))
                else:
                    per_group = max(1, rem_b // len(groups))
                    chosen = []
                    leftovers = []
                    for idx_g, g in enumerate(groups):
                        if len(g) <= per_group:
                            chosen.append(g)
                        else:
                            take = g.sample(n=per_group, random_state=sub_seed + idx_g)
                            chosen.append(take)
                            leftovers.append(g.drop(index=take.index))
                    out_rest = pd.concat(chosen, ignore_index=True)
                    if len(out_rest) < rem_b and leftovers:
                        pool = pd.concat(leftovers, ignore_index=True)
                        need = min(rem_b - len(out_rest), len(pool))
                        out_rest = pd.concat(
                            [out_rest, pool.sample(n=need, random_state=sub_seed + 99)],
                            ignore_index=True,
                        )
                    if len(out_rest) > rem_b:
                        out_rest = out_rest.sample(n=rem_b, random_state=sub_seed + 199)
                    chosen_parts.append(out_rest)

        return pd.concat(chosen_parts, ignore_index=True) if chosen_parts else df_sub.iloc[0:0]

    picked_other_pos = _stratified_pick(other_pos, rem_pos_budget, seed + 20)
    picked_other_neg = _stratified_pick(other_neg, rem_neg_budget, seed + 40)

    combined = pd.concat(
        [picked_arc_pos, picked_arc_neg, picked_other_pos, picked_other_neg],
        ignore_index=True,
    )
    # Keep 40-60% positive balance if one pool was slightly smaller
    pos_all = combined[combined["y_feasible"] == 1]
    neg_all = combined[combined["y_feasible"] == 0]
    if len(pos_all) > 0 and len(neg_all) > 0:
        if len(pos_all) > int(1.45 * len(neg_all)):
            non_arc_pos = pos_all[pos_all["c_mission_t_amb_c"] > -5.0]
            arc_p = pos_all[pos_all["c_mission_t_amb_c"] <= -5.0]
            cap_other = max(0, int(1.45 * len(neg_all)) - len(arc_p))
            if len(non_arc_pos) > cap_other:
                non_arc_pos = non_arc_pos.sample(n=cap_other, random_state=seed + 50)
            pos_all = pd.concat([arc_p, non_arc_pos], ignore_index=True)
        elif len(neg_all) > int(1.45 * len(pos_all)):
            non_arc_neg = neg_all[neg_all["c_mission_t_amb_c"] > -5.0]
            arc_n = neg_all[neg_all["c_mission_t_amb_c"] <= -5.0]
            cap_other = max(0, int(1.45 * len(pos_all)) - len(arc_n))
            if len(non_arc_neg) > cap_other:
                non_arc_neg = non_arc_neg.sample(n=cap_other, random_state=seed + 60)
            neg_all = pd.concat([arc_n, non_arc_neg], ignore_index=True)
        combined = pd.concat([pos_all, neg_all], ignore_index=True)

    return combined.sample(frac=1.0, random_state=seed + 70).reset_index(drop=True)


def _jitter_feasible_designs(
    schema: ProblemSchema,
    base_designs: Sequence[DesignIR],
    n_needed: int,
    allowed_origins: set[str] | None,
    excluded_skus: set[str] | None,
    seed: int,
) -> list[DesignIR]:
    """Create local normalized-space perturbations around feasible designs for dense positive harvesting."""
    if not base_designs or n_needed <= 0:
        return []
    rng = np.random.default_rng(seed)
    active_idx = schema.active_variable_indices()
    out: list[DesignIR] = []
    for i in range(n_needed):
        parent = base_designs[i % len(base_designs)]
        u = np.array(parent.x_norm, dtype=np.float64, copy=True)
        noise = rng.normal(0.0, 0.045, size=len(active_idx))
        u[active_idx] = np.clip(u[active_idx] + noise, 0.0, 1.0)
        x_raw = schema.denormalize(u, unbiased_ints=True)
        policy = ("cost", "mass", "headroom")[i % 3]
        ir = schema.snap_design(
            x_raw,
            design_id=f"cegis_jit_{seed}_{i:04d}",
            allowed_origins=allowed_origins,
            excluded_skus=excluded_skus,
            tie_break_policy=policy,
        )
        out.append(ir)
    return out


def harvest_stratified_tier_l_rows(
    schema: ProblemSchema,
    sampler: StageCSampler,
    tier_l: TierLUAVOracle,
    regimes: dict[str, tuple[dict[str, float], set[str] | None, set[str] | None]],
    seed_base: int,
    workers: int = 4,
    arctic_seed_designs: Sequence[DesignIR] = (),
    min_arctic_pos_target: int = 75,
) -> pd.DataFrame:
    """Sample Stage C across Dev regimes + cold-soak (-5C, -10C) and harvest balanced Tier-L rows."""
    mission_bounds = sampler.mission_bounds
    collected: list[pd.DataFrame] = []

    # 1. Dense Arctic cold-soak harvesting (-10C and -5C with cold_soak_takeoff=1.0)
    arc10_scen, arc_allowed, arc_excl = regimes["dev_arctic_coldsoak_10c"]
    arc5_scen = {**arc10_scen, "t_amb_c": -5.0, "rho_air": 1.31}

    arc_pos_count = 0
    arc_pos_designs: list[DesignIR] = list(arctic_seed_designs)

    for idx_sub, (tag, scen, n_samp) in enumerate(
        [
            ("tier_l_arctic_10c", arc10_scen, 450),
            ("tier_l_arctic_5c", arc5_scen, 250),
        ]
    ):
        designs_batch: list[DesignIR] = []
        for m_idx, m_tgt in enumerate((0.15, 0.30)):
            n_part = n_samp // 2
            d_part, _ = sampler.sample_designs(
                schema=schema,
                scenario=scen,
                n_samples=n_part,
                allowed_origins=arc_allowed,
                excluded_skus=arc_excl,
                m_target=m_tgt,
                rotate_tie_policies=True,
                seed=seed_base + idx_sub * 100 + m_idx * 17,
                design_prefix=f"{tag}_m{m_idx}",
            )
            designs_batch.extend(d_part)

        ev_batch = evaluate_designs_tier_l(schema, designs_batch, scen, workers=workers)
        df_batch = extract_tier_l_cegis_rows(
            schema, mission_bounds, designs_batch, ev_batch, scen, source_corner=tag
        )
        collected.append(df_batch)
        if not df_batch.empty:
            arc_pos_count += int((df_batch["y_feasible"] == 1).sum())
            for ir, ev in zip(designs_batch, ev_batch):
                if ev["status"] == SolverStatus.RESOLVED_PASS.value and ev["compat_ok"]:
                    arc_pos_designs.append(ir)

    # Top up positive Arctic cold-soak rows via local jitter around verified Arctic winners if needed
    if arc_pos_count < min_arctic_pos_target and arc_pos_designs:
        n_jit = max(200, (min_arctic_pos_target - arc_pos_count) * 4)
        jit_designs = _jitter_feasible_designs(
            schema=schema,
            base_designs=arc_pos_designs,
            n_needed=n_jit,
            allowed_origins=arc_allowed,
            excluded_skus=arc_excl,
            seed=seed_base + 444,
        )
        ev_jit = evaluate_designs_tier_l(schema, jit_designs, arc10_scen, workers=workers)
        df_jit = extract_tier_l_cegis_rows(
            schema,
            mission_bounds,
            jit_designs,
            ev_jit,
            arc10_scen,
            source_corner="tier_l_arctic_10c_local",
        )
        if not df_jit.empty:
            collected.append(df_jit[df_jit["y_feasible"] == 1])

    # 2. Other Dev regimes (hot_high_gust heavily sampled to drive compat & gust compliance, plus ndaa/hole/nominal)
    other_specs = [
        ("dev_hot_high_gust", 400),
        ("dev_ndaa_allied", 120),
        ("dev_interior_hole", 120),
        ("dev_nominal_full", 120),
    ]
    for r_idx, (r_name, n_samp_r) in enumerate(other_specs):
        scen, allowed, excl = regimes[r_name]
        designs_r, _ = sampler.sample_designs(
            schema=schema,
            scenario=scen,
            n_samples=n_samp_r,
            allowed_origins=allowed,
            excluded_skus=excl,
            rotate_tie_policies=True,
            seed=seed_base + 500 + r_idx * 31,
            design_prefix=f"tier_l_{r_name}",
        )
        ev_r = evaluate_designs_tier_l(schema, designs_r, scen, workers=workers)
        df_r = extract_tier_l_cegis_rows(
            schema, mission_bounds, designs_r, ev_r, scen, source_corner=f"tier_l_{r_name}"
        )
        collected.append(df_r)

    return pd.concat([d for d in collected if not d.empty], ignore_index=True)


def build_balanced_val_dataset(
    schema: ProblemSchema,
    dev_corpus_df: pd.DataFrame,
    mission_bounds: dict[str, tuple[float, float]],
    catalog_table: CatalogFeatureTable,
    base_sampler: StageCSampler,
    regimes: dict[str, tuple[dict[str, float], set[str] | None, set[str] | None]],
    workers: int,
    seed: int = 7777,
) -> Stage0FlowDataset:
    """Build a strictly Dev-only validation set combining Stage 0 val rows (t_amb>0) + held-out Dev cold-soak/OOD rows."""
    val_only = dev_corpus_df[(dev_corpus_df["split"] == "val") & (dev_corpus_df["c_mission_t_amb_c"] > 0.0)].copy()
    assert "test" not in set(dev_corpus_df["split"].unique()), "Zero-leakage violation: test split present!"

    pos_val = val_only[val_only["y_feasible"] == 1]
    neg_val = val_only[val_only["y_feasible"] == 0]
    val_sub = pd.concat(
        [
            pos_val.sample(n=min(55, len(pos_val)), random_state=seed),
            neg_val.sample(n=min(55, len(neg_val)), random_state=seed + 1),
        ],
        ignore_index=True,
    )
    val_sub["source_corner"] = "stage0_val"

    # Held-out Dev cold-soak & Dev-OOD validation rows (distinct seed from training)
    arc10_scen, arc_allowed, arc_excl = regimes["dev_arctic_coldsoak_10c"]
    hot_scen, hot_allowed, hot_excl = regimes["dev_hot_high_gust"]
    ndaa_scen, ndaa_allowed, ndaa_excl = regimes["dev_ndaa_allied"]

    d_arc, _ = base_sampler.sample_designs(
        schema=schema,
        scenario=arc10_scen,
        n_samples=320,
        allowed_origins=arc_allowed,
        excluded_skus=arc_excl,
        rotate_tie_policies=True,
        seed=seed + 100,
        design_prefix="val_arc",
    )
    ev_arc = evaluate_designs_tier_l(schema, d_arc, arc10_scen, workers=workers)
    df_arc = extract_tier_l_cegis_rows(
        schema, mission_bounds, d_arc, ev_arc, arc10_scen, source_corner="val_arctic_10c"
    )
    arc_p = df_arc[df_arc["y_feasible"] == 1].head(50)
    arc_n = df_arc[df_arc["y_feasible"] == 0].head(50)

    d_hot, _ = base_sampler.sample_designs(
        schema=schema,
        scenario=hot_scen,
        n_samples=200,
        allowed_origins=hot_allowed,
        excluded_skus=hot_excl,
        rotate_tie_policies=True,
        seed=seed + 200,
        design_prefix="val_hot",
    )
    ev_hot = evaluate_designs_tier_l(schema, d_hot, hot_scen, workers=workers)
    df_hot = extract_tier_l_cegis_rows(
        schema, mission_bounds, d_hot, ev_hot, hot_scen, source_corner="val_hot_gust"
    )
    hot_p = df_hot[df_hot["y_feasible"] == 1].head(45)
    hot_n = df_hot[df_hot["y_feasible"] == 0].head(45)

    d_ndaa, _ = base_sampler.sample_designs(
        schema=schema,
        scenario=ndaa_scen,
        n_samples=120,
        allowed_origins=ndaa_allowed,
        excluded_skus=ndaa_excl,
        rotate_tie_policies=True,
        seed=seed + 300,
        design_prefix="val_ndaa",
    )
    ev_ndaa = evaluate_designs_tier_l(schema, d_ndaa, ndaa_scen, workers=workers)
    df_ndaa = extract_tier_l_cegis_rows(
        schema, mission_bounds, d_ndaa, ev_ndaa, ndaa_scen, source_corner="val_ndaa"
    )
    ndaa_p = df_ndaa[df_ndaa["y_feasible"] == 1].head(30)
    ndaa_n = df_ndaa[df_ndaa["y_feasible"] == 0].head(30)

    keep_cols = (
        ["design_id", "y_feasible", "m_safe", "tier_l_status", "source_corner"]
        + [f"x_norm_{v.name}" for v in schema.variables]
        + [f"c_mission_{k}" for k in sorted(mission_bounds.keys())]
        + [f"sku_{cat}" for cat in schema.catalog_categories()]
    )
    merged = pd.concat(
        [
            val_sub[keep_cols],
            arc_p[keep_cols],
            arc_n[keep_cols],
            hot_p[keep_cols],
            hot_n[keep_cols],
            ndaa_p[keep_cols],
            ndaa_n[keep_cols],
        ],
        ignore_index=True,
    )
    return Stage0FlowDataset(
        df=merged,
        schema=schema,
        mission_bounds=mission_bounds,
        catalog_table=catalog_table,
        split=None,
    )


def evaluate_all_dev_regimes(
    schema: ProblemSchema,
    sampler: StageCSampler,
    regimes: dict[str, tuple[dict[str, float], set[str] | None, set[str] | None]],
    n_samples: int = 50,
    workers: int = 4,
    seed_base: int = 900,
    w: float | None = None,
    alpha: float | None = None,
    m_target: float | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate zero-shot Tier-L pass rate, compat rate, median m_safe, and HV across 5 Dev regimes."""
    out: dict[str, dict[str, Any]] = {}
    for idx, (r_name, (scen, allowed, excl)) in enumerate(regimes.items()):
        designs, tel = sampler.sample_designs(
            schema=schema,
            scenario=scen,
            n_samples=n_samples,
            allowed_origins=allowed,
            excluded_skus=excl,
            rotate_tie_policies=True,
            w=w,
            alpha=alpha,
            m_target=m_target,
            seed=seed_base + idx,
            design_prefix=f"eval_{r_name}",
        )
        ev = evaluate_designs_tier_l(schema, designs, scen, workers=workers)
        summary = summarize_regime_eval(schema, designs, ev, tel)
        m_safes = [
            float(r["m_safe"])
            for r in ev
            if r["status"] != SolverStatus.UNRESOLVED_NUMERICAL.value and np.isfinite(r["m_safe"])
        ]
        out[r_name] = {
            "n_samples": int(summary["n_samples"]),
            "tier_l_pass_count": int(summary["tier_l_feasible_count"]),
            "tier_l_pass_rate": float(summary["tier_l_feasibility_rate"]),
            "compat_ok_rate": float(summary["compat_ok_rate"]),
            "median_m_safe": float(np.median(m_safes)) if m_safes else float("nan"),
            "hypervolume_raw": float(summary["hypervolume_raw"]),
            "worst_constraints": dict(summary["failure_breakdown"]["worst_constraint_counts"]),
        }
    return out


def _select_diverse_top_candidates(
    designs: Sequence[DesignIR],
    eval_rows: Sequence[dict[str, Any]],
    k: int = 24,
) -> list[DesignIR]:
    """Select up to k diverse feasible or near-feasible designs (deduped by snap_key)."""
    scored: list[tuple[float, DesignIR]] = []
    for ir, ev in zip(designs, eval_rows):
        if ev["status"] == SolverStatus.UNRESOLVED_NUMERICAL.value:
            continue
        m_safe = float(ev.get("m_safe", -10.0))
        if not np.isfinite(m_safe):
            continue
        compat_bonus = 1.0 if ev.get("compat_ok", True) else -2.0
        scored.append((compat_bonus + m_safe, ir))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    selected: list[DesignIR] = []
    seen_keys: set[str] = set()
    seen_boms: Counter[tuple[tuple[str, str], ...]] = Counter()
    for _, ir in scored:
        sk = design_snap_key(ir)
        bom = tuple(sorted(ir.selected_skus.items()))
        if sk in seen_keys or seen_boms[bom] >= 2:
            continue
        seen_keys.add(sk)
        seen_boms[bom] += 1
        selected.append(ir)
        if len(selected) >= k:
            break
    return selected


def run_dev_cfg_check(
    schema: ProblemSchema,
    sampler: StageCSampler,
    regimes: dict[str, tuple[dict[str, float], set[str] | None, set[str] | None]],
    workers: int = 4,
    n_samples: int = 30,
    seed_base: int = 1200,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Val-only CFG grid check over w in {1.5, 2.0}, alpha in {0.5, 0.6}, m_target in {0.15, 0.30}."""
    rows: list[dict[str, Any]] = []
    for w_val in (1.5, 2.0):
        for a_val in (0.5, 0.6):
            for m_val in (0.15, 0.30):
                res = evaluate_all_dev_regimes(
                    schema=schema,
                    sampler=sampler,
                    regimes=regimes,
                    n_samples=n_samples,
                    workers=workers,
                    seed_base=seed_base,
                    w=w_val,
                    alpha=a_val,
                    m_target=m_val,
                )
                rates = {k: v["tier_l_pass_rate"] for k, v in res.items()}
                gates_ok = all(rates[k] >= DEV_REGIME_GATES[k] for k in DEV_REGIME_GATES)
                mean_pass = float(np.mean(list(rates.values())))
                arc_pass = float(rates["dev_arctic_coldsoak_10c"])
                min_margin = float(min(rates[k] - DEV_REGIME_GATES[k] for k in DEV_REGIME_GATES))
                mean_hv_norm = float(np.mean([v["hypervolume_raw"] / HV_NORM_SCALE for v in res.values()]))
                score = (
                    (1.0 if gates_ok else 0.0)
                    + 0.55 * mean_pass
                    + 0.25 * arc_pass
                    + 0.20 * min_margin
                    + 0.10 * mean_hv_norm
                )
                rows.append(
                    {
                        "w": w_val,
                        "alpha": a_val,
                        "m_target": m_val,
                        "gates_ok": gates_ok,
                        "mean_pass_rate": mean_pass,
                        "arctic_pass_rate": arc_pass,
                        "mean_hv_norm": mean_hv_norm,
                        "score": score,
                        "regime_pass_rates": rates,
                    }
                )
    rows.sort(key=lambda r: r["score"], reverse=True)
    return dict(rows[0]), rows


def render_cegis_retrain_plot(metrics: dict[str, Any], out_png: Path) -> Path:
    """Render 2-panel Dev CEGIS retraining diagnostic plot (regime pass-rate lift + loss curves)."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#94A3B8",
            "axes.linewidth": 0.9,
        }
    )

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=200, constrained_layout=True)

    regime_order = [
        ("dev_nominal_full", "Nominal\nFull"),
        ("dev_ndaa_allied", "NDAA\nAllied"),
        ("dev_interior_hole", "Interior\nHole"),
        ("dev_arctic_coldsoak_10c", "Arctic -10C\nColdSoak"),
        ("dev_hot_high_gust", "Hot 35C\nHigh Gust"),
    ]
    eval_cmp = metrics["eval_comparison"]
    x = np.arange(len(regime_order))
    width = 0.25

    stages = [
        ("pre_cegis", "Pre-CEGIS (Stage C v3.2)", "#64748B", -width),
        ("round_1", "Round 1 CEGIS", "#3B82F6", 0.0),
        ("post_cegis", "Post-CEGIS (Locked)", "#10B981", width),
    ]
    for stage_key, lbl, color, dx in stages:
        vals = [100.0 * eval_cmp[stage_key][rk]["tier_l_pass_rate"] for rk, _ in regime_order]
        bars = ax_a.bar(x + dx, vals, width=width, color=color, edgecolor="#0F172A", linewidth=0.6, label=lbl)
        for b in bars:
            h = b.get_height()
            ax_a.text(
                b.get_x() + b.get_width() / 2.0,
                h + 1.4,
                f"{h:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color="#0F172A",
            )

    for idx_r, (rk, _) in enumerate(regime_order):
        gate_pct = 100.0 * DEV_REGIME_GATES[rk]
        ax_a.plot([idx_r - 0.39, idx_r + 0.39], [gate_pct, gate_pct], color="#DC2626", ls="--", lw=1.4)
    ax_a.plot([], [], color="#DC2626", ls="--", lw=1.4, label="Dev Gate Floor")

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([lbl for _, lbl in regime_order], fontsize=9)
    ax_a.set_ylim(0, 112)
    ax_a.set_ylabel("Zero-Shot Tier-L Pass Rate (%)", fontsize=9.5, fontweight="bold")
    ax_a.set_title("A. Dev-OOD Zero-Shot Feasibility: Pre-CEGIS vs Round 1 vs Post-CEGIS (n=50)", fontsize=10.5, fontweight="bold")
    ax_a.grid(axis="y", color="#E2E8F0", lw=0.7)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    # Panel B: Concatenated Round 1 & Round 2 training/val CFM MSE curves
    r1 = metrics["rounds"][0]
    r2 = metrics["rounds"][1]
    t1 = r1["finetune_history"]["train_loss"]
    v1 = r1["finetune_history"]["val_loss"]
    t2 = r2["finetune_history"]["train_loss"]
    v2 = r2["finetune_history"]["val_loss"]

    ep1 = np.arange(1, len(t1) + 1)
    ep2 = np.arange(len(t1) + 1, len(t1) + len(t2) + 1)

    ax_b.plot(ep1, t1, color="#2563EB", lw=1.8, label="R1 Train CFM MSE")
    ax_b.plot(ep1, v1, color="#059669", lw=1.8, ls="--", label="R1 Balanced Val MSE")
    ax_b.plot(ep2, t2, color="#7C3AED", lw=1.8, label="R2 Train CFM MSE")
    ax_b.plot(ep2, v2, color="#D97706", lw=1.8, ls="--", label="R2 Balanced Val MSE")
    ax_b.axvline(len(t1) + 0.5, color="#94A3B8", ls=":", lw=1.4)

    be1 = int(r1["finetune_history"]["best_epoch"])
    bv1 = float(r1["finetune_history"]["best_val_loss"])
    be2 = len(t1) + int(r2["finetune_history"]["best_epoch"])
    bv2 = float(r2["finetune_history"]["best_val_loss"])
    ax_b.scatter([be1, be2], [bv1, bv2], color="#DC2626", zorder=6, s=45, label="Selected Best EMA")

    ax_b.set_xlabel("Cumulative Fine-Tune Epoch (R1 | R2)", fontsize=9.5, fontweight="bold")
    ax_b.set_ylabel("CFM Velocity MSE", fontsize=9.5, fontweight="bold")
    ax_b.set_title("B. 2-Round CEGIS Replay & Balanced Validation Convergence", fontsize=10.5, fontweight="bold")
    ax_b.grid(True, color="#E2E8F0", lw=0.7)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    cfg = metrics["cfg_params_locked"]
    arc_pre = 100.0 * eval_cmp["pre_cegis"]["dev_arctic_coldsoak_10c"]["tier_l_pass_rate"]
    arc_post = 100.0 * eval_cmp["post_cegis"]["dev_arctic_coldsoak_10c"]["tier_l_pass_rate"]
    fig.suptitle(
        f"VeriAero-CEGIS v3.2 — Milestone M2 Dev CEGIS Retraining "
        f"(Arctic -10C: {arc_pre:.0f}% -> {arc_post:.0f}% | CFG: w={cfg['w']}, α={cfg['alpha']}, m*={cfg['m_target']})",
        fontsize=12.0,
        fontweight="bold",
        color="#0F172A",
    )
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    return out_png


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 2-Round Dev CEGIS Retraining (Milestone M2).")
    parser.add_argument("--ckpt", type=Path, default=REPO_ROOT / "outputs" / "stage_c" / "stage_c_v32.pt")
    parser.add_argument("--out-ckpt", type=Path, default=REPO_ROOT / "outputs" / "stage_c" / "stage_c_v32_cegis.pt")
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "data" / "stage_b" / "cegis_retrain_metrics.json")
    parser.add_argument("--out-png", type=Path, default=REPO_ROOT / "outputs" / "diagnostics" / "cegis_retrain_curve.png")
    parser.add_argument("--corpus", type=Path, default=REPO_ROOT / "outputs" / "stage0" / "stage0_corpus.parquet")
    parser.add_argument("--anchors", type=Path, default=REPO_ROOT / "outputs" / "stage0" / "stage0_tier_h1_anchors.parquet")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--xfoil-workers", type=int, default=2)
    parser.add_argument("--r1-budget", type=int, default=80)
    parser.add_argument("--r2-budget", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_all = time.perf_counter()
    schema = ProblemSchema.from_json_file(REPO_ROOT / "configs" / "uav25kg_schema.json")
    tier_l = TierLUAVOracle(schema=schema)
    tier_h1 = TierH1UAVOracle(schema=schema, xfoil_workers=args.xfoil_workers)
    h1_factory = partial(_make_h1_oracle, schema=schema, xfoil_workers=args.xfoil_workers)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_sampler = StageCSampler.from_checkpoint(args.ckpt, device=device)
    mission_bounds = base_sampler.mission_bounds
    train_table = CatalogFeatureTable.from_schema(schema, stats=base_sampler.catalog_stats)

    # Zero-leakage load: strictly split in {"train", "val"}
    full_corpus = pd.read_parquet(args.corpus)
    dev_corpus = full_corpus[full_corpus["split"].isin(["train", "val"])].copy()
    del full_corpus

    anchor_h1_x = _load_resolved_train_h1_anchors(schema, dev_corpus, args.anchors)
    # Exclude preheated (cold_soak_takeoff=0) t_amb <= 0C rows from Stage 0 replay so they do not
    # contradict live cold_soak_takeoff=1.0 labels in the cold-soak manifold, while keeping
    # nominal/warm/hot Stage 0 coverage intact.
    train_replay_df = dev_corpus[
        (dev_corpus["split"] == "train") & (dev_corpus["c_mission_t_amb_c"] > 0.0)
    ].copy()
    train_replay_ds = Stage0FlowDataset(
        df=train_replay_df,
        schema=schema,
        mission_bounds=mission_bounds,
        catalog_table=train_table,
        split=None,
    )

    regimes = build_dev_regimes(schema)
    corners = build_dev_corners(schema)
    balanced_val_ds = build_balanced_val_dataset(
        schema=schema,
        dev_corpus_df=dev_corpus,
        mission_bounds=mission_bounds,
        catalog_table=train_table,
        base_sampler=base_sampler,
        regimes=regimes,
        workers=args.workers,
        seed=args.seed + 7700,
    )

    provenance = HostProvenance.capture(worker_count=args.workers)
    print(
        f"[M2 CEGIS] host={provenance.host_id} | device={device} | train_replay={len(train_replay_ds)} "
        f"| balanced_val={len(balanced_val_ds)} | anchors={0 if anchor_h1_x is None else len(anchor_h1_x)}",
        flush=True,
    )

    # 1. Pre-CEGIS Evaluation across the 5 Dev regimes
    pre_eval = evaluate_all_dev_regimes(
        schema=schema,
        sampler=base_sampler,
        regimes=regimes,
        n_samples=50,
        workers=args.workers,
        seed_base=900,
    )
    for r_name, s in pre_eval.items():
        print(
            f"  [Pre-CEGIS] {r_name:24s} | pass={s['tier_l_pass_count']:2d}/50 ({100*s['tier_l_pass_rate']:5.1f}%) "
            f"| compat={100*s['compat_ok_rate']:5.1f}% | hv={s['hypervolume_raw']:8.1f}",
            flush=True,
        )

    arc10_scen, arc_allowed, arc_excl = regimes["dev_arctic_coldsoak_10c"]
    falsifier = AdversarialCornerFalsifier(
        schema=schema,
        tier_l_oracle=tier_l,
        tier_h1_oracle=tier_h1,
        mission_bounds=mission_bounds,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        r1_ckpt = Path(tmpdir) / "stage_c_r1.pt"

        # 2. Round 1 Harvest
        print("\n=== Round 1 Harvest & Fine-Tune ===", flush=True)
        r1_stage_b = StageBOptimizer(
            schema=schema,
            tier_l_oracle=tier_l,
            tier_h1_oracle=tier_h1,
            config=StageBConfig(
                total_h1_budget=args.r1_budget,
                n_init_h1=16,
                batch_size=4,
                n_trust_regions=4,
                acqf="cts",
                n_stage_c_seeds=120,
                seed=args.seed + 101,
                workers=args.workers,
                allowed_origins=arc_allowed,
                excluded_skus=arc_excl,
                anchor_h1_x_norm=anchor_h1_x,
            ),
            stage_c_sampler=base_sampler,
            h1_oracle_factory=h1_factory,
        ).optimize(scenario=arc10_scen)
        print(
            f"  [R1 Stage B Arctic -10C] feas={r1_stage_b.feasible_count}/{r1_stage_b.ledger_h1.total_calls()} "
            f"| unres={r1_stage_b.unresolved_count} | HV={r1_stage_b.hypervolume:,.1f} | wall={r1_stage_b.wall_s:.1f}s",
            flush=True,
        )

        # Sample n=150 across Dev corners -> pass top 24 diverse + top 16 Stage B winners (40 designs) to Falsifier
        corner_cands: list[DesignIR] = []
        corner_evals: list[dict[str, Any]] = []
        corner_specs_for_cands = [
            ("arctic_cold_soak", arc10_scen, {"ALLIED"}, None, 50),
            ("hot_high_gust", regimes["dev_hot_high_gust"][0], {"ALLIED"}, None, 40),
            ("nominal", regimes["dev_nominal_full"][0], None, None, 30),
            ("heavy_payload", {**schema.scenario_defaults, "payload_kg": 4.5, "mtow_limit_kg": 25.0, "gust_u_de_mps": 12.0}, None, None, 30),
        ]
        for c_idx, (c_tag, c_scen, c_org, c_excl, n_c) in enumerate(corner_specs_for_cands):
            d_c, _ = base_sampler.sample_designs(
                schema=schema,
                scenario=c_scen,
                n_samples=n_c,
                allowed_origins=c_org,
                excluded_skus=c_excl,
                m_target=0.15 if c_idx % 2 == 0 else 0.30,
                rotate_tie_policies=True,
                seed=args.seed + 300 + c_idx * 19,
                design_prefix=f"r1_cand_{c_tag}",
            )
            ev_c = evaluate_designs_tier_l(schema, d_c, c_scen, workers=args.workers)
            corner_cands.extend(d_c)
            corner_evals.extend(ev_c)

        top24_cands = _select_diverse_top_candidates(corner_cands, corner_evals, k=24)
        top16_winners: list[DesignIR] = []
        seen_w: set[str] = {design_snap_key(d) for d in top24_cands}
        for ir in list(r1_stage_b.pareto_designs) + r1_stage_b.all_feasible_designs():
            sk = design_snap_key(ir)
            if sk not in seen_w:
                seen_w.add(sk)
                top16_winners.append(ir)
            if len(top16_winners) >= 16:
                break
        fals_designs_r1 = (top24_cands + top16_winners)[:40]
        r1_fals = falsifier.falsify(
            designs=fals_designs_r1,
            base_scenario=schema.scenario_defaults,
            corners=corners,
            max_h1_checks_per_design=1,
        )
        print(
            f"  [R1 Falsifier] tested={len(fals_designs_r1)} | survived={r1_fals.survived_count} "
            f"| falsified={r1_fals.falsified_count} | unresolved={r1_fals.unresolved_count}",
            flush=True,
        )

        df_r1_fals = r1_fals.to_cegis_dataframe(schema, mission_bounds)
        df_r1_arch = _build_stage_b_replay_rows(schema, mission_bounds, [(arc10_scen, r1_stage_b.archive)])
        df_r1_tier_l = harvest_stratified_tier_l_rows(
            schema=schema,
            sampler=base_sampler,
            tier_l=tier_l,
            regimes=regimes,
            seed_base=args.seed + 1000,
            workers=args.workers,
            arctic_seed_designs=r1_stage_b.all_feasible_designs(),
            min_arctic_pos_target=75,
        )
        r1_df = balance_cegis_dataframe(
            [df_r1_fals, df_r1_arch, df_r1_tier_l],
            target_total=340,
            min_arctic_pos=65,
            min_arctic_neg=65,
            seed=args.seed + 11,
        )
        r1_arc_pos = int(((r1_df["c_mission_t_amb_c"] <= -5.0) & (r1_df["y_feasible"] == 1)).sum())
        r1_arc_neg = int(((r1_df["c_mission_t_amb_c"] <= -5.0) & (r1_df["y_feasible"] == 0)).sum())
        print(
            f"  [R1 Balanced Dataset] rows={len(r1_df)} (pos={int((r1_df['y_feasible']==1).sum())}, "
            f"neg={int((r1_df['y_feasible']==0).sum())}) | arctic_pos={r1_arc_pos} | arctic_neg={r1_arc_neg}",
            flush=True,
        )

        # Round 1 Fine-Tune (ema_decay=0.985 preserves compat while lifting cold-soak manifold)
        r1_epochs = max(args.epochs, 20)
        m_r1, _ = StageCCFMModel.load_checkpoint(args.ckpt, map_location=device)
        trainer_r1 = StageCTrainer(
            model=m_r1,
            catalog_table=train_table,
            config=StageCTrainConfig(
                cegis_epochs=r1_epochs,
                cegis_lr=1.5e-4,
                batch_size=256,
                ema_decay=0.985,
                seed=args.seed,
            ),
            device=device,
        )
        r1_hist = trainer_r1.finetune_cegis(
            new_data=r1_df,
            replay_dataset=train_replay_ds,
            val_dataset=balanced_val_ds,
            epochs=r1_epochs,
            lr=1.5e-4,
            batch_size=256,
            samples_per_epoch=4096,
            checkpoint_path=r1_ckpt,
            seed_offset=5000,
        )
        print(
            f"  [R1 Fine-Tune] best_epoch={r1_hist['best_epoch']}/{r1_epochs} | "
            f"best_val_loss={r1_hist['best_val_loss']:.5f} | wall={r1_hist['wall_time_s']:.1f}s",
            flush=True,
        )

        r1_sampler = StageCSampler.from_checkpoint(r1_ckpt, device=device)
        r1_eval = evaluate_all_dev_regimes(
            schema=schema,
            sampler=r1_sampler,
            regimes=regimes,
            n_samples=50,
            workers=args.workers,
            seed_base=900,
        )
        for r_name, s in r1_eval.items():
            print(
                f"  [Round 1 Eval] {r_name:24s} | pass={s['tier_l_pass_count']:2d}/50 ({100*s['tier_l_pass_rate']:5.1f}%) "
                f"| compat={100*s['compat_ok_rate']:5.1f}% | hv={s['hypervolume_raw']:8.1f}",
                flush=True,
            )

        # 3. Round 2 Harvest & Fine-Tune
        print("\n=== Round 2 Harvest & Fine-Tune ===", flush=True)
        r2_stage_b = StageBOptimizer(
            schema=schema,
            tier_l_oracle=tier_l,
            tier_h1_oracle=tier_h1,
            config=StageBConfig(
                total_h1_budget=args.r2_budget,
                n_init_h1=12,
                batch_size=4,
                n_trust_regions=4,
                acqf="cts",
                n_stage_c_seeds=120,
                seed=args.seed + 202,
                workers=args.workers,
                allowed_origins=arc_allowed,
                excluded_skus=arc_excl,
                anchor_h1_x_norm=anchor_h1_x,
            ),
            stage_c_sampler=r1_sampler,
            h1_oracle_factory=h1_factory,
        ).optimize(scenario=arc10_scen)
        print(
            f"  [R2 Stage B Polish] feas={r2_stage_b.feasible_count}/{r2_stage_b.ledger_h1.total_calls()} "
            f"| unres={r2_stage_b.unresolved_count} | HV={r2_stage_b.hypervolume:,.1f} | wall={r2_stage_b.wall_s:.1f}s",
            flush=True,
        )

        r2_cands: list[DesignIR] = []
        r2_evals: list[dict[str, Any]] = []
        for r_idx, (r_name, (r_scen, r_org, r_excl)) in enumerate(regimes.items()):
            d_r, _ = r1_sampler.sample_designs(
                schema=schema,
                scenario=r_scen,
                n_samples=30,
                allowed_origins=r_org,
                excluded_skus=r_excl,
                rotate_tie_policies=True,
                seed=args.seed + 2200 + r_idx * 13,
                design_prefix=f"r2_cand_{r_name}",
            )
            ev_r = evaluate_designs_tier_l(schema, d_r, r_scen, workers=args.workers)
            r2_cands.extend(d_r)
            r2_evals.extend(ev_r)

        top24_r2 = _select_diverse_top_candidates(r2_cands, r2_evals, k=24)
        r2_fals = falsifier.falsify(
            designs=top24_r2,
            base_scenario=schema.scenario_defaults,
            corners=corners,
            max_h1_checks_per_design=1,
        )
        print(
            f"  [R2 Falsifier] tested={len(top24_r2)} | survived={r2_fals.survived_count} "
            f"| falsified={r2_fals.falsified_count} | unresolved={r2_fals.unresolved_count}",
            flush=True,
        )

        df_r2_fals = r2_fals.to_cegis_dataframe(schema, mission_bounds)
        df_r2_arch = _build_stage_b_replay_rows(schema, mission_bounds, [(arc10_scen, r2_stage_b.archive)])
        df_r2_tier_l = harvest_stratified_tier_l_rows(
            schema=schema,
            sampler=r1_sampler,
            tier_l=tier_l,
            regimes=regimes,
            seed_base=args.seed + 3000,
            workers=args.workers,
            arctic_seed_designs=r2_stage_b.all_feasible_designs(),
            min_arctic_pos_target=80,
        )
        r2_df = balance_cegis_dataframe(
            [df_r2_fals, df_r2_arch, df_r2_tier_l],
            target_total=350,
            min_arctic_pos=65,
            min_arctic_neg=65,
            seed=args.seed + 22,
        )
        r2_arc_pos = int(((r2_df["c_mission_t_amb_c"] <= -5.0) & (r2_df["y_feasible"] == 1)).sum())
        r2_arc_neg = int(((r2_df["c_mission_t_amb_c"] <= -5.0) & (r2_df["y_feasible"] == 0)).sum())
        print(
            f"  [R2 Balanced Dataset] rows={len(r2_df)} (pos={int((r2_df['y_feasible']==1).sum())}, "
            f"neg={int((r2_df['y_feasible']==0).sum())}) | arctic_pos={r2_arc_pos} | arctic_neg={r2_arc_neg}",
            flush=True,
        )

        r2_epochs = max(args.epochs, 24)
        m_r2, _ = StageCCFMModel.load_checkpoint(r1_ckpt, map_location=device)
        trainer_r2 = StageCTrainer(
            model=m_r2,
            catalog_table=train_table,
            config=StageCTrainConfig(
                cegis_epochs=r2_epochs,
                cegis_lr=1.0e-4,
                batch_size=256,
                ema_decay=0.982,
                seed=args.seed + 1,
            ),
            device=device,
        )
        r2_hist = trainer_r2.finetune_cegis(
            new_data=r2_df,
            replay_dataset=train_replay_ds,
            val_dataset=balanced_val_ds,
            epochs=r2_epochs,
            lr=1.0e-4,
            batch_size=256,
            samples_per_epoch=6144,
            checkpoint_path=args.out_ckpt,
            seed_offset=6000,
        )
        print(
            f"  [R2 Fine-Tune] best_epoch={r2_hist['best_epoch']}/{r2_epochs} | "
            f"best_val_loss={r2_hist['best_val_loss']:.5f} | wall={r2_hist['wall_time_s']:.1f}s",
            flush=True,
        )

    # 4. Val-only CFG params check + final checkpoint re-save
    r2_sampler = StageCSampler.from_checkpoint(args.out_ckpt, device=device)
    cfg_winner, cfg_sweep_rows = run_dev_cfg_check(
        schema=schema,
        sampler=r2_sampler,
        regimes=regimes,
        workers=args.workers,
        n_samples=50,
        seed_base=1200,
    )
    cfg_params_locked = {
        "w": float(cfg_winner["w"]),
        "alpha": float(cfg_winner["alpha"]),
        "m_target": float(cfg_winner["m_target"]),
        "cfg_t_min": 0.2,
        "cfg_t_max": 0.8,
        "steps": 25,
        "clamp_margin_coeff": 3.5,
        "unbiased_ints": True,
    }
    print(
        f"\n[Val-Only CFG Lock] w={cfg_params_locked['w']}, alpha={cfg_params_locked['alpha']}, "
        f"m_target={cfg_params_locked['m_target']} | gates_ok={cfg_winner['gates_ok']} "
        f"| mean_pass={100*cfg_winner['mean_pass_rate']:.1f}% | arctic={100*cfg_winner['arctic_pass_rate']:.1f}%",
        flush=True,
    )

    final_model, _ = StageCCFMModel.load_checkpoint(args.out_ckpt, map_location=device)
    final_model.save_checkpoint(
        args.out_ckpt,
        metadata={
            "cfg_params": cfg_params_locked,
            "val_cfg_sweep": cfg_sweep_rows,
            "cegis_retrain_summary": {
                "base_checkpoint": str(args.ckpt),
                "rounds": 2,
                "r1_best_epoch": int(r1_hist["best_epoch"]),
                "r2_best_epoch": int(r2_hist["best_epoch"]),
            },
        },
    )
    final_sha256 = sha256_file(args.out_ckpt)

    # 5. Post-CEGIS Evaluation using locked checkpoint
    post_sampler = StageCSampler.from_checkpoint(args.out_ckpt, device=device)
    post_eval = evaluate_all_dev_regimes(
        schema=schema,
        sampler=post_sampler,
        regimes=regimes,
        n_samples=50,
        workers=args.workers,
        seed_base=900,
    )
    print("\n=== Post-CEGIS Locked Evaluation (n=50 per Dev regime) ===", flush=True)
    for r_name, s in post_eval.items():
        gate = DEV_REGIME_GATES[r_name]
        status_tag = "PASS" if s["tier_l_pass_rate"] >= gate else "FAIL"
        print(
            f"  [{status_tag}] {r_name:24s} | pass={s['tier_l_pass_count']:2d}/50 ({100*s['tier_l_pass_rate']:5.1f}%, gate>={100*gate:.0f}%) "
            f"| compat={100*s['compat_ok_rate']:5.1f}% | hv={s['hypervolume_raw']:8.1f}",
            flush=True,
        )

    metrics = {
        "schema_version": "1.0.0",
        "host_provenance": HostProvenance.capture(worker_count=args.workers).model_dump(),
        "base_checkpoint": "outputs/stage_c/stage_c_v32.pt",
        "final_checkpoint": "outputs/stage_c/stage_c_v32_cegis.pt",
        "final_checkpoint_sha256": final_sha256,
        "rounds": [
            {
                "round_idx": 1,
                "n_cegis_rows": int(len(r1_df)),
                "n_pos_rows": int((r1_df["y_feasible"] == 1).sum()),
                "n_neg_rows": int((r1_df["y_feasible"] == 0).sum()),
                "arctic_pos_rows": r1_arc_pos,
                "arctic_neg_rows": r1_arc_neg,
                "falsifier_summary": {
                    "tested": int(len(fals_designs_r1)),
                    "survived": int(r1_fals.survived_count),
                    "falsified": int(r1_fals.falsified_count),
                    "unresolved": int(r1_fals.unresolved_count),
                },
                "finetune_history": {
                    "best_epoch": int(r1_hist["best_epoch"]),
                    "best_val_loss": float(r1_hist["best_val_loss"]),
                    "final_train_loss": float(r1_hist["final_train_loss"]),
                    "wall_time_s": float(r1_hist["wall_time_s"]),
                    "train_loss": [float(x) for x in r1_hist["train_loss"]],
                    "val_loss": [float(x) for x in r1_hist["val_loss"]],
                },
            },
            {
                "round_idx": 2,
                "n_cegis_rows": int(len(r2_df)),
                "n_pos_rows": int((r2_df["y_feasible"] == 1).sum()),
                "n_neg_rows": int((r2_df["y_feasible"] == 0).sum()),
                "arctic_pos_rows": r2_arc_pos,
                "arctic_neg_rows": r2_arc_neg,
                "falsifier_summary": {
                    "tested": int(len(top24_r2)),
                    "survived": int(r2_fals.survived_count),
                    "falsified": int(r2_fals.falsified_count),
                    "unresolved": int(r2_fals.unresolved_count),
                },
                "finetune_history": {
                    "best_epoch": int(r2_hist["best_epoch"]),
                    "best_val_loss": float(r2_hist["best_val_loss"]),
                    "final_train_loss": float(r2_hist["final_train_loss"]),
                    "wall_time_s": float(r2_hist["wall_time_s"]),
                    "train_loss": [float(x) for x in r2_hist["train_loss"]],
                    "val_loss": [float(x) for x in r2_hist["val_loss"]],
                },
            },
        ],
        "eval_comparison": {
            "pre_cegis": pre_eval,
            "round_1": r1_eval,
            "post_cegis": post_eval,
        },
        "cfg_params_locked": cfg_params_locked,
        "val_cfg_sweep": cfg_sweep_rows,
        "total_wall_s": float(time.perf_counter() - t_all),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    render_cegis_retrain_plot(metrics, args.out_png)
    print(
        f"\n[DONE] Saved {args.out_ckpt} (sha256={final_sha256[:12]}...), "
        f"{args.out_json}, and {args.out_png} in {metrics['total_wall_s']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
