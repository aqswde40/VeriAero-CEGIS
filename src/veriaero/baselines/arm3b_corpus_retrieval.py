"""Arm 3b: Corpus Retrieval + Local Tier-H1 Polish (Train Split Only).

Retrieves nearest feasible designs in Stage 0 ``train`` split (never peeking
at ``val`` or ``test``) matching active origin constraints (respecting the
``has_integrated_esc`` origin exemption), snaps and screens them via Tier L, and
hands them as seed points to local Multi-TR ParEGO-TuRBO (without Stage C).
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from veriaero.contracts.schema import DesignIR, DisciplineOracle, ProblemSchema
from veriaero.stage_b.turbo import StageBConfig, StageBOptimizer, StageBResult


def retrieve_train_corpus_seeds(
    schema: ProblemSchema,
    corpus_df: pd.DataFrame,
    scenario: Mapping[str, float],
    mission_bounds: Mapping[str, tuple[float, float] | Sequence[float]],
    top_k: int = 32,
    allowed_origins: set[str] | None = None,
    excluded_skus: set[str] | None = None,
) -> list[DesignIR]:
    """Retrieve feasible ``train``-split corpus designs closest to ``scenario``."""
    work = corpus_df
    if "split" in work.columns:
        work = work[work["split"] == "train"]
    if "y_feasible" in work.columns:
        work = work[work["y_feasible"] == 1]

    if work.empty:
        return []

    cats = schema.catalog_categories()
    # Respect integrated-ESC exemption matching CompatibilityGraph
    if allowed_origins is not None or excluded_skus is not None:
        keep_mask = np.ones(len(work), dtype=bool)
        lift_col = "sku_lift_motor"
        lift_skus = work[lift_col].astype(str).tolist() if lift_col in work.columns else [""] * len(work)

        for cat in cats:
            col = f"sku_{cat}"
            if col not in work.columns:
                continue
            sids = work[col].astype(str).tolist()
            cat_ok = np.ones(len(work), dtype=bool)
            for idx, sid in enumerate(sids):
                if not sid:
                    continue
                if cat == "esc" and lift_skus[idx] in schema.catalog.items:
                    if schema.catalog.get(lift_skus[idx]).has_integrated_esc:
                        continue
                if excluded_skus and sid in excluded_skus:
                    cat_ok[idx] = False
                    continue
                if allowed_origins is not None and sid in schema.catalog.items:
                    if schema.catalog.get(sid).origin_tier not in allowed_origins:
                        cat_ok[idx] = False
            keep_mask &= cat_ok
        work = work[keep_mask]

    if work.empty:
        return []

    work = work.reset_index(drop=True)
    m_keys = sorted(mission_bounds.keys())
    c_cols = [f"c_mission_{k}" for k in m_keys if f"c_mission_{k}" in work.columns]
    if c_cols:
        mat = np.zeros((len(work), len(m_keys)), dtype=np.float64)
        target = np.zeros(len(m_keys), dtype=np.float64)
        for j, k in enumerate(m_keys):
            lo, hi = float(mission_bounds[k][0]), float(mission_bounds[k][1])
            span = max(hi - lo, 1e-9)
            col = f"c_mission_{k}"
            if col in work.columns:
                mat[:, j] = (work[col].to_numpy(dtype=np.float64) - lo) / span
            target[j] = (float(scenario.get(k, 0.5 * (lo + hi))) - lo) / span
        dists = np.linalg.norm(mat - target[None, :], axis=1)
        order = np.argsort(dists)[: max(1, min(int(top_k) * 2, len(work)))]
    else:
        order = np.arange(min(int(top_k) * 2, len(work)))

    var_cols = [f"x_norm_{v.name}" for v in schema.variables]
    seeds: list[DesignIR] = []
    seen_sids: set[str] = set()
    for row_idx in order:
        row = work.iloc[int(row_idx)]
        u_vec = np.array([float(row[c]) for c in var_cols], dtype=np.float64)
        raw_x = schema.denormalize(u_vec, unbiased_ints=False)
        overrides: dict[str, str] = {}
        for cat in cats:
            col = f"sku_{cat}"
            if col in row and str(row[col]) in schema.catalog.items:
                sid = str(row[col])
                sku_obj = schema.catalog.get(sid)
                origin_ok = allowed_origins is None or sku_obj.origin_tier in allowed_origins
                excl_ok = not (excluded_skus and sid in excluded_skus)
                if origin_ok and excl_ok:
                    overrides[cat] = sid
        ir = schema.snap_design(
            raw_x,
            design_id=f"arm3b_ret_{len(seeds):03d}",
            allowed_origins=allowed_origins,
            excluded_skus=excluded_skus,
            override_skus=overrides if overrides else None,
        )
        sig = f"{[round(x, 4) for x in ir.x_norm]}|{sorted(ir.selected_skus.items())}"
        if sig in seen_sids:
            continue
        seen_sids.add(sig)
        seeds.append(ir)
        if len(seeds) >= int(top_k):
            break
    return seeds


def run_arm3b_corpus_retrieval(
    schema: ProblemSchema,
    tier_l_oracle: DisciplineOracle,
    tier_h1_oracle: DisciplineOracle,
    corpus_df: pd.DataFrame | str | Path,
    mission_bounds: Mapping[str, tuple[float, float] | Sequence[float]],
    scenario: Mapping[str, float] | None = None,
    config: StageBConfig | None = None,
    n_retrieved_seeds: int = 32,
    h1_oracle_factory: Callable[[], DisciplineOracle] | None = None,
) -> StageBResult:
    """Execute Arm 3b: train-split nearest-mission retrieval + local Tier-H1 polish."""
    scen = dict(schema.scenario_defaults)
    if scenario:
        scen.update({k: float(v) for k, v in scenario.items()})

    df = (
        pd.read_parquet(corpus_df)
        if isinstance(corpus_df, (str, Path))
        else corpus_df
    )
    base_cfg = config or StageBConfig()
    seeds = retrieve_train_corpus_seeds(
        schema=schema,
        corpus_df=df,
        scenario=scen,
        mission_bounds=mission_bounds,
        top_k=int(n_retrieved_seeds),
        allowed_origins=base_cfg.allowed_origins,
        excluded_skus=base_cfg.excluded_skus,
    )
    polish_cfg = base_cfg.model_copy(update={"n_stage_c_seeds": 0})
    optimizer = StageBOptimizer(
        schema=schema,
        tier_l_oracle=tier_l_oracle,
        tier_h1_oracle=tier_h1_oracle,
        config=polish_cfg,
        stage_c_sampler=None,
        h1_oracle_factory=h1_oracle_factory,
    )
    res = optimizer.optimize(scenario=scen, extra_seeds=seeds)
    res.gp_diagnostics["arm3b_retrieved_seeds"] = len(seeds)
    return res
