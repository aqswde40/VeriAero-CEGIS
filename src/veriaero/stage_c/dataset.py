"""Domain-agnostic Stage 0 flow dataset, mission normalization, and balanced sampling.

Reads `stage0_corpus.parquet` and `stage0_manifest.json` dynamically via `ProblemSchema`,
without hardcoding variable names, indices, or catalog domain labels.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from veriaero.contracts.schema import ProblemSchema
from veriaero.contracts.types import SolverStatus
from veriaero.stage_c.catalog_encoder import CatalogFeatureTable


def normalize_mission_vector(
    scenario: Mapping[str, float] | None,
    mission_bounds: Mapping[str, tuple[float, float] | Sequence[float]],
    scenario_defaults: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Normalize a mission dict to `[-1, 1]^d_m` in sorted `mission_bounds` key order."""
    keys = sorted(mission_bounds.keys())
    out = np.zeros(len(keys), dtype=np.float32)
    scen = scenario or {}
    defaults = scenario_defaults or {}
    for i, key in enumerate(keys):
        lo_raw, hi_raw = mission_bounds[key]
        lo = float(lo_raw)
        hi = float(hi_raw)
        val_raw = scen.get(key)
        if val_raw is None:
            val_raw = defaults.get(key)
        if val_raw is None:
            val = 0.5 * (lo + hi)
        else:
            val = float(val_raw)
        span = hi - lo
        if span > 1e-12:
            out[i] = float(2.0 * (val - lo) / span - 1.0)
        else:
            out[i] = 0.0
    return out


def compute_balanced_sample_weights(
    y_feasible: np.ndarray,
    raw_m_safe: np.ndarray,
    near_boundary_low: float = -1.0,
    near_boundary_weight: float = 2.0,
) -> np.ndarray:
    """Compute per-row sampling weights: 50% feasible + 50% counterexamples, 2x on near-boundary."""
    n = len(y_feasible)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    y_bool = np.asarray(y_feasible, dtype=np.float32) >= 0.5
    n_pos = int(np.sum(y_bool))
    n_neg = n - n_pos

    weights = np.zeros(n, dtype=np.float64)
    if n_pos > 0 and n_neg > 0:
        weights[y_bool] = 0.5 / float(n_pos)
        near_mask = (~y_bool) & (raw_m_safe >= near_boundary_low) & (raw_m_safe <= 0.0)
        neg_raw = np.where(near_mask, float(near_boundary_weight), 1.0)
        neg_sum = float(np.sum(neg_raw[~y_bool]))
        weights[~y_bool] = 0.5 * neg_raw[~y_bool] / max(neg_sum, 1e-12)
    elif n_pos > 0:
        weights[:] = 1.0 / float(n_pos)
    else:
        near_mask = (raw_m_safe >= near_boundary_low) & (raw_m_safe <= 0.0)
        neg_raw = np.where(near_mask, float(near_boundary_weight), 1.0)
        weights[:] = neg_raw / max(float(np.sum(neg_raw)), 1e-12)

    return weights


class Stage0FlowDataset(Dataset[tuple[torch.Tensor, ...]]):
    """In-memory tensor dataset for Stage C Conditional Flow Matching."""

    def __init__(
        self,
        df: pd.DataFrame,
        schema: ProblemSchema,
        mission_bounds: Mapping[str, tuple[float, float] | Sequence[float]],
        catalog_table: CatalogFeatureTable | None = None,
        split: str | None = None,
        near_boundary_weight: float = 2.0,
    ) -> None:
        self.schema = schema
        self.mission_bounds = {k: (float(v[0]), float(v[1])) for k, v in sorted(mission_bounds.items())}
        self.mission_keys = sorted(self.mission_bounds.keys())
        self.catalog_table = catalog_table or CatalogFeatureTable.from_schema(schema)
        self.split = split

        work_df = df
        if split is not None and "split" in work_df.columns:
            work_df = work_df[work_df["split"] == split]

        if "tier_l_status" in work_df.columns:
            work_df = work_df[work_df["tier_l_status"] != SolverStatus.UNRESOLVED_NUMERICAL.value]

        work_df = work_df.reset_index(drop=True)

        var_cols = [f"x_norm_{v.name}" for v in schema.variables]
        mission_cols = [f"c_mission_{k}" for k in self.mission_keys]
        cat_names = self.catalog_table.categories
        sku_cols = [f"sku_{cat}" for cat in cat_names]

        x_norm = np.array(work_df[var_cols].to_numpy(dtype=np.float32), copy=True)
        c_raw = np.array(work_df[mission_cols].to_numpy(dtype=np.float32), copy=True)
        y_feas = np.array(work_df["y_feasible"].to_numpy(dtype=np.float32), copy=True)
        m_safe = np.array(work_df["m_safe"].to_numpy(dtype=np.float32), copy=True)

        finite_mask = (
            np.all(np.isfinite(x_norm), axis=1)
            & np.all(np.isfinite(c_raw), axis=1)
            & np.isfinite(y_feas)
            & np.isfinite(m_safe)
        )
        if not np.all(finite_mask):
            x_norm = x_norm[finite_mask]
            c_raw = c_raw[finite_mask]
            y_feas = y_feas[finite_mask]
            m_safe = m_safe[finite_mask]
            work_df = work_df.loc[finite_mask].reset_index(drop=True)

        # Map x_norm in [0, 1]^d -> z_1 = 2 * x_norm - 1 in [-1, 1]^d
        z_1 = 2.0 * x_norm - 1.0

        # Normalize c_mission -> [-1, 1]^{d_m}
        c_norm = np.zeros_like(c_raw, dtype=np.float32)
        for j, key in enumerate(self.mission_keys):
            lo, hi = self.mission_bounds[key]
            span = hi - lo
            c_norm[:, j] = (2.0 * (c_raw[:, j] - lo) / span - 1.0) if span > 1e-12 else 0.0

        m_safe_tanh = np.tanh(m_safe).astype(np.float32)

        # Map active SKU IDs to CatalogFeatureTable indices
        sku_idx_mat = np.full((len(work_df), len(cat_names)), -1, dtype=np.int64)
        sku_to_idx = self.catalog_table.sku_to_idx
        for cat_j, col in enumerate(sku_cols):
            if col in work_df.columns:
                sku_idx_mat[:, cat_j] = [
                    sku_to_idx.get(str(sid), -1) for sid in work_df[col].tolist()
                ]

        sample_weights = compute_balanced_sample_weights(
            y_feasible=y_feas,
            raw_m_safe=m_safe,
            near_boundary_low=-1.0,
            near_boundary_weight=near_boundary_weight,
        )

        self.z_1 = torch.from_numpy(z_1)
        self.c_mission = torch.from_numpy(c_norm)
        self.active_sku_idx = torch.from_numpy(sku_idx_mat)
        self.y_feas = torch.from_numpy(y_feas)
        self.m_safe_tanh = torch.from_numpy(m_safe_tanh)
        self.raw_m_safe = torch.from_numpy(m_safe)
        self.sample_weights = torch.from_numpy(sample_weights)

    @classmethod
    def from_files(
        cls,
        parquet_path: str | Path,
        manifest_path: str | Path,
        schema: ProblemSchema,
        split: str | None = None,
        catalog_table: CatalogFeatureTable | None = None,
        near_boundary_weight: float = 2.0,
    ) -> Stage0FlowDataset:
        """Load dataset directly from Stage 0 Parquet + manifest JSON."""
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        mission_bounds = manifest["config"]["mission_bounds"]
        df = pd.read_parquet(parquet_path)
        return cls(
            df=df,
            schema=schema,
            mission_bounds=mission_bounds,
            catalog_table=catalog_table,
            split=split,
            near_boundary_weight=near_boundary_weight,
        )

    def __len__(self) -> int:
        return int(self.z_1.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        return (
            self.z_1[idx],
            self.c_mission[idx],
            self.active_sku_idx[idx],
            self.y_feas[idx],
            self.m_safe_tanh[idx],
        )

    def build_balanced_sampler(
        self,
        num_samples: int | None = None,
        generator: torch.Generator | None = None,
    ) -> WeightedRandomSampler:
        """Return a `WeightedRandomSampler` enforcing 50/50 feas/counterexample & 2x near-boundary."""
        n = num_samples if num_samples is not None else len(self)
        return WeightedRandomSampler(
            weights=self.sample_weights,
            num_samples=max(int(n), 1),
            replacement=True,
            generator=generator,
        )

    def stats_summary(self) -> dict[str, Any]:
        y_np = self.y_feas.numpy()
        m_np = self.raw_m_safe.numpy()
        w_np = self.sample_weights.numpy()
        near_mask = (y_np < 0.5) & (m_np >= -1.0) & (m_np <= 0.0)
        deep_mask = (y_np < 0.5) & (m_np < -1.0)
        return {
            "n_rows": len(self),
            "n_feasible": int(np.sum(y_np >= 0.5)),
            "n_near_boundary": int(np.sum(near_mask)),
            "n_deep_violation": int(np.sum(deep_mask)),
            "feasible_weight_mass": float(np.sum(w_np[y_np >= 0.5])),
            "counterexample_weight_mass": float(np.sum(w_np[y_np < 0.5])),
            "near_vs_deep_weight_ratio": (
                float(np.mean(w_np[near_mask]) / np.mean(w_np[deep_mask]))
                if np.any(near_mask) and np.any(deep_mask)
                else 1.0
            ),
        }
