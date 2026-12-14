"""Domain-agnostic DeepSets catalog feature table, hole dropout, and encoder.

Reads all SKU attributes, specs, categories, and compatibility exemption rules
dynamically from `ProblemSchema`—never hardcoding domain names or indices.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from veriaero.contracts.schema import ProblemSchema


@dataclass
class CatalogFeatureTable:
    """Normalized catalog tensor and dynamic index tables derived from `ProblemSchema`."""

    sku_ids: list[str]
    sku_to_idx: dict[str, int]
    categories: list[str]
    cat_to_idx: dict[str, int]
    sku_cat_idx: np.ndarray
    features: np.ndarray
    spec_keys: list[str]
    spec_mins: dict[str, float]
    spec_maxs: dict[str, float]
    cost_log_min: float
    cost_log_max: float
    series_cap: float
    sku_origin_tiers: list[str]
    sku_manufacturers: list[str]
    sku_has_integrated_esc: np.ndarray
    exempt_categories_if_integrated: set[str]
    by_category: dict[str, np.ndarray]
    by_manufacturer: dict[str, np.ndarray]
    by_origin_tier: dict[str, np.ndarray]
    per_spec_sorted_indices: dict[tuple[str, str], np.ndarray]

    @property
    def num_skus(self) -> int:
        return len(self.sku_ids)

    @property
    def feature_dim(self) -> int:
        return int(self.features.shape[1]) if self.features.ndim == 2 else 0

    @property
    def num_categories(self) -> int:
        return len(self.categories)

    def export_stats(self) -> dict[str, Any]:
        """Export frozen normalization statistics for checkpointing & zero-shot extension."""
        return {
            "categories": list(self.categories),
            "spec_keys": list(self.spec_keys),
            "spec_mins": {k: float(v) for k, v in self.spec_mins.items()},
            "spec_maxs": {k: float(v) for k, v in self.spec_maxs.items()},
            "cost_log_min": float(self.cost_log_min),
            "cost_log_max": float(self.cost_log_max),
            "series_cap": float(self.series_cap),
            "exempt_categories_if_integrated": sorted(self.exempt_categories_if_integrated),
        }

    @classmethod
    def from_schema(
        cls,
        schema: ProblemSchema,
        stats: dict[str, Any] | None = None,
    ) -> CatalogFeatureTable:
        """Build normalized SKU features and lookup indices dynamically from `ProblemSchema`.

        When `stats` is provided (e.g. from a saved checkpoint), all feature dimensions
        and min-max bounds are frozen to `stats` so unseen future SKUs encode zero-shot
        into the exact same representation space.
        """
        if stats is not None:
            categories = list(stats["categories"])
            spec_keys = list(stats["spec_keys"])
            spec_mins = {k: float(v) for k, v in stats["spec_mins"].items()}
            spec_maxs = {k: float(v) for k, v in stats["spec_maxs"].items()}
            cost_log_min = float(stats["cost_log_min"])
            cost_log_max = float(stats["cost_log_max"])
            series_cap = float(stats["series_cap"])
            exempt_cats = set(stats.get("exempt_categories_if_integrated", []))
        else:
            categories = list(schema.catalog_categories())
            for item in schema.catalog.items.values():
                if item.category not in categories:
                    categories.append(item.category)

            all_items = list(schema.catalog.items.values())
            spec_keys = sorted({k for item in all_items for k in item.specs.keys()})
            spec_mins = {}
            spec_maxs = {}
            for key in spec_keys:
                vals = [float(item.specs[key]) for item in all_items if key in item.specs]
                spec_mins[key] = min(vals) if vals else 0.0
                spec_maxs[key] = max(vals) if vals else 0.0

            log_costs = [math.log1p(max(float(item.unit_cost_usd), 0.0)) for item in all_items]
            cost_log_min = min(log_costs) if log_costs else 0.0
            cost_log_max = max(log_costs) if log_costs else 0.0

            series_caps: list[float] = []
            var_by_name = {v.name: v for v in schema.variables}
            for rule in schema.compatibility.rules:
                s_var_name = rule.params.get("series_var")
                if isinstance(s_var_name, str) and s_var_name in var_by_name:
                    series_caps.append(float(var_by_name[s_var_name].upper))
            for item in all_items:
                if item.max_series_s is not None:
                    series_caps.append(float(item.max_series_s))
            series_cap = max(series_caps) if series_caps else 1.0

            exempt_cats = {
                str(rule.params["load_category"])
                for rule in schema.compatibility.rules
                if rule.params.get("skip_if_integrated_esc", False)
                and isinstance(rule.params.get("load_category"), str)
            }

        cat_to_idx = {cat: i for i, cat in enumerate(categories)}
        # Deterministic ordering: grouped by category order then sku_id
        ordered_items = sorted(
            schema.catalog.items.values(),
            key=lambda it: (cat_to_idx.get(it.category, len(categories)), it.sku_id),
        )
        sku_ids = [it.sku_id for it in ordered_items]
        sku_to_idx = {sid: i for i, sid in enumerate(sku_ids)}

        n_skus = len(ordered_items)
        n_specs = len(spec_keys)
        n_cats = len(categories)
        feat_dim = n_specs + 3 + n_cats
        features = np.zeros((n_skus, feat_dim), dtype=np.float32)

        cost_span = cost_log_max - cost_log_min
        sku_cat_idx = np.zeros(n_skus, dtype=np.int64)
        sku_origin_tiers: list[str] = []
        sku_manufacturers: list[str] = []
        sku_has_integrated_esc = np.zeros(n_skus, dtype=bool)

        for row_idx, item in enumerate(ordered_items):
            for s_idx, key in enumerate(spec_keys):
                if key in item.specs:
                    s_min = spec_mins[key]
                    s_max = spec_maxs[key]
                    span = s_max - s_min
                    if span > 1e-12:
                        features[row_idx, s_idx] = (float(item.specs[key]) - s_min) / span
                    else:
                        features[row_idx, s_idx] = 1.0

            log_c = math.log1p(max(float(item.unit_cost_usd), 0.0))
            if cost_span > 1e-12:
                norm_cost = (log_c - cost_log_min) / cost_span
            else:
                norm_cost = 0.5
            features[row_idx, n_specs] = float(norm_cost)
            features[row_idx, n_specs + 1] = 1.0 if item.has_integrated_esc else 0.0
            if item.max_series_s is None:
                norm_series = 1.0
            else:
                norm_series = min(max(float(item.max_series_s) / max(series_cap, 1e-9), 0.0), 1.0)
            features[row_idx, n_specs + 2] = norm_series

            c_idx = cat_to_idx[item.category]
            sku_cat_idx[row_idx] = c_idx
            features[row_idx, n_specs + 3 + c_idx] = 1.0

            sku_origin_tiers.append(item.origin_tier)
            sku_manufacturers.append(item.manufacturer)
            sku_has_integrated_esc[row_idx] = bool(item.has_integrated_esc)

        by_cat_lists: dict[str, list[int]] = {c: [] for c in categories}
        by_mfr_lists: dict[str, list[int]] = {}
        by_orig_lists: dict[str, list[int]] = {}
        for idx, item in enumerate(ordered_items):
            by_cat_lists.setdefault(item.category, []).append(idx)
            by_mfr_lists.setdefault(item.manufacturer, []).append(idx)
            by_orig_lists.setdefault(item.origin_tier, []).append(idx)

        by_category = {k: np.asarray(v, dtype=np.int64) for k, v in by_cat_lists.items()}
        by_manufacturer = {k: np.asarray(v, dtype=np.int64) for k, v in by_mfr_lists.items()}
        by_origin_tier = {k: np.asarray(v, dtype=np.int64) for k, v in by_orig_lists.items()}

        per_spec_sorted_indices: dict[tuple[str, str], np.ndarray] = {}
        for cat in categories:
            cat_indices = by_category[cat]
            if len(cat_indices) < 2:
                continue
            for key in spec_keys:
                present = [
                    (float(ordered_items[i].specs[key]), int(i))
                    for i in cat_indices
                    if key in ordered_items[i].specs
                ]
                if len(present) < 2:
                    continue
                vals = [v for v, _ in present]
                if max(vals) - min(vals) <= 1e-12:
                    continue
                present.sort(key=lambda pair: (pair[0], sku_ids[pair[1]]))
                per_spec_sorted_indices[(cat, key)] = np.asarray(
                    [idx for _, idx in present], dtype=np.int64
                )

        return cls(
            sku_ids=sku_ids,
            sku_to_idx=sku_to_idx,
            categories=categories,
            cat_to_idx=cat_to_idx,
            sku_cat_idx=sku_cat_idx,
            features=features,
            spec_keys=spec_keys,
            spec_mins=spec_mins,
            spec_maxs=spec_maxs,
            cost_log_min=cost_log_min,
            cost_log_max=cost_log_max,
            series_cap=series_cap,
            sku_origin_tiers=sku_origin_tiers,
            sku_manufacturers=sku_manufacturers,
            sku_has_integrated_esc=sku_has_integrated_esc,
            exempt_categories_if_integrated=exempt_cats,
            by_category=by_category,
            by_manufacturer=by_manufacturer,
            by_origin_tier=by_origin_tier,
            per_spec_sorted_indices=per_spec_sorted_indices,
        )

    def build_mask(
        self,
        allowed_origins: set[str] | None = None,
        excluded_skus: set[str] | None = None,
    ) -> np.ndarray:
        """Build binary float32 `[N_skus]` availability mask matching snap filtering."""
        mask = np.ones(self.num_skus, dtype=np.float32)
        if allowed_origins is not None:
            for idx, origin in enumerate(self.sku_origin_tiers):
                if origin not in allowed_origins:
                    mask[idx] = 0.0
        if excluded_skus is not None:
            for sku_id in excluded_skus:
                idx = self.sku_to_idx.get(sku_id)
                if idx is not None:
                    mask[idx] = 0.0
        return mask

    def encode_selected_skus(self, selected_skus: Sequence[dict[str, str]]) -> np.ndarray:
        """Convert a list of per-row `{category: sku_id}` dicts into `[B, K_cat]` indices."""
        out = np.full((len(selected_skus), self.num_categories), -1, dtype=np.int64)
        for row_i, row_map in enumerate(selected_skus):
            for cat_j, cat in enumerate(self.categories):
                sid = row_map.get(cat, "")
                if sid in self.sku_to_idx:
                    out[row_i, cat_j] = self.sku_to_idx[sid]
        return out

    def to_tensor(self, device: torch.device | str = "cpu") -> torch.Tensor:
        return torch.as_tensor(self.features, dtype=torch.float32, device=device)


class CatalogHoleDropout:
    """Vectorized 4-mode minibatch catalog-hole mask sampler (20-60% dropout).

    Modes:
      0 (35%): Uniform random SKU dropout.
      1 (25%): Contiguous mid-tier spec band dropout in 1-2 categories.
      2 (20%): Whole-manufacturer ban across shuffled vendors.
      3 (20%): NDAA ALLIED-only / non-ALLIED ban when active SKUs are ALLIED
               (respecting integrated-ESC exemptions), cleanly falling back to modes 0-2.

    Always guarantees every sample's own active SKUs remain unmasked (1.0).
    """

    MODE_PROBS = (0.35, 0.25, 0.20, 0.20)

    def __init__(
        self,
        table: CatalogFeatureTable,
        min_drop_frac: float = 0.20,
        max_drop_frac: float = 0.60,
        allied_origin_tag: str = "ALLIED",
    ) -> None:
        self.table = table
        self.num_skus = table.num_skus
        self.min_drop_frac = float(min_drop_frac)
        self.max_drop_frac = float(max_drop_frac)
        self.allied_origin_tag = allied_origin_tag

        self._allied_sku_mask = np.array(
            [orig == allied_origin_tag for orig in table.sku_origin_tiers],
            dtype=bool,
        )
        self._has_integrated_esc = np.asarray(table.sku_has_integrated_esc, dtype=bool)
        self._exempt_cat_mask = np.array(
            [cat in table.exempt_categories_if_integrated for cat in table.categories],
            dtype=bool,
        )

        # Manufacturer boolean masks [M, N]
        mfr_rows: list[np.ndarray] = []
        for mfr in sorted(table.by_manufacturer.keys()):
            row = np.zeros(self.num_skus, dtype=bool)
            row[table.by_manufacturer[mfr]] = True
            mfr_rows.append(row)
        self._mfr_masks = (
            np.stack(mfr_rows, axis=0) if mfr_rows else np.zeros((0, self.num_skus), dtype=bool)
        )

        # Precompute per-category deduplicated contiguous mid-tier spec bands (< 10 ms even on huge catalogs)
        (
            self._single_band_masks,
            self._cat_bands_padded,
            self._cat_band_counts,
            self._fallback_band_mask,
        ) = self._build_spec_band_pools(table)
        self._sku_cat_idx = np.asarray(table.sku_cat_idx, dtype=np.int64)
        self._device_cache: dict[str, dict[str, torch.Tensor]] = {}

    def _build_spec_band_pools(
        self, table: CatalogFeatureTable
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        min_k = max(1, int(math.ceil(self.min_drop_frac * max(self.num_skus, 1))))
        max_k = max(min_k, int(math.floor(self.max_drop_frac * max(self.num_skus, 1))))

        single_by_cat: dict[str, np.ndarray] = {}
        raw_by_cat: dict[str, list[np.ndarray]] = {}
        for (cat, _spec), sorted_idx in table.per_spec_sorted_indices.items():
            n_c = len(sorted_idx)
            if n_c < 3:
                continue
            lo_start = 1 if n_c >= 4 else 0
            hi_end = n_c - 1 if n_c >= 4 else n_c
            cat_bands: list[np.ndarray] = []
            for start in range(lo_start, hi_end):
                for end in range(start + 1, hi_end + 1):
                    width = end - start
                    if width < max(2, n_c // 4):
                        continue
                    if width > max(2, int(math.ceil(0.8 * n_c))):
                        continue
                    m = np.zeros(self.num_skus, dtype=bool)
                    m[sorted_idx[start:end]] = True
                    cat_bands.append(m)
            if cat_bands:
                raw_by_cat.setdefault(cat, []).extend(cat_bands)

        for cat, bands in raw_by_cat.items():
            single_by_cat[cat] = np.unique(np.stack(bands, axis=0), axis=0)

        single_valid_list: list[np.ndarray] = []
        for arr in single_by_cat.values():
            cnts = arr.sum(axis=1)
            valid = arr[(cnts >= min_k) & (cnts <= max_k)]
            if len(valid) > 0:
                single_valid_list.append(valid)

        if single_valid_list:
            single_valid_arr = np.unique(np.concatenate(single_valid_list, axis=0), axis=0)
        else:
            single_valid_arr = np.zeros((0, self.num_skus), dtype=bool)

        cats_avail = sorted(single_by_cat.keys())
        if cats_avail:
            max_m = max(len(single_by_cat[c]) for c in cats_avail)
            cat_padded = np.zeros((len(cats_avail), max_m, self.num_skus), dtype=bool)
            cat_counts = np.zeros(len(cats_avail), dtype=np.int64)
            for idx_c, cat in enumerate(cats_avail):
                arr = single_by_cat[cat]
                cat_padded[idx_c, : len(arr)] = arr
                cat_counts[idx_c] = len(arr)
        else:
            cat_padded = np.zeros((0, 1, self.num_skus), dtype=bool)
            cat_counts = np.zeros(0, dtype=np.int64)

        # Fallback contiguous slice if catalog has < 3 SKUs per spec
        fallback = np.zeros(self.num_skus, dtype=bool)
        if self.num_skus > 0:
            lo = 1 if self.num_skus >= 4 else 0
            hi = max(lo + 1, min(self.num_skus, lo + max(1, min_k)))
            fallback[lo:hi] = True

        return single_valid_arr, cat_padded, cat_counts, fallback

    def _get_tensors(self, device: torch.device) -> dict[str, torch.Tensor]:
        key = str(device)
        if key not in self._device_cache:
            self._device_cache[key] = {
                "allied": torch.as_tensor(self._allied_sku_mask, dtype=torch.bool, device=device),
                "has_int": torch.as_tensor(self._has_integrated_esc, dtype=torch.bool, device=device),
                "exempt_cat": torch.as_tensor(self._exempt_cat_mask, dtype=torch.bool, device=device),
                "sku_cat_idx": torch.as_tensor(self._sku_cat_idx, dtype=torch.long, device=device),
                "mfr": torch.as_tensor(self._mfr_masks, dtype=torch.bool, device=device),
                "single_band": torch.as_tensor(self._single_band_masks, dtype=torch.bool, device=device),
                "cat_bands": torch.as_tensor(self._cat_bands_padded, dtype=torch.bool, device=device),
                "cat_band_counts": torch.as_tensor(self._cat_band_counts, dtype=torch.long, device=device),
                "fallback_band": torch.as_tensor(self._fallback_band_mask, dtype=torch.bool, device=device),
                "mode_probs": torch.tensor(self.MODE_PROBS, dtype=torch.float32, device=device),
            }
        return self._device_cache[key]

    def sample(
        self,
        active_sku_indices: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample `[B, N_skus]` float32 availability masks (1.0=kept, 0.0=dropped).

        `active_sku_indices` has shape `[B, K_cat]` (with optional `-1` entries for absent
        categories). Active SKUs are guaranteed to remain `1.0`.
        """
        if active_sku_indices.ndim != 2:
            raise ValueError(
                f"Expected active_sku_indices [B, K_cat], got shape {tuple(active_sku_indices.shape)}"
            )
        bsz, k_cat = active_sku_indices.shape
        device = active_sku_indices.device
        n = self.num_skus
        cache = self._get_tensors(device)

        if bsz == 0 or n == 0:
            return torch.zeros((bsz, n), dtype=torch.float32, device=device)

        active_mask = torch.zeros((bsz, n), dtype=torch.bool, device=device)
        valid_active = (active_sku_indices >= 0) & (active_sku_indices < n)
        safe_idx = active_sku_indices.clamp(min=0, max=n - 1)
        active_mask.scatter_(1, safe_idx, valid_active)

        active_counts = active_mask.sum(dim=1)
        max_possible = (n - active_counts).clamp(min=0)
        min_k_global = min(int(math.ceil(self.min_drop_frac * n)), n)
        max_k_global = min(int(math.floor(self.max_drop_frac * n)), n)
        min_k = torch.minimum(torch.full_like(max_possible, min_k_global), max_possible)
        max_k = torch.minimum(torch.full_like(max_possible, max_k_global), max_possible)
        max_k = torch.maximum(max_k, min_k)

        r = self.min_drop_frac + (self.max_drop_frac - self.min_drop_frac) * torch.rand(
            (bsz,), generator=generator, device=device
        )
        target_k = torch.round(r * n).to(torch.long)
        target_k = torch.clamp(target_k, min=min_k, max=max_k)

        # Check dynamic ALLIED eligibility (respecting integrated-ESC exemptions via sku_cat_idx)
        active_allied = (~valid_active) | cache["allied"][safe_idx]
        active_int = valid_active & cache["has_int"][safe_idx]
        any_int = active_int.any(dim=1, keepdim=True)  # [B, 1]
        active_cats = cache["sku_cat_idx"][safe_idx]  # [B, K]
        exempt_sku = cache["exempt_cat"][active_cats] & any_int
        is_all_allied = (active_allied | exempt_sku).all(dim=1)  # [B]

        modes = torch.multinomial(
            cache["mode_probs"], num_samples=bsz, replacement=True, generator=generator
        )
        # Clean fallback to modes {0, 1, 2} on non-Allied rows
        fallback_modes = torch.randint(0, 3, (bsz,), generator=generator, device=device)
        modes = torch.where((modes == 3) & (~is_all_allied), fallback_modes, modes)

        # Mode 0: Uniform drop of exact target_k non-active SKUs
        rand_scores = torch.rand((bsz, n), generator=generator, device=device)
        uniform_scores = torch.where(active_mask, rand_scores + 2.0, rand_scores)
        ranks_u = torch.argsort(torch.argsort(uniform_scores, dim=1), dim=1)
        drop_m0 = ranks_u < target_k.unsqueeze(1)

        # Mode 1: Balanced 1-category vs 2-category contiguous mid-tier spec band dropout
        single_band = cache["single_band"]
        cat_bands = cache["cat_bands"]
        cat_counts = cache["cat_band_counts"]
        n_cats_avail = int(cat_counts.shape[0])
        has_single = int(single_band.shape[0]) > 0
        has_pair = n_cats_avail >= 2

        if has_pair:
            cat_rand = torch.rand((bsz, n_cats_avail), generator=generator, device=device)
            cat_pair = torch.topk(cat_rand, k=2, dim=1).indices  # [B, 2] distinct categories
            c1, c2 = cat_pair[:, 0], cat_pair[:, 1]
            u1 = torch.rand((bsz,), generator=generator, device=device)
            u2 = torch.rand((bsz,), generator=generator, device=device)
            b1 = (u1 * cat_counts[c1].to(torch.float32)).to(torch.long).clamp(min=0)
            b2 = (u2 * cat_counts[c2].to(torch.float32)).to(torch.long).clamp(min=0)
            b1 = torch.minimum(b1, (cat_counts[c1] - 1).clamp(min=0))
            b2 = torch.minimum(b2, (cat_counts[c2] - 1).clamp(min=0))
            pair_drop = cat_bands[c1, b1] | cat_bands[c2, b2]
            if has_single:
                s_idx = torch.randint(
                    0, single_band.shape[0], (bsz,), generator=generator, device=device
                )
                single_drop = single_band[s_idx]
                use_single = (torch.rand((bsz,), generator=generator, device=device) < 0.5).unsqueeze(1)
                drop_m1 = torch.where(use_single, single_drop, pair_drop) & (~active_mask)
            else:
                drop_m1 = pair_drop & (~active_mask)
        elif has_single:
            s_idx = torch.randint(0, single_band.shape[0], (bsz,), generator=generator, device=device)
            drop_m1 = single_band[s_idx] & (~active_mask)
        elif n_cats_avail == 1:
            b0 = torch.randint(
                0, int(cat_counts[0].item()), (bsz,), generator=generator, device=device
            )
            drop_m1 = cat_bands[0, b0] & (~active_mask)
        else:
            drop_m1 = cache["fallback_band"].unsqueeze(0).expand(bsz, -1) & (~active_mask)

        # Mode 2: Whole-manufacturer ban (shuffled vendors cumulative prefix closest to target_k)
        mfr_masks = cache["mfr"]
        num_mfr = mfr_masks.shape[0]
        if num_mfr > 0:
            mfr_rand = torch.rand((bsz, num_mfr), generator=generator, device=device)
            mfr_order = torch.argsort(mfr_rand, dim=1)  # [B, M]
            ordered = mfr_masks[mfr_order]  # [B, M, N]
            cum_mfr = torch.cumsum(ordered.to(torch.int32), dim=1) > 0  # [B, M, N]
            cum_non_active = cum_mfr & (~active_mask.unsqueeze(1))
            cum_counts = cum_non_active.sum(dim=2)  # [B, M]
            in_bounds = (cum_counts >= min_k.unsqueeze(1)) & (cum_counts <= max_k.unsqueeze(1))
            dist = (cum_counts - target_k.unsqueeze(1)).abs().to(torch.float32)
            dist = torch.where(in_bounds, dist, dist + float(n * 10))
            best_prefix = torch.argmin(dist, dim=1)
            drop_m2 = cum_non_active[torch.arange(bsz, device=device), best_prefix]
        else:
            drop_m2 = drop_m0

        # Mode 3: NDAA ALLIED-only (non-ALLIED ban)
        drop_m3 = (~cache["allied"].unsqueeze(0)) & (~active_mask)

        drop_mask = torch.where(
            (modes == 0).unsqueeze(1),
            drop_m0,
            torch.where(
                (modes == 1).unsqueeze(1),
                drop_m1,
                torch.where((modes == 2).unsqueeze(1), drop_m2, drop_m3),
            ),
        )
        drop_mask = drop_mask & (~active_mask)

        # Vectorized boundary repair if active-SKU protection pushed count outside [min_k, max_k]
        drop_cnt = drop_mask.sum(dim=1)
        need_more = (min_k - drop_cnt).clamp(min=0)
        eligible_add = (~drop_mask) & (~active_mask)
        add_scores = torch.where(eligible_add, rand_scores, rand_scores + 2.0)
        add_ranks = torch.argsort(torch.argsort(add_scores, dim=1), dim=1)
        add_mask = eligible_add & (add_ranks < need_more.unsqueeze(1))
        drop_mask = drop_mask | add_mask

        drop_cnt = drop_mask.sum(dim=1)
        need_less = (drop_cnt - max_k).clamp(min=0)
        rem_scores = torch.where(drop_mask, rand_scores, rand_scores + 2.0)
        rem_ranks = torch.argsort(torch.argsort(rem_scores, dim=1), dim=1)
        rem_mask = drop_mask & (rem_ranks < need_less.unsqueeze(1))
        drop_mask = drop_mask & (~rem_mask)

        # Strictly guarantee active SKUs remain 1.0
        keep_mask = (~drop_mask) | active_mask
        return keep_mask.to(torch.float32)


class CategoryDeepSetsEncoder(nn.Module):
    """Permutation-invariant per-category [mean, max] DeepSets catalog encoder."""

    def __init__(
        self,
        sku_feat_dim: int,
        n_categories: int,
        cat_embed_dim: int = 64,
    ) -> None:
        super().__init__()
        self.sku_feat_dim = int(sku_feat_dim)
        self.n_categories = int(n_categories)
        self.cat_embed_dim = int(cat_embed_dim)

        self.phi_enc = nn.Sequential(
            nn.Linear(self.sku_feat_dim, self.cat_embed_dim),
            nn.SiLU(),
            nn.Linear(self.cat_embed_dim, self.cat_embed_dim),
            nn.SiLU(),
        )
        self.rho_enc = nn.Sequential(
            nn.Linear(self.n_categories * 2 * self.cat_embed_dim, self.cat_embed_dim),
            nn.SiLU(),
            nn.Linear(self.cat_embed_dim, self.cat_embed_dim),
            nn.SiLU(),
        )

    def forward(
        self,
        sku_feats: torch.Tensor,
        sku_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode masked catalog `[N_sku, D]` (or `[B, N_sku, D]`) into `[B, cat_embed_dim]`."""
        bsz = sku_mask.shape[0]
        if sku_feats.shape[-2] == 0:
            zeros = sku_mask.new_zeros((bsz, self.n_categories * 2 * self.cat_embed_dim))
            return self.rho_enc(zeros)

        cat_one_hot = sku_feats[..., -self.n_categories :]
        h = self.phi_enc(sku_feats)  # [N, C] or [B, N, C]
        mask_f = sku_mask.to(dtype=h.dtype)

        if h.ndim == 2:
            w_all = mask_f.unsqueeze(-1) * cat_one_hot.unsqueeze(0)  # [B, N, K]
            h_exp = h.unsqueeze(0).expand(bsz, -1, -1)
        else:
            w_all = mask_f.unsqueeze(-1) * cat_one_hot  # [B, N, K]
            h_exp = h

        cnt_all = w_all.sum(dim=1).unsqueeze(-1)  # [B, K, 1]
        sum_all = torch.bmm(w_all.transpose(1, 2), h_exp)  # [B, K, C]
        mean_all = sum_all / cnt_all.clamp(min=1.0)

        neg_inf = -1e4 if h.dtype == torch.float16 else -1e9
        w_bool = (w_all > 0.5).transpose(1, 2).unsqueeze(-1)  # [B, K, N, 1]
        masked_h = torch.where(w_bool, h_exp.unsqueeze(1), neg_inf)  # [B, K, N, C]
        max_raw = masked_h.max(dim=2).values  # [B, K, C]
        max_all = torch.where(cnt_all > 0.5, max_raw, torch.zeros_like(max_raw))

        pooled = torch.cat([mean_all, max_all], dim=-1).reshape(
            bsz, self.n_categories * 2 * self.cat_embed_dim
        )
        return self.rho_enc(pooled)
