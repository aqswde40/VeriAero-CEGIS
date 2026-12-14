"""Domain-agnostic Stage C Heun ODE sampler with Limited-Interval Dampened CFG.

Executes 25-step Heun ODE (`t = 0 -> 1`) using damped CFG exclusively inside
`t in [cfg_t_min=0.2, cfg_t_max=0.8)` (cutting NFE by exactly 20% vs full-interval CFG),
time-progressive box clamping, and shared mask snapping into canonical `DesignIR`s.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import torch

from veriaero.contracts.schema import DesignIR, ProblemSchema
from veriaero.stage_c.catalog_encoder import CatalogFeatureTable
from veriaero.stage_c.dataset import normalize_mission_vector
from veriaero.stage_c.model import StageCCFMModel

TieBreakPolicy = Literal["cost", "mass", "headroom", "sku_id"]


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


class StageCSampler:
    """Heun ODE sampler for `StageCCFMModel` with Limited-Interval Dampened CFG."""

    def __init__(
        self,
        model: StageCCFMModel,
        mission_bounds: Mapping[str, tuple[float, float] | Sequence[float]],
        catalog_stats: dict[str, Any] | None = None,
        device: torch.device | str | None = None,
        steps: int = 25,
        w: float = 2.0,
        alpha: float = 0.6,
        m_target: float = 0.30,
        cfg_t_min: float = 0.2,
        cfg_t_max: float = 0.8,
        clamp_margin_coeff: float = 3.5,
        unbiased_ints: bool = False,
    ) -> None:
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = model.to(self.device)
        self.model.eval()
        self.mission_bounds = {
            k: (float(v[0]), float(v[1])) for k, v in sorted(mission_bounds.items())
        }
        self.catalog_stats = catalog_stats
        self.steps = int(steps)
        self.w = float(w)
        self.alpha = float(alpha)
        self.m_target = float(m_target)
        self.cfg_t_min = float(cfg_t_min)
        self.cfg_t_max = float(cfg_t_max)
        self.clamp_margin_coeff = float(clamp_margin_coeff)
        self.unbiased_ints = bool(unbiased_ints)
        self._table_cache: dict[tuple[str, str], tuple[CatalogFeatureTable, torch.Tensor]] = {}

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: torch.device | str | None = None,
    ) -> StageCSampler:
        """Instantiate sampler directly from a saved Stage C checkpoint."""
        target_device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        model, metadata = StageCCFMModel.load_checkpoint(
            checkpoint_path, map_location=target_device
        )
        mission_bounds = metadata.get("mission_bounds")
        if not mission_bounds:
            raise ValueError(f"Checkpoint {checkpoint_path} missing 'mission_bounds' metadata.")
        catalog_stats = metadata.get("catalog_stats")
        cfg_params = metadata.get("cfg_params", {})
        return cls(
            model=model,
            mission_bounds=mission_bounds,
            catalog_stats=catalog_stats,
            device=target_device,
            steps=int(cfg_params.get("steps", 25)),
            w=float(cfg_params.get("w", 2.0)),
            alpha=float(cfg_params.get("alpha", 0.6)),
            m_target=float(cfg_params.get("m_target", 0.30)),
            cfg_t_min=float(cfg_params.get("cfg_t_min", 0.2)),
            cfg_t_max=float(cfg_params.get("cfg_t_max", 0.8)),
            clamp_margin_coeff=float(cfg_params.get("clamp_margin_coeff", 3.5)),
            unbiased_ints=bool(cfg_params.get("unbiased_ints", False)),
        )

    @staticmethod
    def _catalog_signature(schema: ProblemSchema) -> str:
        payload = [
            {
                "sku_id": sid,
                "origin_tier": item.origin_tier,
                "unit_cost_usd": float(item.unit_cost_usd),
                "has_integrated_esc": bool(item.has_integrated_esc),
                "max_series_s": item.max_series_s,
                "specs": sorted((str(k), float(v)) for k, v in item.specs.items()),
            }
            for sid, item in sorted(schema.catalog.items.items())
        ]
        raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _get_catalog_table(
        self, schema: ProblemSchema
    ) -> tuple[CatalogFeatureTable, torch.Tensor]:
        cache_key = (schema.schema_id, self._catalog_signature(schema))
        cached = self._table_cache.get(cache_key)
        if cached is not None:
            return cached
        table = CatalogFeatureTable.from_schema(schema, stats=self.catalog_stats)
        feats_t = table.to_tensor(device=self.device)
        self._table_cache[cache_key] = (table, feats_t)
        return table, feats_t

    @torch.inference_mode()
    def sample_x_norm(
        self,
        schema: ProblemSchema,
        scenario: Mapping[str, float] | None = None,
        n_samples: int = 50,
        allowed_origins: set[str] | None = None,
        excluded_skus: set[str] | None = None,
        w: float | None = None,
        alpha: float | None = None,
        m_target: float | None = None,
        cfg_t_min: float | None = None,
        cfg_t_max: float | None = None,
        steps: int | None = None,
        seed: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Generate normalized state tensor `x_norm [n_samples, d]` in `[0, 1]^d` + telemetry."""
        if n_samples < 1:
            raise ValueError(f"n_samples must be >= 1, got {n_samples}")

        n_steps = int(steps if steps is not None else self.steps)
        if n_steps < 1:
            raise ValueError(f"steps must be >= 1, got {n_steps}")
        w_val = float(w if w is not None else self.w)
        alpha_val = float(alpha if alpha is not None else self.alpha)
        m_tgt = float(m_target if m_target is not None else self.m_target)
        t_lo = float(cfg_t_min if cfg_t_min is not None else self.cfg_t_min)
        t_hi = float(cfg_t_max if cfg_t_max is not None else self.cfg_t_max)

        table, sku_feats_t = self._get_catalog_table(schema)
        mask_np = table.build_mask(
            allowed_origins=allowed_origins,
            excluded_skus=excluded_skus,
        )
        for cat in schema.catalog_categories():
            cat_idx = table.by_category.get(cat)
            if cat_idx is None or float(mask_np[cat_idx].sum()) < 0.5:
                raise ValueError(
                    f"No permitted SKUs remain in category '{cat}' under "
                    f"allowed_origins={allowed_origins}, excluded_skus={excluded_skus}"
                )

        sku_mask_t = (
            torch.as_tensor(mask_np, dtype=torch.float32, device=self.device)
            .unsqueeze(0)
            .expand(n_samples, -1)
        )

        c_vec = normalize_mission_vector(
            scenario=scenario,
            mission_bounds=self.mission_bounds,
            scenario_defaults=schema.scenario_defaults,
        )
        c_m = (
            torch.as_tensor(c_vec, dtype=torch.float32, device=self.device)
            .unsqueeze(0)
            .expand(n_samples, -1)
        )

        cpu_gen = (
            torch.Generator(device="cpu").manual_seed(int(seed))
            if seed is not None
            else None
        )
        z = torch.randn(
            (n_samples, schema.dim),
            generator=cpu_gen,
            dtype=torch.float32,
        ).to(self.device)

        y_cond = torch.ones((n_samples,), dtype=torch.float32, device=self.device)
        m_cond = torch.full(
            (n_samples,),
            math.tanh(m_tgt),
            dtype=torch.float32,
            device=self.device,
        )
        uncond_false = torch.zeros((n_samples,), dtype=torch.bool, device=self.device)
        uncond_true = torch.ones((n_samples,), dtype=torch.bool, device=self.device)
        t_grid = [
            torch.full((n_samples,), float(k) / float(n_steps), dtype=torch.float32, device=self.device)
            for k in range(n_steps + 1)
        ]

        nfe = 0
        cfg_rhs_calls = 0
        cond_only_rhs_calls = 0

        def _rhs(z_state: torch.Tensor, step_grid_idx: int, t_scalar: float) -> torch.Tensor:
            nonlocal nfe, cfg_rhs_calls, cond_only_rhs_calls
            t_vec = t_grid[step_grid_idx]
            use_cfg = (t_scalar >= t_lo - 1e-9) and (t_scalar < t_hi - 1e-9)
            v_cond = self.model(
                z_state, t_vec, c_m, sku_feats_t, sku_mask_t, y_cond, m_cond, uncond_false
            )
            nfe += 1
            if not use_cfg:
                cond_only_rhs_calls += 1
                return v_cond

            v_uncond = self.model(
                z_state, t_vec, c_m, sku_feats_t, sku_mask_t, y_cond, m_cond, uncond_true
            )
            nfe += 1
            cfg_rhs_calls += 1
            dv = v_cond - v_uncond
            return v_uncond + w_val * torch.sign(dv) * torch.pow(torch.abs(dv) + 1e-6, alpha_val)

        _sync_if_cuda(self.device)
        t_start = time.perf_counter()

        for step_idx in range(n_steps):
            t_curr = float(step_idx) / float(n_steps)
            t_next = float(step_idx + 1) / float(n_steps)
            dt = t_next - t_curr
            bound_next = 1.0 + self.clamp_margin_coeff * (1.0 - t_next)

            v1 = _rhs(z, step_idx, t_curr)
            z_pred = torch.clamp(z + dt * v1, -bound_next, bound_next)
            v2 = _rhs(z_pred, step_idx + 1, t_next)
            z = torch.clamp(z + 0.5 * dt * (v1 + v2), -bound_next, bound_next)

        x_norm = ((z + 1.0) * 0.5).clamp(0.0, 1.0)
        _sync_if_cuda(self.device)
        ode_latency_s = time.perf_counter() - t_start

        full_cfg_nfe = 4 * n_steps  # 2 Heun RHS evals x 2 forward passes per step
        nfe_reduction = (full_cfg_nfe - nfe) / max(float(full_cfg_nfe), 1.0)
        telemetry: dict[str, Any] = {
            "n_samples": int(n_samples),
            "steps": n_steps,
            "nfe_total": int(nfe),
            "nfe_full_cfg_baseline": int(full_cfg_nfe),
            "nfe_reduction_frac": float(nfe_reduction),
            "cfg_rhs_calls": int(cfg_rhs_calls),
            "cond_only_rhs_calls": int(cond_only_rhs_calls),
            "ode_latency_s": float(ode_latency_s),
            "ode_latency_ms": float(1000.0 * ode_latency_s),
            "w": w_val,
            "alpha": alpha_val,
            "m_target": m_tgt,
            "cfg_t_min": t_lo,
            "cfg_t_max": t_hi,
            "device": str(self.device),
        }
        return x_norm, telemetry

    def sample_designs(
        self,
        schema: ProblemSchema,
        scenario: Mapping[str, float] | None = None,
        n_samples: int = 50,
        allowed_origins: set[str] | None = None,
        excluded_skus: set[str] | None = None,
        tie_break_policy: TieBreakPolicy = "cost",
        rotate_tie_policies: bool = False,
        unbiased_ints: bool | None = None,
        w: float | None = None,
        alpha: float | None = None,
        m_target: float | None = None,
        cfg_t_min: float | None = None,
        cfg_t_max: float | None = None,
        steps: int | None = None,
        seed: int | None = None,
        design_prefix: str = "stage_c",
    ) -> tuple[list[DesignIR], dict[str, Any]]:
        """Sample `n_samples` raw designs, snap to permitted SKUs & topology, return `(designs, telemetry)`."""
        t_total_start = time.perf_counter()
        x_norm_t, telemetry = self.sample_x_norm(
            schema=schema,
            scenario=scenario,
            n_samples=n_samples,
            allowed_origins=allowed_origins,
            excluded_skus=excluded_skus,
            w=w,
            alpha=alpha,
            m_target=m_target,
            cfg_t_min=cfg_t_min,
            cfg_t_max=cfg_t_max,
            steps=steps,
            seed=seed,
        )

        use_unbiased = self.unbiased_ints if unbiased_ints is None else bool(unbiased_ints)
        x_norm_np = x_norm_t.detach().cpu().numpy().astype(np.float64)
        x_raw_mat = schema.denormalize(x_norm_np, unbiased_ints=use_unbiased)

        policy_cycle: tuple[TieBreakPolicy, ...] = ("cost", "mass", "headroom")
        designs: list[DesignIR] = []
        compat_ok_cnt = 0
        sku_tuples: set[tuple[tuple[str, str], ...]] = set()

        for i in range(n_samples):
            policy = policy_cycle[i % len(policy_cycle)] if rotate_tie_policies else tie_break_policy
            ir = schema.snap_design(
                x_raw_mat[i],
                design_id=f"{design_prefix}_{i:03d}",
                allowed_origins=allowed_origins,
                excluded_skus=excluded_skus,
                tie_break_policy=policy,
            )
            designs.append(ir)
            if ir.metadata.get("compat_ok", True):
                compat_ok_cnt += 1
            sku_tuples.add(tuple(sorted(ir.selected_skus.items())))

        total_s = time.perf_counter() - t_total_start
        telemetry.update(
            {
                "total_latency_s": float(total_s),
                "total_latency_ms": float(1000.0 * total_s),
                "compat_ok_count": int(compat_ok_cnt),
                "compat_ok_rate": float(compat_ok_cnt / max(n_samples, 1)),
                "unique_sku_tuples": int(len(sku_tuples)),
                "unbiased_ints": use_unbiased,
                "tie_break_policy": tie_break_policy,
                "rotate_tie_policies": bool(rotate_tie_policies),
            }
        )
        return designs, telemetry
