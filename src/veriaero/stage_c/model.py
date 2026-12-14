"""Domain-agnostic Stage C Conditional Flow Matching (CFM) network.

Architecture (VeriAero-CEGIS v3.2 Section 6.2):
- `SinusoidalTimeEmbedding` (64 -> 256 -> 256, SiLU)
- `CategoryDeepSetsEncoder` over masked catalog SKU features
- `AdaLNResMLPBlock` x 4 (width 256, LayerNorm + AdaLN scale/shift + SiLU + Dropout 0.05)
- Learned `null_ym_embed` replacing `(y_feas, m_safe_tanh)` on CFG dropout / uncond pass
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from veriaero.contracts.types import HostProvenance
from veriaero.stage_c.catalog_encoder import CategoryDeepSetsEncoder


@dataclass
class StageCModelConfig:
    """Dynamic model architecture configuration (no hardcoded domain dims)."""

    state_dim: int
    mission_dim: int
    sku_feat_dim: int
    n_categories: int
    hidden_dim: int = 256
    num_blocks: int = 4
    time_embed_dim: int = 64
    cat_embed_dim: int = 64
    dropout: float = 0.05

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StageCModelConfig:
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal flow-time embedding `t in [0, 1]` -> `hidden_dim`."""

    def __init__(self, time_embed_dim: int = 64, hidden_dim: int = 256) -> None:
        super().__init__()
        self.time_embed_dim = int(time_embed_dim)
        self.hidden_dim = int(hidden_dim)

        half_dim = self.time_embed_dim // 2
        if half_dim > 1:
            freqs = torch.exp(
                -math.log(10000.0) * torch.arange(half_dim, dtype=torch.float32) / (half_dim - 1)
            )
        else:
            freqs = torch.ones(max(half_dim, 1), dtype=torch.float32)
        self.register_buffer("freqs", freqs, persistent=False)

        self.mlp = nn.Sequential(
            nn.Linear(self.time_embed_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 0:
            t = t.unsqueeze(0)
        elif t.ndim == 2 and t.shape[-1] == 1:
            t = t.squeeze(-1)
        args = t.float().unsqueeze(-1) * self.freqs.unsqueeze(0) * (2.0 * math.pi)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.shape[-1] < self.time_embed_dim:
            pad = emb.new_zeros((emb.shape[0], self.time_embed_dim - emb.shape[-1]))
            emb = torch.cat([emb, pad], dim=-1)
        elif emb.shape[-1] > self.time_embed_dim:
            emb = emb[..., : self.time_embed_dim]
        return self.mlp(emb)


class AdaLNResMLPBlock(nn.Module):
    """Adaptive LayerNorm residual MLP block conditioned on `cond_emb`."""

    def __init__(
        self,
        hidden_dim: int = 256,
        cond_dim: int = 256,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.ada_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 2 * hidden_dim),
        )
        nn.init.zeros_(self.ada_proj[1].weight)
        nn.init.zeros_(self.ada_proj[1].bias)

        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor, cond_emb: torch.Tensor) -> torch.Tensor:
        scale, shift = self.ada_proj(cond_emb).chunk(2, dim=-1)
        h = (1.0 + scale) * self.norm(x) + shift
        h = self.fc2(self.drop(self.act(self.fc1(h))))
        return x + h


class StageCCFMModel(nn.Module):
    """DeepSets Catalog-Hole Conditional Flow Matching velocity network `v_theta`."""

    def __init__(self, config: StageCModelConfig) -> None:
        super().__init__()
        self.config = config
        self.metadata: dict[str, Any] = {}
        hd = config.hidden_dim

        self.time_embed = SinusoidalTimeEmbedding(
            time_embed_dim=config.time_embed_dim,
            hidden_dim=hd,
        )
        self.catalog_encoder = CategoryDeepSetsEncoder(
            sku_feat_dim=config.sku_feat_dim,
            n_categories=config.n_categories,
            cat_embed_dim=config.cat_embed_dim,
        )
        self.mission_proj = nn.Sequential(
            nn.Linear(config.mission_dim, config.cat_embed_dim),
            nn.SiLU(),
            nn.Linear(config.cat_embed_dim, hd),
        )
        self.cat_proj = nn.Linear(config.cat_embed_dim, hd)
        self.ym_proj = nn.Sequential(
            nn.Linear(2, config.cat_embed_dim),
            nn.SiLU(),
            nn.Linear(config.cat_embed_dim, hd),
        )
        self.null_ym_embed = nn.Parameter(torch.zeros(hd))
        nn.init.normal_(self.null_ym_embed, mean=0.0, std=0.02)

        self.in_proj = nn.Linear(config.state_dim, hd)
        self.blocks = nn.ModuleList(
            [
                AdaLNResMLPBlock(hidden_dim=hd, cond_dim=hd, dropout=config.dropout)
                for _ in range(config.num_blocks)
            ]
        )
        self.out_norm = nn.LayerNorm(hd)
        self.out_act = nn.SiLU()
        self.out_proj = nn.Linear(hd, config.state_dim)

    def num_parameters(self, trainable_only: bool = False) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        c_mission: torch.Tensor,
        sku_feats: torch.Tensor,
        sku_mask: torch.Tensor,
        y_feas: torch.Tensor,
        m_safe_tanh: torch.Tensor,
        cfg_uncond_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict OT velocity `v_theta(z_t, t, c, sku_mask, y, m_safe)` of shape `[B, d]`."""
        if t.ndim == 0:
            t = t.unsqueeze(0).expand(z_t.shape[0])
        elif t.ndim == 2 and t.shape[-1] == 1:
            t = t.squeeze(-1)
        if y_feas.ndim == 2 and y_feas.shape[-1] == 1:
            y_feas = y_feas.squeeze(-1)
        if m_safe_tanh.ndim == 2 and m_safe_tanh.shape[-1] == 1:
            m_safe_tanh = m_safe_tanh.squeeze(-1)

        t_emb = self.time_embed(t)
        m_emb = self.mission_proj(c_mission)
        e_cat = self.catalog_encoder(sku_feats, sku_mask)
        c_emb = self.cat_proj(e_cat)

        ym_in = torch.stack([y_feas.float(), m_safe_tanh.float()], dim=-1)
        ym_emb = self.ym_proj(ym_in)
        if cfg_uncond_mask is not None:
            if cfg_uncond_mask.ndim == 2 and cfg_uncond_mask.shape[-1] == 1:
                cfg_uncond_mask = cfg_uncond_mask.squeeze(-1)
            uncond = cfg_uncond_mask.to(dtype=torch.bool).unsqueeze(-1)
            ym_emb = torch.where(uncond, self.null_ym_embed.unsqueeze(0), ym_emb)

        cond_emb = t_emb + m_emb + c_emb + ym_emb
        h = self.in_proj(z_t)
        for block in self.blocks:
            h = block(h, cond_emb)
        return self.out_proj(self.out_act(self.out_norm(h)))

    def save_checkpoint(
        self,
        path: str | Path,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Persist model weights, config, catalog stats, mission bounds, CFG params, and HostProvenance."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        merged_meta = dict(self.metadata)
        if metadata:
            merged_meta.update(metadata)
        if "host_provenance" not in merged_meta:
            merged_meta["host_provenance"] = HostProvenance.capture().model_dump()

        payload = {
            "model_config": self.config.to_dict(),
            "model_state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "metadata": merged_meta,
        }
        torch.save(payload, out_path)
        self.metadata = merged_meta
        return out_path

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        map_location: torch.device | str = "cpu",
    ) -> tuple[StageCCFMModel, dict[str, Any]]:
        """Load a saved Stage C checkpoint and restore config, weights, and metadata."""
        ckpt_path = Path(path)
        try:
            payload = torch.load(ckpt_path, map_location=map_location, weights_only=True)
        except Exception:
            payload = torch.load(ckpt_path, map_location=map_location, weights_only=False)

        config = StageCModelConfig.from_dict(payload["model_config"])
        model = cls(config)
        model.load_state_dict(payload["model_state_dict"])
        model.to(map_location)
        model.eval()
        metadata = dict(payload.get("metadata", {}))
        model.metadata = metadata
        return model, metadata
