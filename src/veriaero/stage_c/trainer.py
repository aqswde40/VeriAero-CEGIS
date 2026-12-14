"""Domain-agnostic Stage C CFM trainer with EMA, hole dropout, and CEGIS replay.

Reads tensors produced by `Stage0FlowDataset` and `CatalogFeatureTable` without any
imports from `veriaero.physics`, `veriaero.solvers`, or `eval_quarantine`.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from pathlib import Path
import time
from typing import Any

import pandas as pd
import torch
import torch.nn.functional as F

from veriaero.contracts.types import HostProvenance
from veriaero.stage_c.catalog_encoder import CatalogFeatureTable, CatalogHoleDropout
from veriaero.stage_c.dataset import Stage0FlowDataset
from veriaero.stage_c.model import StageCCFMModel


@dataclass
class StageCTrainConfig:
    """Locked Stage C training & CEGIS replay hyperparameters."""

    lr: float = 1e-3
    weight_decay: float = 1e-4
    eta_min: float = 1e-5
    grad_clip: float = 1.0
    ema_decay: float = 0.995
    cfg_drop_prob: float = 0.12
    batch_size: int = 512
    epochs: int = 150
    seed: int = 42
    dropout_min: float = 0.20
    dropout_max: float = 0.60
    cegis_lr: float = 1e-4
    cegis_epochs: int = 20

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _select_device(device: torch.device | str | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class StageCTrainer:
    """Trainer for Stage C DeepSets CFM with EMA, balanced sampling, and CEGIS replay."""

    def __init__(
        self,
        model: StageCCFMModel,
        catalog_table: CatalogFeatureTable,
        config: StageCTrainConfig | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        self.config = config or StageCTrainConfig()
        self.device = _select_device(device)
        self.catalog_table = catalog_table

        self.model = model.to(self.device)
        self.ema_model = copy.deepcopy(self.model).to(self.device)
        self.ema_model.eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

        self.sku_feats = catalog_table.to_tensor(device=self.device)
        self.hole_dropout = CatalogHoleDropout(
            catalog_table,
            min_drop_frac=self.config.dropout_min,
            max_drop_frac=self.config.dropout_max,
        )
        self._best_ema_state: dict[str, torch.Tensor] | None = None

    @torch.no_grad()
    def _update_ema(self) -> None:
        decay = float(self.config.ema_decay)
        for ema_p, p in zip(self.ema_model.parameters(), self.model.parameters()):
            ema_p.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for ema_b, b in zip(self.ema_model.buffers(), self.model.buffers()):
            ema_b.copy_(b)

    @torch.no_grad()
    def evaluate(
        self,
        val_dataset: Stage0FlowDataset,
        eval_model: StageCCFMModel | None = None,
        seed_offset: int = 1337,
    ) -> dict[str, float]:
        """Deterministically evaluate CFM MSE loss on validation split (overall + y=1)."""
        target_model = eval_model or self.ema_model
        was_training = target_model.training
        target_model.eval()

        n_val = len(val_dataset)
        if n_val == 0:
            return {"val_loss": 0.0, "val_feas_loss": 0.0}

        gen = torch.Generator(device="cpu").manual_seed(self.config.seed + seed_offset)
        z_1_all = val_dataset.z_1
        c_all = val_dataset.c_mission
        sku_all = val_dataset.active_sku_idx
        y_all = val_dataset.y_feas
        m_all = val_dataset.m_safe_tanh

        z_0_all = torch.randn(z_1_all.shape, generator=gen, dtype=torch.float32)
        t_all = torch.rand((n_val,), generator=gen, dtype=torch.float32)

        bsz = max(int(self.config.batch_size), 1)
        total_sq = 0.0
        total_cnt = 0
        feas_sq = 0.0
        feas_cnt = 0

        for start in range(0, n_val, bsz):
            end = min(start + bsz, n_val)
            z_1 = z_1_all[start:end].to(self.device)
            z_0 = z_0_all[start:end].to(self.device)
            t = t_all[start:end].to(self.device)
            c_m = c_all[start:end].to(self.device)
            a_sku = sku_all[start:end].to(self.device)
            y_b = y_all[start:end].to(self.device)
            m_b = m_all[start:end].to(self.device)

            val_gen = torch.Generator(device=self.device).manual_seed(
                self.config.seed + seed_offset + start
            )
            sku_mask = self.hole_dropout.sample(a_sku, generator=val_gen)
            z_t = (1.0 - t.unsqueeze(-1)) * z_0 + t.unsqueeze(-1) * z_1
            target_v = z_1 - z_0
            uncond_mask = torch.zeros((end - start,), dtype=torch.bool, device=self.device)

            pred_v = target_model(
                z_t, t, c_m, self.sku_feats, sku_mask, y_b, m_b, uncond_mask
            )
            per_sample_mse = torch.mean((pred_v - target_v) ** 2, dim=-1)
            total_sq += float(per_sample_mse.sum().item())
            total_cnt += end - start

            feas_mask = y_b >= 0.5
            if torch.any(feas_mask):
                feas_sq += float(per_sample_mse[feas_mask].sum().item())
                feas_cnt += int(feas_mask.sum().item())

        if was_training:
            target_model.train()

        return {
            "val_loss": total_sq / max(total_cnt, 1),
            "val_feas_loss": feas_sq / max(feas_cnt, 1) if feas_cnt > 0 else total_sq / max(total_cnt, 1),
        }

    def _run_epochs(
        self,
        z_1_pool: torch.Tensor,
        c_pool: torch.Tensor,
        sku_pool: torch.Tensor,
        y_pool: torch.Tensor,
        m_pool: torch.Tensor,
        sample_probs: torch.Tensor,
        epochs: int,
        samples_per_epoch: int,
        batch_size: int,
        lr: float,
        eta_min: float,
        cfg_drop_prob: float,
        val_dataset: Stage0FlowDataset | None,
        seed_base: int,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=self.config.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(epochs, 1),
            eta_min=eta_min,
        )

        z1_dev = z_1_pool.to(self.device)
        c_dev = c_pool.to(self.device)
        sku_dev = sku_pool.to(self.device)
        y_dev = y_pool.to(self.device)
        m_dev = m_pool.to(self.device)
        probs_dev = sample_probs.to(device=self.device, dtype=torch.float64)
        probs_dev = probs_dev / probs_dev.sum().clamp(min=1e-12)

        gen = torch.Generator(device=self.device).manual_seed(seed_base)
        train_losses: list[float] = []
        val_losses: list[float] = []
        val_feas_losses: list[float] = []
        lrs: list[float] = []

        best_val = float("inf")
        best_epoch = 0
        best_state = {k: v.detach().cpu().clone() for k, v in self.ema_model.state_dict().items()}

        bsz = max(int(batch_size), 1)
        n_steps_epoch = max(1, (samples_per_epoch + bsz - 1) // bsz)

        for epoch in range(1, epochs + 1):
            self.model.train()
            draw_idx = torch.multinomial(
                probs_dev,
                num_samples=n_steps_epoch * bsz,
                replacement=True,
                generator=gen,
            )

            epoch_loss_sum = 0.0
            epoch_items = 0
            for step in range(n_steps_epoch):
                idx = draw_idx[step * bsz : (step + 1) * bsz]
                if step == n_steps_epoch - 1 and samples_per_epoch < n_steps_epoch * bsz:
                    rem = samples_per_epoch - step * bsz
                    if rem > 0:
                        idx = idx[:rem]

                z_1 = z1_dev[idx]
                c_m = c_dev[idx]
                a_sku = sku_dev[idx]
                y_b = y_dev[idx]
                m_b = m_dev[idx]

                cur_bsz = z_1.shape[0]
                z_0 = torch.randn(z_1.shape, generator=gen, device=self.device, dtype=torch.float32)
                t = torch.rand((cur_bsz,), generator=gen, device=self.device, dtype=torch.float32)
                z_t = (1.0 - t.unsqueeze(-1)) * z_0 + t.unsqueeze(-1) * z_1
                target_v = z_1 - z_0

                sku_mask = self.hole_dropout.sample(a_sku, generator=gen)
                cfg_uncond = torch.rand((cur_bsz,), generator=gen, device=self.device) < cfg_drop_prob

                optimizer.zero_grad(set_to_none=True)
                pred_v = self.model(
                    z_t, t, c_m, self.sku_feats, sku_mask, y_b, m_b, cfg_uncond
                )
                loss = F.mse_loss(pred_v, target_v)
                loss.backward()
                if self.config.grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
                optimizer.step()
                self._update_ema()

                epoch_loss_sum += float(loss.item()) * cur_bsz
                epoch_items += cur_bsz

            scheduler.step()
            tr_loss = epoch_loss_sum / max(epoch_items, 1)
            train_losses.append(tr_loss)
            lrs.append(float(optimizer.param_groups[0]["lr"]))

            if val_dataset is not None and len(val_dataset) > 0:
                val_metrics = self.evaluate(val_dataset, eval_model=self.ema_model)
                v_loss = val_metrics["val_loss"]
                v_feas = val_metrics["val_feas_loss"]
            else:
                v_loss = tr_loss
                v_feas = tr_loss

            val_losses.append(v_loss)
            val_feas_losses.append(v_feas)

            if v_loss < best_val:
                best_val = v_loss
                best_epoch = epoch
                best_state = {
                    k: v.detach().cpu().clone() for k, v in self.ema_model.state_dict().items()
                }

        self._best_ema_state = best_state
        self.ema_model.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
        self.ema_model.eval()

        wall_s = time.perf_counter() - t0
        return {
            "epochs": epochs,
            "train_loss": train_losses,
            "val_loss": val_losses,
            "val_feas_loss": val_feas_losses,
            "lr": lrs,
            "best_epoch": best_epoch,
            "best_val_loss": best_val,
            "final_train_loss": train_losses[-1] if train_losses else 0.0,
            "wall_time_s": wall_s,
            "param_count": self.model.num_parameters(),
        }

    def fit(
        self,
        train_dataset: Stage0FlowDataset,
        val_dataset: Stage0FlowDataset | None = None,
        checkpoint_path: str | Path | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Train Stage C CFM model on `train` split and save best EMA checkpoint by `val` MSE."""
        torch.manual_seed(self.config.seed)
        history = self._run_epochs(
            z_1_pool=train_dataset.z_1,
            c_pool=train_dataset.c_mission,
            sku_pool=train_dataset.active_sku_idx,
            y_pool=train_dataset.y_feas,
            m_pool=train_dataset.m_safe_tanh,
            sample_probs=train_dataset.sample_weights,
            epochs=self.config.epochs,
            samples_per_epoch=len(train_dataset),
            batch_size=self.config.batch_size,
            lr=self.config.lr,
            eta_min=self.config.eta_min,
            cfg_drop_prob=self.config.cfg_drop_prob,
            val_dataset=val_dataset,
            seed_base=self.config.seed,
        )

        meta: dict[str, Any] = {
            "schema_id": train_dataset.schema.schema_id,
            "catalog_stats": self.catalog_table.export_stats(),
            "mission_bounds": {k: list(v) for k, v in train_dataset.mission_bounds.items()},
            "train_config": self.config.to_dict(),
            "train_history_summary": {
                "best_epoch": history["best_epoch"],
                "best_val_loss": history["best_val_loss"],
                "final_train_loss": history["final_train_loss"],
                "wall_time_s": history["wall_time_s"],
                "param_count": history["param_count"],
            },
            "host_provenance": HostProvenance.capture().model_dump(),
        }
        if extra_metadata:
            meta.update(extra_metadata)
        self.ema_model.metadata = dict(meta)
        self.model.metadata = dict(meta)

        if checkpoint_path is not None:
            self.ema_model.save_checkpoint(checkpoint_path, metadata=meta)

        return history

    def finetune_cegis(
        self,
        new_data: Stage0FlowDataset | pd.DataFrame,
        replay_dataset: Stage0FlowDataset,
        epochs: int | None = None,
        lr: float | None = None,
        batch_size: int | None = None,
        cfg_drop_prob: float | None = None,
        val_dataset: Stage0FlowDataset | None = None,
        samples_per_epoch: int | None = None,
        checkpoint_path: str | Path | None = None,
        seed_offset: int = 5000,
    ) -> dict[str, Any]:
        """Fine-tune Stage C on a 50/50 mix of newly falsified counterexamples/winners + Stage 0 replay."""
        if isinstance(new_data, pd.DataFrame):
            new_ds = Stage0FlowDataset(
                df=new_data,
                schema=replay_dataset.schema,
                mission_bounds=replay_dataset.mission_bounds,
                catalog_table=self.catalog_table,
                split=None,
            )
        else:
            new_ds = new_data

        if len(new_ds) == 0:
            raise ValueError("finetune_cegis received zero valid finite rows in new_data.")

        # Start fine-tuning from best EMA weights so prior training gains are preserved
        self.model.load_state_dict(self.ema_model.state_dict())

        ft_epochs = epochs if epochs is not None else self.config.cegis_epochs
        ft_lr = lr if lr is not None else self.config.cegis_lr
        ft_drop = cfg_drop_prob if cfg_drop_prob is not None else self.config.cfg_drop_prob
        ft_bsz = batch_size if batch_size is not None else min(self.config.batch_size, 256)

        w_new = new_ds.sample_weights.to(torch.float64)
        w_new = 0.5 * w_new / w_new.sum().clamp(min=1e-12)
        if len(replay_dataset) > 0:
            w_rep = replay_dataset.sample_weights.to(torch.float64)
            w_rep = 0.5 * w_rep / w_rep.sum().clamp(min=1e-12)
            z_1_pool = torch.cat([new_ds.z_1, replay_dataset.z_1], dim=0)
            c_pool = torch.cat([new_ds.c_mission, replay_dataset.c_mission], dim=0)
            sku_pool = torch.cat([new_ds.active_sku_idx, replay_dataset.active_sku_idx], dim=0)
            y_pool = torch.cat([new_ds.y_feas, replay_dataset.y_feas], dim=0)
            m_pool = torch.cat([new_ds.m_safe_tanh, replay_dataset.m_safe_tanh], dim=0)
            probs = torch.cat([w_new, w_rep], dim=0)
        else:
            z_1_pool = new_ds.z_1
            c_pool = new_ds.c_mission
            sku_pool = new_ds.active_sku_idx
            y_pool = new_ds.y_feas
            m_pool = new_ds.m_safe_tanh
            probs = w_new / w_new.sum().clamp(min=1e-12)

        if samples_per_epoch is None:
            if len(replay_dataset) > 0:
                n_epoch = max(min(len(new_ds) * 16, 4096), min(len(replay_dataset), 4096))
            else:
                n_epoch = len(new_ds)
        else:
            n_epoch = int(samples_per_epoch)

        history = self._run_epochs(
            z_1_pool=z_1_pool,
            c_pool=c_pool,
            sku_pool=sku_pool,
            y_pool=y_pool,
            m_pool=m_pool,
            sample_probs=probs,
            epochs=ft_epochs,
            samples_per_epoch=n_epoch,
            batch_size=min(ft_bsz, max(n_epoch, 1)),
            lr=ft_lr,
            eta_min=min(ft_lr * 0.1, self.config.eta_min),
            cfg_drop_prob=ft_drop,
            val_dataset=val_dataset,
            seed_base=self.config.seed + int(seed_offset),
        )
        history["n_new"] = len(new_ds)
        history["n_replay"] = len(replay_dataset)

        meta_base: dict[str, Any] = {}
        if "schema_id" not in self.ema_model.metadata:
            meta_base["schema_id"] = replay_dataset.schema.schema_id
        if "catalog_stats" not in self.ema_model.metadata:
            meta_base["catalog_stats"] = self.catalog_table.export_stats()
        if "mission_bounds" not in self.ema_model.metadata:
            meta_base["mission_bounds"] = {
                k: list(v) for k, v in replay_dataset.mission_bounds.items()
            }
        meta_base["cegis_finetune_summary"] = {
            "epochs": ft_epochs,
            "lr": ft_lr,
            "n_new": len(new_ds),
            "n_replay": len(replay_dataset),
            "best_val_loss": history["best_val_loss"],
            "wall_time_s": history["wall_time_s"],
        }
        meta_base["host_provenance"] = HostProvenance.capture().model_dump()
        self.ema_model.metadata.update(meta_base)
        self.model.metadata.update(meta_base)

        if checkpoint_path is not None:
            self.ema_model.save_checkpoint(checkpoint_path, metadata=meta_base)
        return history
