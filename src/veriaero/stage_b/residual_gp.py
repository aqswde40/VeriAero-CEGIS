"""Domain-agnostic ARD Matern-5/2 residual GP ensemble with Dirac-0 gating.

Models multi-fidelity residuals ``r(s_snap) = y_H1(s_snap) - y_L(s_snap)`` over
continuous snapped feature vectors ``DesignIR.x_norm in [0, 1]^d`` using CPU
float64 ``SingleTaskGP`` with BoTorch dim-scaled lengthscale priors.
Channels with identically zero residuals skip GP fitting ("Dirac-0" channels)
to prevent ``Standardize(m=1)`` numerical noise amplification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Sequence
import warnings

from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from botorch.models.utils.gpytorch_modules import get_covar_module_with_dim_scaled_prior
from gpytorch.kernels import ScaleKernel
from gpytorch.mlls import ExactMarginalLogLikelihood
import numpy as np
import torch


def _build_matern52_ard_gp(train_x: torch.Tensor, train_y: torch.Tensor) -> SingleTaskGP:
    """Construct a CPU float64 ARD Matern-5/2 GP with Standardized outcomes."""
    dim = int(train_x.shape[-1])
    base_covar = get_covar_module_with_dim_scaled_prior(
        ard_num_dims=dim,
        use_rbf_kernel=False,
    )
    covar_module = ScaleKernel(base_covar)
    return SingleTaskGP(
        train_X=train_x,
        train_Y=train_y,
        covar_module=covar_module,
        outcome_transform=Standardize(m=1),
    )


@dataclass
class ResidualChannel:
    """Single fitted residual GP or zero-variance Dirac-0 placeholder."""

    name: str
    is_dirac_zero: bool = True
    model: SingleTaskGP | None = None
    constant_value: float = 0.0
    n_train: int = 0
    residual_std: float = 0.0
    residual_max_abs: float = 0.0
    fit_status: str = "dirac_zero"


@dataclass
class ResidualGPEnsemble:
    """Multi-channel residual surrogate ``y_H1(s_snap) - y_L(s_snap)``."""

    dim: int
    zero_tol: float = 1e-10
    warmstart_maxiter: int = 40
    channels: dict[str, ResidualChannel] = field(default_factory=dict)
    _state_cache: dict[str, dict[str, torch.Tensor]] = field(default_factory=dict)

    def fit(
        self,
        x_snap: np.ndarray | Sequence[Sequence[float]],
        residuals_by_channel: dict[str, Sequence[float]],
    ) -> dict[str, Any]:
        """Fit or update every residual channel on resolved H1-minus-L pairs.

        Returns summary diagnostics (channel modes, training counts, fit statuses).
        """
        x_arr = np.asarray(x_snap, dtype=np.float64)
        if x_arr.ndim != 2 or x_arr.shape[1] != self.dim:
            raise ValueError(
                f"Expected x_snap shape (N, {self.dim}), got {x_arr.shape}"
            )

        self.channels = {}
        summary: dict[str, Any] = {
            "n_samples": int(x_arr.shape[0]),
            "dirac_zero_channels": [],
            "fitted_gp_channels": [],
            "fit_warnings": {},
        }

        for name, vals in residuals_by_channel.items():
            y_arr = np.asarray(vals, dtype=np.float64).reshape(-1)
            finite_mask = np.all(np.isfinite(x_arr), axis=1) & np.isfinite(y_arr)
            x_valid = x_arr[finite_mask]
            y_valid = y_arr[finite_mask]

            if len(y_valid) == 0:
                self.channels[name] = ResidualChannel(
                    name=name,
                    is_dirac_zero=True,
                    n_train=0,
                    fit_status="empty_dirac_zero",
                )
                summary["dirac_zero_channels"].append(name)
                continue

            max_abs = float(np.max(np.abs(y_valid)))
            std_val = float(np.std(y_valid))
            if len(y_valid) < 2 or (max_abs < self.zero_tol and std_val < self.zero_tol):
                const_val = float(np.mean(y_valid)) if max_abs >= self.zero_tol else 0.0
                self.channels[name] = ResidualChannel(
                    name=name,
                    is_dirac_zero=True,
                    constant_value=const_val,
                    n_train=int(len(y_valid)),
                    residual_std=std_val,
                    residual_max_abs=max_abs,
                    fit_status="dirac_zero",
                )
                summary["dirac_zero_channels"].append(name)
                continue

            # Tiny spread above 1e-10 relative to zero_tol is still handled by GP;
            # degenerate constant non-zero series gets deterministic constant fallback.
            if std_val < self.zero_tol:
                self.channels[name] = ResidualChannel(
                    name=name,
                    is_dirac_zero=True,
                    constant_value=float(np.mean(y_valid)),
                    n_train=int(len(y_valid)),
                    residual_std=std_val,
                    residual_max_abs=max_abs,
                    fit_status="constant_fallback",
                )
                summary["dirac_zero_channels"].append(name)
                continue

            train_x = torch.as_tensor(x_valid, dtype=torch.float64, device="cpu")
            train_y = torch.as_tensor(
                y_valid[:, None], dtype=torch.float64, device="cpu"
            )
            gp = _build_matern52_ard_gp(train_x, train_y)
            prev_state = self._state_cache.get(name)
            fit_status = "fresh_fit"
            if prev_state is not None:
                try:
                    gp.load_state_dict(prev_state, strict=False)
                    fit_status = "warm_start"
                except Exception:
                    fit_status = "fresh_fit_reload_err"

            mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
            opt_opts = (
                {"options": {"maxiter": int(self.warmstart_maxiter)}}
                if fit_status == "warm_start"
                else None
            )
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    if opt_opts is not None:
                        fit_gpytorch_mll(mll, optimizer_kwargs=opt_opts)
                    else:
                        fit_gpytorch_mll(mll)
                gp.eval()
                self._state_cache[name] = {
                    k: v.detach().clone()
                    for k, v in gp.state_dict().items()
                    if not k.startswith(("train_", "outcome_transform._"))
                }
            except Exception as exc:
                # Fallback to fresh un-warmstarted fit, then un-fitted prior if still unstable.
                fit_status = f"fallback_{type(exc).__name__}"
                summary["fit_warnings"][name] = str(exc)
                gp = _build_matern52_ard_gp(train_x, train_y)
                try:
                    mll_fresh = ExactMarginalLogLikelihood(gp.likelihood, gp)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        fit_gpytorch_mll(mll_fresh, optimizer_kwargs={"options": {"maxiter": 25}})
                except Exception:
                    pass
                gp.eval()

            self.channels[name] = ResidualChannel(
                name=name,
                is_dirac_zero=False,
                model=gp,
                n_train=int(len(y_valid)),
                residual_std=std_val,
                residual_max_abs=max_abs,
                fit_status=fit_status,
            )
            summary["fitted_gp_channels"].append(name)

        return summary

    def predict(
        self, x_snap: np.ndarray | Sequence[Sequence[float]]
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Return posterior ``(means, stds)`` for every channel as float64 1-D arrays."""
        x_arr = np.asarray(x_snap, dtype=np.float64)
        if x_arr.ndim != 2 or x_arr.shape[1] != self.dim:
            raise ValueError(f"Expected x_snap shape (K, {self.dim}), got {x_arr.shape}")
        n = int(x_arr.shape[0])
        x_t = torch.as_tensor(x_arr, dtype=torch.float64, device="cpu")

        means: dict[str, np.ndarray] = {}
        stds: dict[str, np.ndarray] = {}
        with torch.no_grad():
            for name, ch in self.channels.items():
                if ch.is_dirac_zero or ch.model is None:
                    means[name] = np.full(n, ch.constant_value, dtype=np.float64)
                    stds[name] = np.zeros(n, dtype=np.float64)
                else:
                    try:
                        post = ch.model.posterior(x_t)
                        mean_np = post.mean.squeeze(-1).cpu().numpy()
                        var_np = post.variance.squeeze(-1).clamp_min(0.0).cpu().numpy()
                        means[name] = np.asarray(mean_np, dtype=np.float64)
                        stds[name] = np.sqrt(np.asarray(var_np, dtype=np.float64))
                    except Exception:
                        means[name] = np.full(n, ch.constant_value, dtype=np.float64)
                        stds[name] = np.full(n, max(ch.residual_std, 1e-6), dtype=np.float64)
        return means, stds

    def sample_posterior(
        self,
        x_snap: np.ndarray | Sequence[Sequence[float]],
        rng: np.random.Generator | None = None,
    ) -> dict[str, np.ndarray]:
        """Draw one coherent posterior realization per channel for Thompson Sampling."""
        x_arr = np.asarray(x_snap, dtype=np.float64)
        if x_arr.ndim != 2 or x_arr.shape[1] != self.dim:
            raise ValueError(f"Expected x_snap shape (K, {self.dim}), got {x_arr.shape}")
        n = int(x_arr.shape[0])
        x_t = torch.as_tensor(x_arr, dtype=torch.float64, device="cpu")
        local_rng = rng if rng is not None else np.random.default_rng()

        samples: dict[str, np.ndarray] = {}
        seed_val = int(local_rng.integers(0, 2**31 - 1))
        with torch.no_grad():
            for idx, (name, ch) in enumerate(self.channels.items()):
                if ch.is_dirac_zero or ch.model is None:
                    samples[name] = np.full(n, ch.constant_value, dtype=np.float64)
                    continue
                torch.manual_seed((seed_val + 1009 * idx) & 0x7FFFFFFF)
                try:
                    post = ch.model.posterior(x_t)
                    draw = post.rsample(sample_shape=torch.Size([1])).squeeze(0).squeeze(-1)
                    draw_np = np.asarray(draw.cpu().numpy(), dtype=np.float64)
                    if not np.all(np.isfinite(draw_np)):
                        raise FloatingPointError("Non-finite posterior rsample")
                    samples[name] = draw_np
                except Exception:
                    # Independent normal jitter fallback when covariance matrix is ill-conditioned
                    means, stds = self.predict(x_arr)
                    m = means[name]
                    s = np.maximum(stds[name], 1e-9 if math.isfinite(ch.residual_std) else 0.0)
                    samples[name] = m + local_rng.normal(0.0, 1.0, size=n) * s
        return samples
