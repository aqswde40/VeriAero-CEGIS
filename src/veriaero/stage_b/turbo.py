"""Domain-agnostic Multi-TR Augmented Tchebycheff Constrained ParEGO-TuRBO.

Searches over ``ProblemSchema`` active dimensions, snaps candidates via
``schema.snap_design(...)`` into ``s_snap`` (``DesignIR.x_norm``), screens
quickly on a cheap ``DisciplineOracle`` (Tier L), models ``y_H1 - y_L``
residuals via ``ResidualGPEnsemble``, and optimizes batches over ``K_tr``
local Trust Regions using either Constrained Thompson Sampling (``cts``) or
Constrained Scalarized LogEI (``qlogei``).

Contains ZERO domain-specific equations or physics/solver imports.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
import hashlib
import math
import multiprocessing
import time
from typing import Any, Callable, Literal, Mapping, Sequence

from botorch.utils.multi_objective.hypervolume import Hypervolume
import numpy as np
from pydantic import BaseModel, Field
from scipy.stats.qmc import Sobol
import torch

from veriaero.contracts.credibility import (
    CredibilityEvidenceCard,
    boltzmann_softmax_proximity,
)
from veriaero.contracts.schema import DesignIR, DisciplineOracle, ProblemSchema
from veriaero.contracts.types import BudgetLedger, EvalResult, OracleTier, SolverStatus
from veriaero.stage_b.residual_gp import ResidualGPEnsemble

_H1_WORKER_ORACLE: DisciplineOracle | None = None


def _init_h1_worker(factory: Callable[[], DisciplineOracle]) -> None:
    global _H1_WORKER_ORACLE
    _H1_WORKER_ORACLE = factory()


def _eval_h1_worker(
    task: tuple[DesignIR, dict[str, float]],
) -> tuple[EvalResult, float]:
    assert _H1_WORKER_ORACLE is not None
    ir, scenario = task
    t0 = time.perf_counter()
    res = _H1_WORKER_ORACLE.evaluate(ir, scenario=scenario, ledger=None)
    return res, float(time.perf_counter() - t0)


def design_snap_key(ir: DesignIR, decimals: int = 6) -> str:
    """Deterministic key identifying a snapped design vector + selected SKUs."""
    rounded = [round(float(v), decimals) for v in ir.x_norm]
    skus = sorted((str(k), str(v)) for k, v in ir.selected_skus.items())
    raw = f"{rounded}|{skus}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()


def compute_schema_hypervolume(
    objectives_list: Sequence[Mapping[str, float]],
    schema: ProblemSchema,
) -> float:
    """Compute exact multi-objective Hypervolume using ``schema.objectives`` specs."""
    if not objectives_list or not schema.objectives:
        return 0.0

    ref_vals: list[float] = []
    max_mat = np.zeros((len(objectives_list), len(schema.objectives)), dtype=np.float64)
    for m, obj in enumerate(schema.objectives):
        sign = 1.0 if obj.sense == "maximize" else -1.0
        ref = obj.hv_ref_point if obj.hv_ref_point is not None else 0.0
        ref_vals.append(sign * float(ref))
        for i, row in enumerate(objectives_list):
            max_mat[i, m] = sign * float(row.get(obj.name, float("-inf")))

    ref_arr = np.asarray(ref_vals, dtype=np.float64)
    valid = np.all(np.isfinite(max_mat), axis=1) & np.all(max_mat > ref_arr[None, :], axis=1)
    if not np.any(valid):
        return 0.0

    pts = torch.as_tensor(max_mat[valid], dtype=torch.float64, device="cpu")
    hv = Hypervolume(ref_point=torch.as_tensor(ref_arr, dtype=torch.float64, device="cpu"))
    return float(hv.compute(pts))


def extract_pareto_indices(
    objectives_list: Sequence[Mapping[str, float]],
    schema: ProblemSchema,
) -> list[int]:
    """Return indices of non-dominated points (strict maximization after sense flip)."""
    if not objectives_list or not schema.objectives:
        return []
    n = len(objectives_list)
    m_dim = len(schema.objectives)
    mat = np.zeros((n, m_dim), dtype=np.float64)
    for m, obj in enumerate(schema.objectives):
        sign = 1.0 if obj.sense == "maximize" else -1.0
        for i, row in enumerate(objectives_list):
            mat[i, m] = sign * float(row.get(obj.name, float("-inf")))

    pareto: list[int] = []
    for i in range(n):
        if not np.all(np.isfinite(mat[i])):
            continue
        dominated = False
        for j in range(n):
            if i == j or not np.all(np.isfinite(mat[j])):
                continue
            if np.all(mat[j] >= mat[i]) and np.any(mat[j] > mat[i]):
                dominated = True
                break
        if not dominated:
            pareto.append(i)
    return pareto


def objectives_to_min_matrix(
    objectives_list: Sequence[Mapping[str, float]],
    schema: ProblemSchema,
) -> np.ndarray:
    """Convert objective dicts to minimization numpy array shape ``(N, M)``."""
    n = len(objectives_list)
    m_dim = len(schema.objectives)
    mat = np.zeros((n, m_dim), dtype=np.float64)
    for m, obj in enumerate(schema.objectives):
        sign = -1.0 if obj.sense == "maximize" else 1.0
        for i, row in enumerate(objectives_list):
            mat[i, m] = sign * float(row.get(obj.name, 0.0))
    return mat


def compute_tchebycheff_utility(
    obj_min_mat: np.ndarray,
    weights: np.ndarray,
    ref_low: np.ndarray,
    ref_span: np.ndarray,
    rho: float = 0.05,
) -> np.ndarray:
    """Augmented Tchebycheff scalar utility to MAXIMIZE (negative cost)."""
    norm = (obj_min_mat - ref_low[None, :]) / np.maximum(ref_span[None, :], 1e-9)
    weighted = norm * weights[None, :]
    tcheby = np.max(weighted, axis=1) + rho * np.sum(weighted, axis=1)
    return -tcheby


def _constraint_arrays(
    con_dicts: Sequence[Mapping[str, float]],
    schema: ProblemSchema,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(values [N, C], tolerances [C], scales [C])``."""
    n = len(con_dicts)
    c_dim = len(schema.constraints)
    vals = np.zeros((n, c_dim), dtype=np.float64)
    tols = np.array([float(c.tolerance) for c in schema.constraints], dtype=np.float64)
    scales = np.array(
        [max(float(c.m_safe_scale), 1e-9) for c in schema.constraints],
        dtype=np.float64,
    )
    for j, con in enumerate(schema.constraints):
        for i, row in enumerate(con_dicts):
            vals[i, j] = float(row.get(con.name, 0.0))
    return vals, tols, scales


def _log_normal_ei(best_u: float, mean_u: np.ndarray, std_u: np.ndarray) -> np.ndarray:
    """Numerically stable log(EI(mean_u, std_u; best_u)) for maximization."""
    out = np.full_like(mean_u, -50.0, dtype=np.float64)
    pos = std_u > 1e-12
    if np.any(pos):
        z_t = torch.as_tensor((mean_u[pos] - best_u) / std_u[pos], dtype=torch.float64)
        log_cdf = torch.special.log_ndtr(z_t)
        log_pdf = -0.5 * z_t.square() - 0.5 * math.log(2.0 * math.pi)
        # log(std * (z * Phi(z) + phi(z))) using logaddexp / asymptotic tail for z << 0
        ei_direct = torch.log(
            torch.clamp(
                z_t * torch.exp(log_cdf) + torch.exp(log_pdf),
                min=1e-300,
            )
        )
        # Asymptotic tail for very negative z avoids underflow: log(phi(z)/z^2)
        asym = log_pdf - 2.0 * torch.log(torch.clamp(-z_t, min=1.0))
        use_asym = z_t < -15.0
        log_h = torch.where(use_asym, asym, ei_direct)
        out[pos] = np.log(std_u[pos]) + log_h.cpu().numpy()

    det_imp = (~pos) & (mean_u > best_u)
    if np.any(det_imp):
        out[det_imp] = np.log(np.maximum(mean_u[det_imp] - best_u, 1e-12))
    return out


class StageBConfig(BaseModel):
    """Configuration for domain-agnostic Multi-TR ParEGO-TuRBO."""

    total_h1_budget: int = Field(default=80, ge=4)
    n_init_h1: int = Field(default=16, ge=2)
    batch_size: int = Field(default=4, ge=1)
    n_trust_regions: int = Field(default=4, ge=1)
    acqf: Literal["cts", "qlogei"] = "cts"
    n_stage_c_seeds: int = Field(default=120, ge=0)
    n_cand_per_tr: int = Field(default=96, ge=8)
    tcheby_rho: float = Field(default=0.05, ge=0.0)
    l_init: float = Field(default=0.8, gt=0.0, le=2.0)
    l_min: float = Field(default=0.5**6, gt=0.0)
    l_max: float = Field(default=1.6, gt=0.0)
    succ_tol: int = Field(default=3, ge=1)
    fail_tol: int = Field(default=4, ge=1)
    zero_tol: float = Field(default=1e-10, ge=0.0)
    warmstart_maxiter: int = Field(default=40, ge=5)
    qlogei_mc_samples: int = Field(default=64, ge=8)
    seed: int = 42
    workers: int = Field(default=1, ge=1)
    tie_break_policy: Literal["cost", "mass", "headroom", "sku_id"] = "cost"
    rotate_tie_policies: bool = True
    allowed_origins: set[str] | None = None
    excluded_skus: set[str] | None = None
    override_skus: dict[str, str] | None = None
    anchor_h1_x_norm: np.ndarray | None = None

    model_config = {"arbitrary_types_allowed": True}


@dataclass
class TrustRegionState:
    """Single TuRBO trust region state over normalized ``[0, 1]^d``."""

    tr_id: int
    center_norm: np.ndarray
    length: float = 0.8
    succ_count: int = 0
    fail_count: int = 0
    best_m_safe: float = float("-inf")
    best_is_feasible: bool = False
    n_restarts: int = 0


@dataclass
class ArchiveRecord:
    """Single H1 evaluation record tracked inside Stage B."""

    eval_idx: int
    batch_idx: int
    tr_id: int
    ir: DesignIR
    snap_key: str
    res_l: EvalResult
    res_h1: EvalResult
    h1_elapsed_s: float
    is_resolved: bool
    is_feasible: bool
    m_safe_h1: float


@dataclass
class StageBResult:
    """Complete verified Stage B optimization outcome."""

    archive: list[ArchiveRecord]
    pareto_designs: list[DesignIR]
    pareto_results: list[EvalResult]
    pareto_objectives: list[dict[str, float]]
    hypervolume: float
    feasible_count: int
    resolved_count: int
    unresolved_count: int
    ledger_h1: BudgetLedger
    ledger_l: BudgetLedger
    credibility_cards: list[CredibilityEvidenceCard]
    gp_diagnostics: dict[str, Any]
    wall_s: float
    convergence_curve: list[dict[str, Any]] = field(default_factory=list)
    tr_events: list[dict[str, Any]] = field(default_factory=list)

    def all_feasible_designs(self) -> list[DesignIR]:
        return [r.ir for r in self.archive if r.is_feasible]

    def summary_dict(self) -> dict[str, Any]:
        return {
            "total_h1_calls": self.ledger_h1.total_calls(),
            "resolved_count": self.resolved_count,
            "feasible_count": self.feasible_count,
            "unresolved_count": self.unresolved_count,
            "pareto_count": len(self.pareto_designs),
            "hypervolume": float(self.hypervolume),
            "total_l_calls": self.ledger_l.total_calls(),
            "wall_s": float(self.wall_s),
            "gp_dirac_channels": self.gp_diagnostics.get("dirac_zero_channels", []),
            "gp_fitted_channels": self.gp_diagnostics.get("fitted_gp_channels", []),
        }


class StageBOptimizer:
    """Domain-agnostic Multi-TR Augmented Tchebycheff Constrained ParEGO-TuRBO."""

    def __init__(
        self,
        schema: ProblemSchema,
        tier_l_oracle: DisciplineOracle,
        tier_h1_oracle: DisciplineOracle,
        config: StageBConfig | None = None,
        stage_c_sampler: Any | None = None,
        h1_oracle_factory: Callable[[], DisciplineOracle] | None = None,
    ) -> None:
        self.schema = schema
        self.tier_l_oracle = tier_l_oracle
        self.tier_h1_oracle = tier_h1_oracle
        self.config = config or StageBConfig()
        self.stage_c_sampler = stage_c_sampler
        self.h1_oracle_factory = h1_oracle_factory
        self._active_indices = self.schema.active_variable_indices()
        self._residual_gp = ResidualGPEnsemble(
            dim=self.schema.dim,
            zero_tol=self.config.zero_tol,
            warmstart_maxiter=self.config.warmstart_maxiter,
        )

    def _snap_from_norm(
        self,
        u_vec: np.ndarray,
        design_id: str,
        tie_break_policy: Literal["cost", "mass", "headroom", "sku_id"] = "cost",
        unbiased_ints: bool = False,
    ) -> DesignIR:
        raw_x = self.schema.denormalize(
            np.clip(u_vec, 0.0, 1.0), unbiased_ints=unbiased_ints
        )
        return self.schema.snap_design(
            raw_x,
            design_id=design_id,
            allowed_origins=self.config.allowed_origins,
            excluded_skus=self.config.excluded_skus,
            override_skus=self.config.override_skus,
            tie_break_policy=tie_break_policy,
        )

    def _generate_seed_pool(
        self,
        scenario: dict[str, float],
        rng: np.random.Generator,
        extra_seeds: Sequence[DesignIR] | None = None,
        ledger_l: BudgetLedger | None = None,
    ) -> list[tuple[DesignIR, EvalResult]]:
        """Build deduplicated, Tier-L-evaluated initial seed pool."""
        candidates: list[DesignIR] = []
        if extra_seeds:
            candidates.extend(extra_seeds)

        n_c = int(self.config.n_stage_c_seeds)
        if self.stage_c_sampler is not None and n_c > 0:
            strata = [(0.02, 1.0), (0.05, 1.5), (0.15, 2.0), (0.30, 2.0)]
            if n_c >= 16:
                per_stratum = max(1, n_c // len(strata))
                counts = [per_stratum] * len(strata)
                counts[-1] += n_c - sum(counts)
                for s_idx, ((m_tgt, w_cfg), count_s) in enumerate(zip(strata, counts)):
                    try:
                        c_designs, _ = self.stage_c_sampler.sample_designs(
                            schema=self.schema,
                            scenario=scenario,
                            n_samples=count_s,
                            allowed_origins=self.config.allowed_origins,
                            excluded_skus=self.config.excluded_skus,
                            tie_break_policy=self.config.tie_break_policy,
                            rotate_tie_policies=self.config.rotate_tie_policies,
                            m_target=m_tgt,
                            w=w_cfg,
                            seed=int(self.config.seed) + s_idx * 101,
                            design_prefix=f"stageb_c_s{s_idx}",
                        )
                    except TypeError:
                        c_designs, _ = self.stage_c_sampler.sample_designs(
                            schema=self.schema,
                            scenario=scenario,
                            n_samples=count_s,
                            allowed_origins=self.config.allowed_origins,
                            excluded_skus=self.config.excluded_skus,
                            tie_break_policy=self.config.tie_break_policy,
                            rotate_tie_policies=self.config.rotate_tie_policies,
                            seed=int(self.config.seed) + s_idx * 101,
                            design_prefix=f"stageb_c_s{s_idx}",
                        )
                    candidates.extend(c_designs)
            else:
                c_designs, _ = self.stage_c_sampler.sample_designs(
                    schema=self.schema,
                    scenario=scenario,
                    n_samples=n_c,
                    allowed_origins=self.config.allowed_origins,
                    excluded_skus=self.config.excluded_skus,
                    tie_break_policy=self.config.tie_break_policy,
                    rotate_tie_policies=self.config.rotate_tie_policies,
                    seed=int(self.config.seed),
                    design_prefix="stageb_c_seed",
                )
                candidates.extend(c_designs)

        # Always add Sobol diversity seeds so cold-start works without Stage C too
        n_sobol = max(self.config.n_init_h1 * 2, 16)
        sobol = Sobol(d=len(self._active_indices), scramble=True, seed=int(self.config.seed) + 17)
        u_act = sobol.random_base2(
            m=max(1, int(math.ceil(math.log2(max(2, n_sobol)))))
        )[:n_sobol]
        base_u = self.schema.normalize(self.schema.baseline_vector())
        policies: tuple[Literal["cost", "mass", "headroom", "sku_id"], ...] = (
            "cost",
            "mass",
            "headroom",
            "sku_id",
        )
        for idx in range(n_sobol):
            u_full = base_u.copy()
            u_full[self._active_indices] = u_act[idx]
            pol = (
                policies[idx % len(policies)]
                if self.config.rotate_tie_policies
                else self.config.tie_break_policy
            )
            candidates.append(
                self._snap_from_norm(
                    u_full,
                    design_id=f"stageb_sobol_seed_{idx:03d}",
                    tie_break_policy=pol,
                    unbiased_ints=True,
                )
            )

        # Evaluate Tier-L and rank seeds: feasible first by m_safe + diversity, then least violation
        seen_keys: set[str] = set()
        screened: list[tuple[DesignIR, EvalResult, float]] = []
        for ir in candidates:
            key = design_snap_key(ir)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            res_l = self.tier_l_oracle.evaluate(ir, scenario=scenario, ledger=ledger_l)
            if res_l.status == SolverStatus.UNRESOLVED_NUMERICAL:
                continue
            m_safe = (
                float(res_l.m_safe)
                if res_l.m_safe is not None and math.isfinite(res_l.m_safe)
                else self.schema.compute_m_safe(res_l.constraints)
            )
            compat_ok = bool(ir.metadata.get("compat_ok", True))
            score = (1000.0 if (res_l.status == SolverStatus.RESOLVED_PASS and compat_ok) else 0.0) + m_safe
            # Slight jitter avoids strict ordering ties among near-identical seeds
            score += float(rng.uniform(-1e-4, 1e-4))
            screened.append((ir, res_l, score))

        screened.sort(key=lambda item: item[2], reverse=True)
        return [(ir, res_l) for ir, res_l, _ in screened]

    def _select_initial_batch(
        self,
        screened: list[tuple[DesignIR, EvalResult]],
        n_init: int,
    ) -> list[tuple[DesignIR, EvalResult]]:
        """Greedily maximize Tier-L Hypervolume coverage + extremes + x_norm diversity."""
        if len(screened) <= n_init:
            return list(screened)

        feas_items = [
            item
            for item in screened
            if item[1].status == SolverStatus.RESOLVED_PASS
            and bool(item[0].metadata.get("compat_ok", True))
        ]
        infeas_items = [
            item
            for item in screened
            if not (
                item[1].status == SolverStatus.RESOLVED_PASS
                and bool(item[0].metadata.get("compat_ok", True))
            )
        ]

        chosen: list[tuple[DesignIR, EvalResult]] = []
        chosen_feas_idx: set[int] = set()

        if feas_items:
            # Restrict greedy HV pass to Pareto frontier + top 48 feasible seeds for speed
            p_feas = extract_pareto_indices(
                [item[1].objectives for item in feas_items], self.schema
            )
            hv_pool_idx = list(dict.fromkeys(p_feas + list(range(min(len(feas_items), 64)))))
            chosen_objs: list[dict[str, float]] = []
            cur_hv = 0.0

            while len(chosen) < n_init and len(chosen_feas_idx) < len(feas_items):
                best_i = -1
                best_gain = 1e-9
                for i in hv_pool_idx:
                    if i in chosen_feas_idx:
                        continue
                    cand_hv = compute_schema_hypervolume(
                        chosen_objs + [feas_items[i][1].objectives], self.schema
                    )
                    gain = cand_hv - cur_hv
                    if gain > best_gain:
                        best_gain = gain
                        best_i = i
                if best_i < 0:
                    break
                chosen_feas_idx.add(best_i)
                chosen.append(feas_items[best_i])
                chosen_objs.append(feas_items[best_i][1].objectives)
                cur_hv += best_gain

            # Fill any remaining slots with per-objective extremes, then x_norm diversity
            for obj in self.schema.objectives:
                if len(chosen) >= n_init:
                    break
                mult = 1.0 if obj.sense == "maximize" else -1.0
                rem = [i for i in range(len(feas_items)) if i not in chosen_feas_idx]
                if not rem:
                    break
                best_ext = max(
                    rem,
                    key=lambda idx: mult * float(feas_items[idx][1].objectives.get(obj.name, float("-inf"))),
                )
                chosen_feas_idx.add(best_ext)
                chosen.append(feas_items[best_ext])

            x_feas = np.array([item[0].x_norm for item in feas_items], dtype=np.float64)
            cand_limit = min(len(feas_items), max(6 * n_init, 64))
            while len(chosen) < n_init and len(chosen_feas_idx) < len(feas_items):
                chosen_x = np.array([item[0].x_norm for item in chosen], dtype=np.float64)
                best_i = -1
                best_d = -1.0
                for i in range(cand_limit):
                    if i in chosen_feas_idx:
                        continue
                    d_min = (
                        float(np.min(np.linalg.norm(chosen_x - x_feas[i][None, :], axis=1)))
                        if len(chosen_x) > 0
                        else 0.0
                    )
                    if d_min > best_d:
                        best_d = d_min
                        best_i = i
                if best_i < 0:
                    break
                chosen_feas_idx.add(best_i)
                chosen.append(feas_items[best_i])

        for item in infeas_items:
            if len(chosen) >= n_init:
                break
            chosen.append(item)
        return chosen[:n_init]

    def _evaluate_h1_batch(
        self,
        batch: list[tuple[DesignIR, EvalResult, int]],
        scenario: dict[str, float],
        ledger_h1: BudgetLedger,
        pool: ProcessPoolExecutor | None,
    ) -> list[tuple[DesignIR, EvalResult, int, EvalResult, float]]:
        """Evaluate ``(ir, res_l, tr_id)`` batch via spawn pool or serial fallback."""
        if pool is not None and len(batch) > 1:
            tasks = [(ir, scenario) for ir, _, _ in batch]
            raw_results = list(pool.map(_eval_h1_worker, tasks))
            out: list[tuple[DesignIR, EvalResult, int, EvalResult, float]] = []
            for (ir, res_l, tr_id), (res_h1, dt_s) in zip(batch, raw_results):
                ledger_h1.debit(res_h1)
                out.append((ir, res_l, tr_id, res_h1, dt_s))
            return out

        out_serial: list[tuple[DesignIR, EvalResult, int, EvalResult, float]] = []
        for ir, res_l, tr_id in batch:
            t0 = time.perf_counter()
            res_h1 = self.tier_h1_oracle.evaluate(ir, scenario=scenario, ledger=None)
            dt_s = float(time.perf_counter() - t0)
            ledger_h1.debit(res_h1)
            out_serial.append((ir, res_l, tr_id, res_h1, dt_s))
        return out_serial

    def _fit_residuals(self, archive: list[ArchiveRecord]) -> dict[str, Any]:
        resolved = [r for r in archive if r.is_resolved]
        if not resolved:
            return {"n_samples": 0, "dirac_zero_channels": [], "fitted_gp_channels": []}

        x_snap = np.array([r.ir.x_norm for r in resolved], dtype=np.float64)
        residuals: dict[str, list[float]] = {}
        for obj in self.schema.objectives:
            residuals[f"obj::{obj.name}"] = [
                float(r.res_h1.objectives.get(obj.name, 0.0))
                - float(r.res_l.objectives.get(obj.name, 0.0))
                for r in resolved
            ]
        for con in self.schema.constraints:
            residuals[f"con::{con.name}"] = [
                float(r.res_h1.constraints.get(con.name, 0.0))
                - float(r.res_l.constraints.get(con.name, 0.0))
                for r in resolved
            ]
        return self._residual_gp.fit(x_snap=x_snap, residuals_by_channel=residuals)

    def _init_trust_regions(
        self, archive: list[ArchiveRecord]
    ) -> list[TrustRegionState]:
        resolved = [r for r in archive if r.is_resolved]
        feas = [r for r in resolved if r.is_feasible]
        pool_recs = feas if feas else resolved
        if not pool_recs:
            pool_recs = archive

        # Rank seeds: highest HV / Pareto diversity for feasible, else highest m_safe
        if feas and len(feas) >= 2:
            pareto_idx = extract_pareto_indices(
                [r.res_h1.objectives for r in feas], self.schema
            )
            ranked = [feas[i] for i in pareto_idx] + [
                r for idx, r in enumerate(feas) if idx not in set(pareto_idx)
            ]
        else:
            ranked = sorted(pool_recs, key=lambda r: r.m_safe_h1, reverse=True)

        # Farthest-point spread across up to n_trust_regions centers
        centers: list[ArchiveRecord] = [ranked[0]]
        used = {0}
        while len(centers) < self.config.n_trust_regions:
            if len(used) < len(ranked):
                cx = np.array([c.ir.x_norm for c in centers], dtype=np.float64)
                best_i = -1
                best_d = -1.0
                for i, rec in enumerate(ranked):
                    if i in used:
                        continue
                    d = float(
                        np.min(np.linalg.norm(cx - np.asarray(rec.ir.x_norm)[None, :], axis=1))
                    )
                    if d > best_d:
                        best_d = d
                        best_i = i
                idx_pick = best_i if best_i >= 0 else 0
                used.add(idx_pick)
                centers.append(ranked[idx_pick])
            else:
                centers.append(ranked[len(centers) % len(ranked)])

        return [
            TrustRegionState(
                tr_id=k,
                center_norm=np.asarray(centers[k].ir.x_norm, dtype=np.float64).copy(),
                length=float(self.config.l_init),
                best_m_safe=float(centers[k].m_safe_h1),
                best_is_feasible=bool(centers[k].is_feasible),
            )
            for k in range(self.config.n_trust_regions)
        ]

    def _propose_tr_candidates(
        self,
        tr: TrustRegionState,
        scenario: dict[str, float],
        rng: np.random.Generator,
        seen_keys: set[str],
        ledger_l: BudgetLedger,
    ) -> list[tuple[DesignIR, EvalResult]]:
        """Sample snapped unique candidates inside TR box & screen on Tier L."""
        d_act = len(self._active_indices)
        prob_perturb = min(20.0 / max(d_act, 1), 1.0)
        lo_box = np.clip(tr.center_norm - 0.5 * tr.length, 0.0, 1.0)
        hi_box = np.clip(tr.center_norm + 0.5 * tr.length, 0.0, 1.0)

        sobol = Sobol(
            d=d_act,
            scramble=True,
            seed=int(rng.integers(0, 2**31 - 1)),
        )
        raw_sobol = sobol.random_base2(
            m=max(1, int(math.ceil(math.log2(max(2, self.config.n_cand_per_tr)))))
        )[: self.config.n_cand_per_tr]

        cands: list[tuple[DesignIR, EvalResult]] = []
        policies: tuple[Literal["cost", "mass", "headroom", "sku_id"], ...] = (
            "cost",
            "mass",
            "headroom",
            "sku_id",
        )
        for i in range(self.config.n_cand_per_tr):
            u_full = tr.center_norm.copy()
            mask = rng.random(d_act) < prob_perturb
            if not np.any(mask):
                mask[int(rng.integers(0, d_act))] = True
            for local_j, full_j in enumerate(self._active_indices):
                if mask[local_j]:
                    u_full[full_j] = lo_box[full_j] + raw_sobol[i, local_j] * (
                        hi_box[full_j] - lo_box[full_j]
                    )

            pol = (
                policies[(tr.tr_id + i) % len(policies)]
                if self.config.rotate_tie_policies
                else self.config.tie_break_policy
            )
            ir = self._snap_from_norm(
                u_full,
                design_id=f"stageb_tr{tr.tr_id}_{i:03d}_{rng.integers(0, 9999):04d}",
                tie_break_policy=pol,
                unbiased_ints=bool(i % 2 == 1),
            )
            key = design_snap_key(ir)
            if key in seen_keys:
                continue
            seen_keys.add(key)

            res_l = self.tier_l_oracle.evaluate(ir, scenario=scenario, ledger=ledger_l)
            if res_l.status == SolverStatus.UNRESOLVED_NUMERICAL:
                continue
            cands.append((ir, res_l))
            if len(cands) >= max(24, self.config.n_cand_per_tr // 2):
                break
        return cands

    def _score_tr_candidates(
        self,
        cands: list[tuple[DesignIR, EvalResult]],
        archive: list[ArchiveRecord],
        rng: np.random.Generator,
        tr_id: int = 0,
    ) -> int:
        """Select best candidate index inside TR using ``cts`` or ``qlogei``."""
        if len(cands) == 1:
            return 0

        resolved = [r for r in archive if r.is_resolved]
        feas = [r for r in resolved if r.is_feasible]
        ref_pool = feas if len(feas) >= 2 else resolved
        ref_mat = objectives_to_min_matrix([r.res_h1.objectives for r in ref_pool], self.schema)
        ref_low = np.min(ref_mat, axis=0)

        hv_ref_min = np.array(
            [
                (-float(o.hv_ref_point) if o.sense == "maximize" else float(o.hv_ref_point))
                if o.hv_ref_point is not None
                else float("-inf")
                for o in self.schema.objectives
            ],
            dtype=np.float64,
        )
        obs_max = np.max(ref_mat, axis=0)
        ref_hi = np.where(np.isfinite(hv_ref_min), np.maximum(obs_max, hv_ref_min), obs_max)
        ref_span = np.maximum(ref_hi - ref_low, 1e-6)

        m_obj = len(self.schema.objectives)
        weights = rng.dirichlet(np.ones(max(m_obj, 1), dtype=np.float64))
        x_cand = np.array([ir.x_norm for ir, _ in cands], dtype=np.float64)

        # Domain-agnostic soft avoidance around previous UNRESOLVED_NUMERICAL pockets
        unres_x = np.array(
            [r.ir.x_norm for r in archive if not r.is_resolved], dtype=np.float64
        )
        if len(unres_x) > 0:
            min_unres_dist = np.min(
                np.linalg.norm(x_cand[:, None, :] - unres_x[None, :, :], axis=2), axis=1
            )
            near_unres = min_unres_dist < 0.08
            if np.all(near_unres):
                near_unres[:] = False
        else:
            near_unres = np.zeros(len(cands), dtype=bool)

        y_l_obj_dicts = [res_l.objectives for _, res_l in cands]
        y_l_con_dicts = [res_l.constraints for _, res_l in cands]
        y_l_con, con_tols, con_scales = _constraint_arrays(y_l_con_dicts, self.schema)

        if self.config.acqf == "cts":
            draws = self._residual_gp.sample_posterior(x_cand, rng=rng)
            sim_obj_dicts: list[dict[str, float]] = []
            for k in range(len(cands)):
                d_obj = {
                    obj.name: float(y_l_obj_dicts[k].get(obj.name, 0.0))
                    + float(draws.get(f"obj::{obj.name}", np.zeros(len(cands)))[k])
                    for obj in self.schema.objectives
                }
                sim_obj_dicts.append(d_obj)
            sim_min_mat = objectives_to_min_matrix(sim_obj_dicts, self.schema)
            u_sim = compute_tchebycheff_utility(
                sim_min_mat, weights, ref_low, ref_span, rho=self.config.tcheby_rho
            )
            # Nudge candidates strictly dominating all hv_ref_points & away from crashes
            has_ref = np.isfinite(hv_ref_min)
            if np.any(has_ref):
                in_hv_box = np.all(
                    sim_min_mat[:, has_ref] < hv_ref_min[None, has_ref], axis=1
                )
                u_sim = u_sim + np.where(in_hv_box, 0.25, 0.0)
            u_sim = u_sim - np.where(near_unres, 0.15, 0.0)

            sim_con = y_l_con.copy()
            for j, con in enumerate(self.schema.constraints):
                sim_con[:, j] += draws.get(f"con::{con.name}", np.zeros(len(cands)))
            compat_pen = np.array(
                [0.0 if ir.metadata.get("compat_ok", True) else 1.0 for ir, _ in cands],
                dtype=np.float64,
            )
            viol = np.sum(
                np.maximum((sim_con - con_tols[None, :]) / con_scales[None, :], 0.0),
                axis=1,
            ) + compat_pen
            feas_mask = viol <= 0.0
            if np.any(feas_mask):
                feas_idx = np.flatnonzero(feas_mask)
                clean_feas = feas_idx[~near_unres[feas_idx]]
                pool_idx = clean_feas if len(clean_feas) > 0 else feas_idx
                if tr_id % 2 == 0:
                    obs_pareto_idx = extract_pareto_indices(
                        [r.res_h1.objectives for r in feas], self.schema
                    )
                    obs_pareto_objs = [feas[i].res_h1.objectives for i in obs_pareto_idx]
                    base_hv = compute_schema_hypervolume(obs_pareto_objs, self.schema)
                    best_k = int(pool_idx[0])
                    best_gain = 1e-9
                    for k_idx in pool_idx:
                        cand_hv = compute_schema_hypervolume(
                            obs_pareto_objs + [sim_obj_dicts[int(k_idx)]], self.schema
                        )
                        gain = cand_hv - base_hv
                        if gain > best_gain:
                            best_gain = gain
                            best_k = int(k_idx)
                    if best_gain > 1e-9:
                        return best_k
                return int(pool_idx[int(np.argmax(u_sim[pool_idx]))])
            # Infeasible across posterior draw: pick lowest total normalized violation
            viol_pen = viol + np.where(near_unres, 0.25, 0.0)
            return int(np.argmin(viol_pen))

        # qLogEI: Scalarized LogEI + independent Log Probability of Feasibility
        means, stds = self._residual_gp.predict(x_cand)
        if feas:
            feas_mat = objectives_to_min_matrix([r.res_h1.objectives for r in feas], self.schema)
            best_u = float(
                np.max(
                    compute_tchebycheff_utility(
                        feas_mat, weights, ref_low, ref_span, rho=self.config.tcheby_rho
                    )
                )
            )
        else:
            best_u = float("-inf")

        # Propagate objective posterior uncertainty through nonlinear Tchebycheff scalarization
        n_cand = len(cands)
        s_mc = int(self.config.qlogei_mc_samples)
        u_mc = np.zeros((s_mc, n_cand), dtype=np.float64)
        mu_obj_mat = np.zeros((n_cand, m_obj), dtype=np.float64)
        sd_obj_mat = np.zeros((n_cand, m_obj), dtype=np.float64)
        for m, obj in enumerate(self.schema.objectives):
            sign_min = -1.0 if obj.sense == "maximize" else 1.0
            base_val = np.array(
                [float(d.get(obj.name, 0.0)) for d in y_l_obj_dicts], dtype=np.float64
            )
            mu_r = means.get(f"obj::{obj.name}", np.zeros(n_cand))
            sd_r = stds.get(f"obj::{obj.name}", np.zeros(n_cand))
            mu_obj_mat[:, m] = sign_min * (base_val + mu_r)
            sd_obj_mat[:, m] = sd_r

        eps = rng.normal(0.0, 1.0, size=(s_mc, n_cand, m_obj))
        for s in range(s_mc):
            sample_min = mu_obj_mat + eps[s] * sd_obj_mat
            u_mc[s] = compute_tchebycheff_utility(
                sample_min, weights, ref_low, ref_span, rho=self.config.tcheby_rho
            )
        u_mean = np.mean(u_mc, axis=0)
        u_std = np.std(u_mc, axis=0)

        if math.isfinite(best_u):
            log_ei = _log_normal_ei(best_u, u_mean, u_std)
        else:
            # Before any feasible design exists, reward utility weakly alongside feasibility
            log_ei = 0.05 * u_mean

        log_pof = np.zeros(n_cand, dtype=np.float64)
        for j, con in enumerate(self.schema.constraints):
            mu_c = y_l_con[:, j] + means.get(f"con::{con.name}", np.zeros(n_cand))
            sd_c = stds.get(f"con::{con.name}", np.zeros(n_cand))
            det = sd_c <= 1e-12
            if np.any(det):
                over = np.maximum((mu_c[det] - con_tols[j]) / con_scales[j], 0.0)
                log_pof[det] += np.where(over <= 0.0, 0.0, -50.0 * over - 2.0)
            if np.any(~det):
                z_f = torch.as_tensor(
                    (con_tols[j] - mu_c[~det]) / sd_c[~det], dtype=torch.float64
                )
                log_pof[~det] += torch.special.log_ndtr(z_f).cpu().numpy()

        for k, (ir, _) in enumerate(cands):
            if not ir.metadata.get("compat_ok", True):
                log_pof[k] -= 25.0

        score = log_ei + log_pof
        return int(np.argmax(score))

    def _update_trust_regions(
        self,
        trs: list[TrustRegionState],
        batch_records: list[ArchiveRecord],
        pareto_keys: set[str],
        archive: list[ArchiveRecord],
        rng: np.random.Generator,
        tr_events: list[dict[str, Any]],
    ) -> None:
        by_tr: dict[int, list[ArchiveRecord]] = {tr.tr_id: [] for tr in trs}
        for rec in batch_records:
            if rec.tr_id in by_tr:
                by_tr[rec.tr_id].append(rec)

        resolved_pool = [r for r in archive if r.is_resolved]
        feas_pool = [r for r in resolved_pool if r.is_feasible]

        for tr in trs:
            recs = by_tr.get(tr.tr_id, [])
            if not recs:
                continue
            improved = False
            best_rec_in_batch = max(recs, key=lambda r: r.m_safe_h1)
            for rec in recs:
                if not rec.is_resolved:
                    continue
                if rec.is_feasible and (not tr.best_is_feasible or rec.snap_key in pareto_keys):
                    improved = True
                elif rec.is_feasible and rec.m_safe_h1 > tr.best_m_safe + 1e-4:
                    improved = True
                elif (not tr.best_is_feasible) and rec.m_safe_h1 > tr.best_m_safe + 1e-4:
                    improved = True

                move_to_pareto = rec.is_feasible and (rec.snap_key in pareto_keys)
                if move_to_pareto:
                    tr.best_m_safe = max(float(tr.best_m_safe), float(rec.m_safe_h1))
                    tr.best_is_feasible = True
                    tr.center_norm = np.asarray(rec.ir.x_norm, dtype=np.float64).copy()
                elif (
                    (rec.is_feasible and not tr.best_is_feasible)
                    or (rec.is_feasible == tr.best_is_feasible and rec.m_safe_h1 > tr.best_m_safe)
                ):
                    tr.best_m_safe = float(rec.m_safe_h1)
                    tr.best_is_feasible = bool(rec.is_feasible)
                    tr.center_norm = np.asarray(rec.ir.x_norm, dtype=np.float64).copy()

            if improved:
                tr.succ_count += 1
                tr.fail_count = 0
                if tr.succ_count >= self.config.succ_tol:
                    tr.length = min(2.0 * tr.length, float(self.config.l_max))
                    tr.succ_count = 0
            else:
                tr.fail_count += 1
                tr.succ_count = 0
                if tr.fail_count >= self.config.fail_tol:
                    tr.length = 0.5 * tr.length
                    tr.fail_count = 0

            if tr.length < self.config.l_min:
                tr.n_restarts += 1
                tr.length = float(self.config.l_init)
                tr.succ_count = 0
                tr.fail_count = 0
                restart_pool = feas_pool if feas_pool else resolved_pool
                if restart_pool:
                    pick = restart_pool[int(rng.integers(0, len(restart_pool)))]
                    tr.center_norm = np.asarray(pick.ir.x_norm, dtype=np.float64).copy()
                    tr.best_m_safe = float(pick.m_safe_h1)
                    tr.best_is_feasible = bool(pick.is_feasible)
                tr_events.append(
                    {
                        "tr_id": tr.tr_id,
                        "event": "restart",
                        "batch_idx": best_rec_in_batch.batch_idx,
                        "n_restarts": tr.n_restarts,
                    }
                )

    def optimize(
        self,
        scenario: dict[str, float] | None = None,
        extra_seeds: Sequence[DesignIR] | None = None,
    ) -> StageBResult:
        """Run complete Stage B Multi-TR ParEGO-TuRBO under strict H1 budget."""
        t_start = time.perf_counter()
        scen = dict(self.schema.scenario_defaults)
        if scenario:
            scen.update({k: float(v) for k, v in scenario.items()})

        rng = np.random.default_rng(int(self.config.seed))
        ledger_l = BudgetLedger()
        ledger_h1 = BudgetLedger()

        screened = self._generate_seed_pool(
            scenario=scen,
            rng=rng,
            extra_seeds=extra_seeds,
            ledger_l=ledger_l,
        )
        n_init = min(int(self.config.n_init_h1), int(self.config.total_h1_budget), len(screened))
        init_batch_items = self._select_initial_batch(screened, n_init=n_init)

        archive: list[ArchiveRecord] = []
        seen_h1_keys: set[str] = set()
        seen_cand_keys: set[str] = set()
        convergence_curve: list[dict[str, Any]] = []
        tr_events: list[dict[str, Any]] = []
        gp_diag: dict[str, Any] = {}
        trs: list[TrustRegionState] = []

        use_pool = self.config.workers > 1 and self.h1_oracle_factory is not None
        pool_ctx = (
            ProcessPoolExecutor(
                max_workers=int(self.config.workers),
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_init_h1_worker,
                initargs=(self.h1_oracle_factory,),
            )
            if use_pool
            else None
        )

        try:
            def _ingest_evaluated(
                eval_items: list[tuple[DesignIR, EvalResult, int, EvalResult, float]],
                batch_idx: int,
            ) -> list[ArchiveRecord]:
                new_recs: list[ArchiveRecord] = []
                for ir, res_l, tr_id, res_h1, dt_s in eval_items:
                    key = design_snap_key(ir)
                    seen_h1_keys.add(key)
                    seen_cand_keys.add(key)
                    is_res = res_h1.status != SolverStatus.UNRESOLVED_NUMERICAL
                    is_feas = bool(
                        res_h1.status == SolverStatus.RESOLVED_PASS
                        and ir.metadata.get("compat_ok", True)
                    )
                    m_safe_val = (
                        float(res_h1.m_safe)
                        if (is_res and res_h1.m_safe is not None and math.isfinite(res_h1.m_safe))
                        else (
                            self.schema.compute_m_safe(res_h1.constraints)
                            if is_res
                            else float("-inf")
                        )
                    )
                    rec = ArchiveRecord(
                        eval_idx=len(archive),
                        batch_idx=batch_idx,
                        tr_id=tr_id,
                        ir=ir,
                        snap_key=key,
                        res_l=res_l,
                        res_h1=res_h1,
                        h1_elapsed_s=dt_s,
                        is_resolved=is_res,
                        is_feasible=is_feas,
                        m_safe_h1=m_safe_val,
                    )
                    archive.append(rec)
                    new_recs.append(rec)
                return new_recs

            # Phase 1: Initial Tier-H1 batch
            batch_0 = [(ir, res_l, 0) for ir, res_l in init_batch_items]
            if batch_0:
                evaluated_0 = self._evaluate_h1_batch(batch_0, scen, ledger_h1, pool_ctx)
                _ingest_evaluated(evaluated_0, batch_idx=0)
                feas_objs = [r.res_h1.objectives for r in archive if r.is_feasible]
                convergence_curve.append(
                    {
                        "batch_idx": 0,
                        "h1_calls": ledger_h1.total_calls(),
                        "feasible_count": len(feas_objs),
                        "unresolved_count": ledger_h1.unresolved_count(),
                        "hypervolume": compute_schema_hypervolume(feas_objs, self.schema),
                    }
                )

            gp_diag = self._fit_residuals(archive)
            trs = self._init_trust_regions(archive)

            # Phase 2: Iterative Multi-TR ParEGO-TuRBO loop
            batch_idx = 1
            while ledger_h1.total_calls() < int(self.config.total_h1_budget):
                rem = int(self.config.total_h1_budget) - ledger_h1.total_calls()
                target_b = min(int(self.config.batch_size), rem)
                proposals: list[tuple[DesignIR, EvalResult, int]] = []
                batch_keys = set(seen_h1_keys)

                # Rotate starting TR so smaller batches don't starve higher TRs
                tr_order = [
                    trs[(k + batch_idx) % len(trs)] for k in range(len(trs))
                ]
                local_seen_cands = set(seen_cand_keys) | batch_keys
                for tr in tr_order:
                    if len(proposals) >= target_b:
                        break
                    cands = self._propose_tr_candidates(
                        tr=tr,
                        scenario=scen,
                        rng=rng,
                        seen_keys=local_seen_cands,
                        ledger_l=ledger_l,
                    )
                    cands = [
                        (ir, r_l)
                        for ir, r_l in cands
                        if design_snap_key(ir) not in batch_keys
                    ]
                    if not cands:
                        continue
                    pick_idx = self._score_tr_candidates(cands, archive, rng, tr_id=tr.tr_id)
                    chosen_ir, chosen_l = cands[pick_idx]
                    batch_keys.add(design_snap_key(chosen_ir))
                    proposals.append((chosen_ir, chosen_l, tr.tr_id))

                # If TR local boxes exhausted unseen points, top up from remaining screened seeds
                if len(proposals) < target_b:
                    for ir, res_l in screened:
                        k = design_snap_key(ir)
                        if k not in batch_keys:
                            batch_keys.add(k)
                            proposals.append((ir, res_l, batch_idx % len(trs)))
                            if len(proposals) >= target_b:
                                break

                if not proposals:
                    # Global Sobol fallback so budget never stalls on discrete boundary
                    sobol_fb = Sobol(
                        d=len(self._active_indices),
                        scramble=True,
                        seed=int(self.config.seed) + 1000 + batch_idx,
                    )
                    for attempt, u_act in enumerate(sobol_fb.random_base2(m=5)):
                        u_full = self.schema.normalize(self.schema.baseline_vector())
                        u_full[self._active_indices] = u_act
                        ir = self._snap_from_norm(
                            u_full,
                            design_id=f"stageb_fb_{batch_idx}_{attempt:02d}",
                            tie_break_policy=self.config.tie_break_policy,
                            unbiased_ints=True,
                        )
                        k = design_snap_key(ir)
                        if k in batch_keys:
                            continue
                        batch_keys.add(k)
                        res_l = self.tier_l_oracle.evaluate(ir, scenario=scen, ledger=ledger_l)
                        if res_l.status != SolverStatus.UNRESOLVED_NUMERICAL:
                            proposals.append((ir, res_l, 0))
                            if len(proposals) >= target_b:
                                break

                if not proposals:
                    break

                eval_items = self._evaluate_h1_batch(proposals, scen, ledger_h1, pool_ctx)
                new_recs = _ingest_evaluated(eval_items, batch_idx=batch_idx)

                gp_diag = self._fit_residuals(archive)
                feas_recs = [r for r in archive if r.is_feasible]
                pareto_local = extract_pareto_indices(
                    [r.res_h1.objectives for r in feas_recs], self.schema
                )
                pareto_keys = {feas_recs[i].snap_key for i in pareto_local}
                self._update_trust_regions(
                    trs=trs,
                    batch_records=new_recs,
                    pareto_keys=pareto_keys,
                    archive=archive,
                    rng=rng,
                    tr_events=tr_events,
                )

                feas_objs = [r.res_h1.objectives for r in feas_recs]
                convergence_curve.append(
                    {
                        "batch_idx": batch_idx,
                        "h1_calls": ledger_h1.total_calls(),
                        "feasible_count": len(feas_objs),
                        "unresolved_count": ledger_h1.unresolved_count(),
                        "hypervolume": compute_schema_hypervolume(feas_objs, self.schema),
                    }
                )
                batch_idx += 1
        finally:
            if pool_ctx is not None:
                pool_ctx.shutdown(wait=True)

        feas_recs = [r for r in archive if r.is_feasible]
        pareto_idx = extract_pareto_indices(
            [r.res_h1.objectives for r in feas_recs], self.schema
        )
        pareto_recs = [feas_recs[i] for i in pareto_idx]
        pareto_designs = [r.ir for r in pareto_recs]
        pareto_results = [r.res_h1 for r in pareto_recs]
        pareto_objectives = [dict(r.res_h1.objectives) for r in pareto_recs]
        hv = compute_schema_hypervolume(
            [r.res_h1.objectives for r in feas_recs], self.schema
        )

        # Build CredibilityEvidenceCards & prior proximity scores for Pareto winners
        anchor_x = self.config.anchor_h1_x_norm
        cards: list[CredibilityEvidenceCard] = []
        proximity_scores: dict[str, float] = {}
        for rec in pareto_recs:
            statuses = {
                OracleTier.L: rec.res_l.status,
                OracleTier.H1: rec.res_h1.status,
            }
            diag = rec.res_h1.diagnostics
            default_mach = float(scen.get("cruise_speed_mps", 24.0)) / 340.3
            local_mach = float(diag.get("local_mach", default_mach))
            gl_stations = diag.get("xfoil_gl8_stations")
            if isinstance(gl_stations, Sequence) and gl_stations:
                min_re = min(
                    float(st.get("reynolds", st.get("re", 350_000.0)))
                    for st in gl_stations
                    if isinstance(st, Mapping)
                )
            else:
                min_re = float(diag.get("min_reynolds", 350_000.0))

            if anchor_x is not None and len(anchor_x) > 0:
                prox = float(
                    boltzmann_softmax_proximity(
                        np.asarray(rec.ir.x_norm, dtype=np.float64),
                        np.asarray(anchor_x, dtype=np.float64),
                        lengthscale=0.5,
                        beta=10.0,
                    )
                )
                proximity_scores[rec.ir.design_id] = prox
                k_max = prox
            else:
                k_max = float(diag.get("k_max_tilde", 0.0))

            card = CredibilityEvidenceCard.evaluate_placard(
                design_id=rec.ir.design_id,
                oracle_statuses=statuses,
                local_mach=local_mach,
                min_reynolds=min_re,
                k_max_tilde=k_max,
                verified_tiers=(OracleTier.L, OracleTier.H1),
            )
            cards.append(card)
        gp_diag["prior_proximity_scores"] = proximity_scores

        return StageBResult(
            archive=archive,
            pareto_designs=pareto_designs,
            pareto_results=pareto_results,
            pareto_objectives=pareto_objectives,
            hypervolume=hv,
            feasible_count=len(feas_recs),
            resolved_count=sum(1 for r in archive if r.is_resolved),
            unresolved_count=ledger_h1.unresolved_count(),
            ledger_h1=ledger_h1,
            ledger_l=ledger_l,
            credibility_cards=cards,
            gp_diagnostics=gp_diag,
            wall_s=float(time.perf_counter() - t_start),
            convergence_curve=convergence_curve,
            tr_events=tr_events,
        )
