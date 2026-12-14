"""Stage B: Residual GP Ensemble, Multi-TR ParEGO-TuRBO, and Corner Falsifier."""

from veriaero.stage_b.falsifier import (
    AdversarialCornerFalsifier,
    CornerSpec,
    FalsificationRecord,
    FalsifierReport,
    apply_corner_spec,
    build_mission_extreme_corners,
)
from veriaero.stage_b.residual_gp import ResidualChannel, ResidualGPEnsemble
from veriaero.stage_b.turbo import (
    ArchiveRecord,
    StageBConfig,
    StageBOptimizer,
    StageBResult,
    TrustRegionState,
    compute_schema_hypervolume,
    compute_tchebycheff_utility,
    design_snap_key,
    extract_pareto_indices,
)

__all__ = [
    "AdversarialCornerFalsifier",
    "ArchiveRecord",
    "CornerSpec",
    "FalsificationRecord",
    "FalsifierReport",
    "ResidualChannel",
    "ResidualGPEnsemble",
    "StageBConfig",
    "StageBOptimizer",
    "StageBResult",
    "TrustRegionState",
    "apply_corner_spec",
    "build_mission_extreme_corners",
    "compute_schema_hypervolume",
    "compute_tchebycheff_utility",
    "design_snap_key",
    "extract_pareto_indices",
]
