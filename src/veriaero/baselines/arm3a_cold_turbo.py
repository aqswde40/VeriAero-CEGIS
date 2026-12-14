"""Arm 3a: Cold-Start Multi-TR ParEGO-TuRBO (No Stage C Generative Prior).

Identical ``StageBOptimizer`` configuration to Arm 4, except initialized purely
from scrambled Sobol sampling across the unconstrained active design box without
any Stage C prior samples.
"""

from __future__ import annotations

from typing import Callable, Mapping

from veriaero.contracts.schema import DisciplineOracle, ProblemSchema
from veriaero.stage_b.turbo import StageBConfig, StageBOptimizer, StageBResult


def run_arm3a_cold_turbo(
    schema: ProblemSchema,
    tier_l_oracle: DisciplineOracle,
    tier_h1_oracle: DisciplineOracle,
    scenario: Mapping[str, float] | None = None,
    config: StageBConfig | None = None,
    h1_oracle_factory: Callable[[], DisciplineOracle] | None = None,
) -> StageBResult:
    """Execute Arm 3a: cold-start ParEGO-TuRBO without Stage C warm-start."""
    base_cfg = config or StageBConfig()
    cold_cfg = base_cfg.model_copy(update={"n_stage_c_seeds": 0})
    optimizer = StageBOptimizer(
        schema=schema,
        tier_l_oracle=tier_l_oracle,
        tier_h1_oracle=tier_h1_oracle,
        config=cold_cfg,
        stage_c_sampler=None,
        h1_oracle_factory=h1_oracle_factory,
    )
    return optimizer.optimize(scenario=dict(scenario) if scenario else None)
