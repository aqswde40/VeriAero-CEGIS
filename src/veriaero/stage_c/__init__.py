"""Stage C generative flow-matching modules (DeepSets CFM + Limited-Interval CFG)."""

from veriaero.stage_c.catalog_encoder import (
    CatalogFeatureTable,
    CatalogHoleDropout,
    CategoryDeepSetsEncoder,
)
from veriaero.stage_c.dataset import (
    Stage0FlowDataset,
    compute_balanced_sample_weights,
    normalize_mission_vector,
)
from veriaero.stage_c.model import (
    AdaLNResMLPBlock,
    SinusoidalTimeEmbedding,
    StageCCFMModel,
    StageCModelConfig,
)
from veriaero.stage_c.sampler import StageCSampler
from veriaero.stage_c.trainer import StageCTrainConfig, StageCTrainer

__all__ = [
    "AdaLNResMLPBlock",
    "CatalogFeatureTable",
    "CatalogHoleDropout",
    "CategoryDeepSetsEncoder",
    "SinusoidalTimeEmbedding",
    "Stage0FlowDataset",
    "StageCCFMModel",
    "StageCModelConfig",
    "StageCSampler",
    "StageCTrainConfig",
    "StageCTrainer",
    "compute_balanced_sample_weights",
    "normalize_mission_vector",
]
