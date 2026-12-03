"""
The fused training step as the sae_lens architecture "fused_topk".

A trained SAE saves as a "topk" SAE, so sae_lens loads it without this package.
"""

from dataclasses import dataclass

from sae_lens import TopKSAEConfig, TopKTrainingSAEConfig
from sae_lens.registry import SAE_TRAINING_CLASS_REGISTRY, register_sae_training_class

from fsae.kernels import load_backend
from fsae.sae.training import SparseTopKTrainingSAE

ARCHITECTURE = "fused_topk"


@dataclass
class FusedTopKTrainingSAEConfig(TopKTrainingSAEConfig):
    backend: str = "cuda"

    @classmethod
    def architecture(cls) -> str:
        return ARCHITECTURE

    def get_inference_config_class(self) -> type[TopKSAEConfig]:
        return TopKSAEConfig


class FusedTopKTrainingSAE(SparseTopKTrainingSAE):
    def __init__(self, cfg: FusedTopKTrainingSAEConfig, use_error_term: bool = False):
        self.backend = load_backend(cfg.backend)
        super().__init__(cfg, use_error_term)


if ARCHITECTURE not in SAE_TRAINING_CLASS_REGISTRY:
    register_sae_training_class(ARCHITECTURE, FusedTopKTrainingSAE, FusedTopKTrainingSAEConfig)
