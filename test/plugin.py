"""Tests the sae_lens architecture "fused_topk" and the operators of the CUDA backend."""

import pytest
import torch
from sae_lens import SAE, TopKSAE, TopKTrainingSAE, TrainingSAE, TrainingSAEConfig
from sae_lens.saes.sae import TrainStepInput

from fsae import FusedTopKTrainingSAE, FusedTopKTrainingSAEConfig
from support import requires

pytestmark = [pytest.mark.gpu, requires("cuda")]


def config() -> FusedTopKTrainingSAEConfig:
    return FusedTopKTrainingSAEConfig(d_in=640, d_sae=4096, k=32, dtype="float32", device="cuda")


def test_sae_lens_builds_the_fused_sae_from_a_config_dict():
    rebuilt = TrainingSAEConfig.from_dict(config().to_dict())
    assert isinstance(rebuilt, FusedTopKTrainingSAEConfig)
    assert isinstance(TrainingSAE.from_dict(rebuilt.to_dict()), FusedTopKTrainingSAE)


def test_step_has_the_losses_of_the_dense_step():
    torch.manual_seed(0)
    fused = FusedTopKTrainingSAE(config())
    dense = TopKTrainingSAE(fused.cfg)
    dense.load_state_dict(fused.state_dict())
    step = TrainStepInput(
        sae_in=torch.randn(256, 640, device="cuda"),
        coefficients={},
        dead_neuron_mask=None,
        n_training_steps=0,
        is_logging_step=False,
    )
    # We select densely in the first fused step and with the fused encoder after it.
    fused.training_forward_pass(step)
    expected = dense.training_forward_pass(step).losses["mse_loss"]
    assert fused.training_forward_pass(step).losses["mse_loss"].item() == pytest.approx(
        expected.item(), rel=1e-5
    )


def test_saved_sae_loads_as_a_topk_sae(tmp_path):
    FusedTopKTrainingSAE(config()).save_inference_model(tmp_path)
    assert isinstance(SAE.load_from_disk(tmp_path, device="cuda"), TopKSAE)


ARGUMENTS = {
    "sparse_decode": lambda t: (t["indices"], t["values"], t["weights"]),
    "sparse_dot": lambda t: (t["inputs"], t["weights"], t["indices"]),
    "scatter_add": lambda t: (t["indices"], t["values"], t["inputs"], 4096),
    "encode_tiles": lambda t: (t["inputs"], t["encoder"], t["bias"], t["scales"], 5, t["dead"], 3),
    "sort_by_latent": lambda t: (t["indices"], 4096),
    "decode_backward": lambda t: (t["indices"], t["values"], t["inputs"], t["weights"], *t["order"], "sort"),
    "encode_backward": lambda t: (t["indices"], t["values"], t["inputs"], 4096, *t["order"], "sort"),
}


@pytest.mark.parametrize("name", ARGUMENTS)
def test_operator_schema_and_fake(name):
    from fsae.kernels.cuda import extension

    operators = extension()
    tensors = {
        "inputs": torch.randn(64, 640, device="cuda"),
        "weights": torch.randn(4096, 640, device="cuda"),
        "encoder": torch.randn(640, 4096, device="cuda"),
        "bias": torch.randn(4096, device="cuda"),
        "scales": torch.ones(4096, device="cuda"),
        "dead": torch.rand(4096, device="cuda") < 0.3,
        "indices": torch.randint(0, 4096, (64, 32), device="cuda"),
        "values": torch.randn(64, 32, device="cuda"),
    }
    tensors["order"] = operators.sort_by_latent(tensors["indices"], 4096)
    torch.library.opcheck(
        getattr(operators, name).default,
        ARGUMENTS[name](tensors),
        test_utils=("test_schema", "test_faketensor"),
    )
