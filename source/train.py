"""
End-to-end SAE training with sae_lens, which is experiment E4 of the proposal.

The base model runs next to the SAE. It reads text from FineWeb as a stream and writes activations
into a shuffling buffer. Nothing goes to disk except the finished SAE, its checkpoints and the wandb
logs, which are all under scratch/train/<implementation>/.
"""

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from datasets import IterableDataset, load_dataset
from sae_lens import (
    LanguageModelSAERunnerConfig,
    LanguageModelSAETrainingRunner,
    LoggingConfig,
    TopKTrainingSAEConfig,
    TrainingSAEConfig,
)

from source.evaluation.step import COMPILE_MODE
from source.paths import SCRATCH_DIR
from source.sae import COMPILED, DENSE, SAE_LENS_IMPLEMENTATIONS, TORCH_SPARSE, training_sae_class
from source.sae.validation import compare_with_sae_lens

DATASET = "HuggingFaceFW/fineweb"
DATASET_CONFIG = "sample-10BT"


@dataclass(frozen=True)
class TrainingSettings:
    # "dense", "compiled" or "torchsparse", which run sae_lens's own SAE, or the name of a kernel backend.
    implementation: str = DENSE
    model: str = "google/gemma-3-270m"
    layer: int = 12
    # The hidden size of Gemma 3 270M.
    d_in: int = 640
    d_sae: int = 16_384
    # The number of active latents per token, which is also the L0.
    k: int = 64
    # Tokens per sequence.
    context_size: int = 1024
    # Sequences per forward pass of the base model.
    store_batch_size_prompts: int = 8
    # The buffer holds 128 x 1024 tokens, which is about 0.34 GB.
    n_batches_in_buffer: int = 128
    # Two million tokens is a smoke test. A full run uses 100 million.
    training_tokens: int = 2_000_000
    # Use 2048 when d_sae = 65_536.
    train_batch_size_tokens: int = 4096
    # The learning rate is roughly 2e-4 / sqrt(d_sae / 16384).
    lr: float = 2e-4
    lr_warm_up_steps: int = 1_000
    # A full run of 100 million tokens has 24,414 steps. The learning rate decays linearly over the
    # last 5,000, which is about 20%.
    lr_decay_steps: int = 5_000
    # The first documents of the stream are kept out of training so that they can be used for evaluation.
    held_out_documents: int = 2_000
    # Logging to wandb needs `wandb login` first.
    log_to_wandb: bool = True
    wandb_project: str = "gemma3-270m-saes"
    seed: int = 42

    @property
    def hook_name(self) -> str:
        """Returns the Hugging Face module name of the hooked layer."""
        return f"model.layers.{self.layer}"

    @property
    def run_name(self) -> str:
        name = f"L{self.layer}-topk-{self.d_sae // 1024}k-k{self.k}"
        return name if self.implementation == DENSE else f"{name}-{self.implementation}"

    @property
    def output_dir(self) -> Path:
        return SCRATCH_DIR / "train" / self.implementation


def build_runner_config(settings: TrainingSettings) -> LanguageModelSAERunnerConfig:
    sae_config = TopKTrainingSAEConfig(
        d_in=settings.d_in,
        d_sae=settings.d_sae,
        k=settings.k,
        normalize_activations="expected_average_only_in",
        dtype="float32",
        device="cuda",
        use_sparse_activations=settings.implementation == TORCH_SPARSE,
    )
    logger = LoggingConfig(
        log_to_wandb=settings.log_to_wandb,
        wandb_project=settings.wandb_project,
        run_name=settings.run_name,
        # Training metrics are logged every 10 steps, and the evaluations run every 10 x 100 = 1,000 steps.
        wandb_log_frequency=10,
        eval_every_n_wandb_logs=100,
        # The final SAE, about 84 MB, is uploaded as a wandb artifact.
        log_weights_to_wandb=True,
    )
    config = LanguageModelSAERunnerConfig(
        sae=sae_config,
        # The model is a plain Hugging Face model, without TransformerLens.
        model_name=settings.model,
        model_class_name="AutoModelForCausalLM",
        hook_name=settings.hook_name,
        # The base model runs in float32, the same dtype as the SAE and the activation buffer.
        model_from_pretrained_kwargs={"dtype": "float32"},
        # The dataset path is only saved as a label. The data comes from load_training_stream.
        dataset_path=DATASET,
        context_size=settings.context_size,
        # sae_lens puts a <bos> token at the start of every context window.
        prepend_bos=True,
        # Special tokens such as BOS have very large activation norms, so they are left out.
        exclude_special_tokens=True,
        store_batch_size_prompts=settings.store_batch_size_prompts,
        n_batches_in_buffer=settings.n_batches_in_buffer,
        training_tokens=settings.training_tokens,
        train_batch_size_tokens=settings.train_batch_size_tokens,
        lr=settings.lr,
        lr_warm_up_steps=settings.lr_warm_up_steps,
        lr_decay_steps=settings.lr_decay_steps,
        # A latent that does not fire for this many steps counts as dead.
        dead_feature_window=1_000,
        # The number of batches used to estimate the activation normalization scale.
        n_batches_for_norm_estimate=100,
        logger=logger,
        # These settings only affect the evaluations during training. One prompt per batch keeps the
        # logits small.
        eval_batch_size_prompts=1,
        n_eval_batches=4,
        n_checkpoints=4,
        # Both paths are replaced by set_output_dir below.
        checkpoint_path="checkpoints",
        output_path=settings.run_name,
        device="cuda",
        # The dtype of the SAE and of the activation buffer.
        dtype="float32",
        # The compiled implementation runs the SAE under torch.compile, in the mode of the benchmarks.
        compile_sae=settings.implementation == COMPILED,
        sae_compilation_mode=COMPILE_MODE if settings.implementation == COMPILED else None,
        seed=settings.seed,
    )
    set_output_dir(config, settings.output_dir, settings.run_name)
    return config


def set_output_dir(config: LanguageModelSAERunnerConfig, directory: Path, run_name: str) -> None:
    """Puts the finished SAE, the checkpoints and the wandb logs under `directory`."""
    directory.mkdir(parents=True, exist_ok=True)
    config.output_path = str(directory / run_name)
    # sae_lens appends a run id to checkpoint_path. The id is kept and the parent is replaced.
    run_id = os.path.basename(config.checkpoint_path)
    config.checkpoint_path = str(directory / "checkpoints" / run_id)
    # wandb writes its files to <WANDB_DIR>/wandb.
    os.environ["WANDB_DIR"] = str(directory)


def load_training_stream(settings: TrainingSettings) -> IterableDataset:
    fineweb = load_dataset(DATASET, name=DATASET_CONFIG, split="train", streaming=True)
    return fineweb.skip(settings.held_out_documents)


def train(settings: TrainingSettings) -> None:
    """
    Trains one SAE.

    An implementation on a kernel backend is first compared with sae_lens's dense step, and training
    stops if the comparison fails.
    """
    config = build_runner_config(settings)
    sae = None
    if settings.implementation not in SAE_LENS_IMPLEMENTATIONS:
        # This is the same SAE config that the runner would build.
        sae_config = TrainingSAEConfig.from_dict(config.get_training_sae_cfg_dict())
        comparison = compare_with_sae_lens(settings.implementation, sae_config)
        print(comparison)
        if not comparison.passed:
            raise RuntimeError(
                f"{settings.implementation} does not match sae_lens, so it is not used for training"
            )
        sae = training_sae_class(settings.implementation)(sae_config)

    runner = LanguageModelSAETrainingRunner(
        config, override_dataset=load_training_stream(settings), override_sae=sae
    )
    # The first sequence should start with exactly one <bos> token.
    tokens = runner.activations_store.get_batch_tokens()
    print(runner.model.tokenizer.decode(tokens[0, :12]))
    print(f"GPU memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    runner.run()


def exit_without_teardown(status: int = 0) -> None:
    """
    Ends the process immediately, after training has saved everything.

    The runner has already closed wandb. Python's normal shutdown can abort with "PyGILState_Release",
    because the reader threads of the streaming dataset are still running. Skipping the shutdown
    avoids that crash.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(status)
