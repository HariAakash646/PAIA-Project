"""
End-to-end SAE training with sae_lens, which is experiment E4 of the proposal.

The base model runs next to the SAE. It reads text from the training split of WikiText-103 and
writes activations into a shuffling buffer. The evaluations run the base model on the validation
split, so they never see text the SAE trained on. Both splits are read from parquet files that are
downloaded once and kept in the Hugging Face cache, so later runs need no network connection.

The finished SAE, its checkpoints and the wandb logs go under scratch/train/<model>/<implementation>/.
The step times, the energy and the evaluations of each run go to results/train/, with or without
wandb.

`cache_activations` instead saves the activations of a fixed number of tokens to disk once, and a
run with `TrainingSettings.cache` trains on them without running the base model for its training
batches. Every implementation then trains on the same activations, and a run that takes more tokens
than the cache holds reads the cache again from the start. The base model is still loaded, because
the evaluations run it.

Each base model trains the SAE shape that the benchmarks use for it, from source/configs.py. The
SAE runs on whichever CUDA device PyTorch sees first, so CUDA_VISIBLE_DEVICES selects the GPU.
"""

import copy
import math
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from datasets import IterableDataset, load_dataset
from huggingface_hub import snapshot_download
from sae_lens import (
    CacheActivationsRunner,
    CacheActivationsRunnerConfig,
    LanguageModelSAERunnerConfig,
    LanguageModelSAETrainingRunner,
    LoggingConfig,
    TopKTrainingSAEConfig,
    TrainingSAEConfig,
)
from sae_lens.training.activations_store import ActivationsStore

from source.backends import unavailable_reason
from source.configs import PROPOSAL_CONFIGS, SAEShape
from source.evaluation.environment import collect_environment
from source.evaluation.recorder import TrainingRecorder
from source.evaluation.records import save_run
from source.evaluation.step import COMPILE_MODE
from source.evaluation.trained import save_benchmark_inputs
from source.paths import RESULTS_DIR, SCRATCH_DIR
from source.sae import COMPILED, DENSE, SAE_LENS_IMPLEMENTATIONS, TORCH_SPARSE, training_sae_class
from source.sae.validation import compare_with_sae_lens

# The raw version keeps the original case and punctuation and has no <unk> tokens. Its training split
# holds about 100 million words, and the validation and test splits are left out of training.
DATASET = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-103-raw-v1"


@dataclass(frozen=True)
class BaseModel:
    """A Hugging Face base model, its number of layers, and the SAE shape that the benchmarks use for it."""

    hugging_face_id: str
    layers: int
    shape: SAEShape

    @property
    def middle_layer(self) -> int:
        """Returns the layer the proposal trains on, which is the middle layer of the model."""
        return self.layers // 2


# The layer counts are num_hidden_layers from each model's config.json.
BASE_MODELS: dict[str, BaseModel] = {
    "gemma-270m": BaseModel("google/gemma-3-270m", 18, PROPOSAL_CONFIGS[0]),
    "qwen-0.6b": BaseModel("Qwen/Qwen3-0.6B", 28, PROPOSAL_CONFIGS[1]),
    "gemma-1b": BaseModel("google/gemma-3-1b-pt", 26, PROPOSAL_CONFIGS[2]),
    "qwen-1.7b": BaseModel("Qwen/Qwen3-1.7B", 28, PROPOSAL_CONFIGS[3]),
}

# Training metrics are logged every 10 steps, and the evaluations run every 100 logs.
WANDB_LOG_FREQUENCY = 10
EVALUATIONS_EVERY_N_LOGS = 100
EVALUATION_INTERVAL = WANDB_LOG_FREQUENCY * EVALUATIONS_EVERY_N_LOGS


@dataclass(frozen=True)
class TrainingSettings:
    # "dense", "compiled" or "torchsparse", which run sae_lens's own SAE, or the name of a kernel backend.
    implementation: str = DENSE
    # A key of BASE_MODELS. It sets the Hugging Face model and the SAE's d_in, d_sae and k.
    model: str = "gemma-270m"
    # The layers are numbered from 0. None selects the middle layer, layers // 2, which is 9, 14, 13
    # and 14 for the four models.
    layer: int | None = None
    # Tokens per sequence.
    context_size: int = 1024
    # Sequences per forward pass of the base model. Lower it if the base model runs out of memory.
    store_batch_size_prompts: int = 8
    # The buffer holds n_batches_in_buffer x context_size tokens of d_in floats, which is 0.34 GB for
    # Gemma 3 270M and 1.07 GB for Qwen3 1.7B at the defaults.
    n_batches_in_buffer: int = 128
    # 2,500 steps of 4096 tokens are 10,240,000 tokens.
    training_steps: int = 2_500
    # Use 2048 when d_sae = 65_536.
    train_batch_size_tokens: int = 4096
    # None sets the learning rate to 2e-4 / sqrt(d_sae / 16384).
    lr: float | None = None
    # The learning rate rises linearly over the first 4% of the steps and decays linearly over the
    # last 20%.
    lr_warm_up_steps: int = 100
    lr_decay_steps: int = 500
    # sae_lens counts a latent as dead after this many steps without firing. The AuxK loss trains
    # only dead latents, so it stays zero in a run that is not longer than this window.
    dead_feature_window: int = 1_000
    # Each checkpoint holds the SAE weights and the Adam state, which is twice the size of the weights.
    # Four checkpoints of the Qwen3 1.7B SAE take 6.4 GB. The finished SAE is saved either way, but a
    # run without checkpoints cannot be resumed after it stops.
    checkpoints: int = 0
    # A directory written by cache_activations. None runs the base model for every training batch.
    cache: Path | None = None
    # A local directory with the base model's files, such as a copy on a faster disk. None loads the
    # model by its Hugging Face id from the Hugging Face cache.
    model_path: Path | None = None
    # Logging to wandb needs `wandb login` first. sae_lens runs its evaluations only when it logs to
    # wandb, so a run without wandb reports no reconstruction quality.
    log_to_wandb: bool = True
    wandb_project: str = "fused-sae-baselines"
    seed: int = 42

    def __post_init__(self):
        if self.model not in BASE_MODELS:
            raise ValueError(f"unknown model {self.model!r}. Known models are {', '.join(BASE_MODELS)}.")
        if self.layer is None:
            # The dataclass is frozen, so the default layer is set through object.__setattr__.
            object.__setattr__(self, "layer", self.base_model.middle_layer)
        if not 0 <= self.layer < self.base_model.layers:
            raise ValueError(f"{self.model} has layers 0 to {self.base_model.layers - 1}, not {self.layer}")
        if self.dead_feature_window >= self.training_steps:
            raise ValueError(
                f"{self.training_steps} steps do not exceed the dead feature window of "
                f"{self.dead_feature_window}, so no latent can die and the AuxK loss stays zero"
            )
        # sae_lens orders its schedulers by the milestones warm-up and steps - decay. If the two
        # phases overlap, the milestones are out of order and the warm-up never runs.
        if self.lr_warm_up_steps + self.lr_decay_steps > self.training_steps:
            raise ValueError(
                f"a warm-up of {self.lr_warm_up_steps} steps and a decay of {self.lr_decay_steps} "
                f"steps do not fit in {self.training_steps} steps"
            )
        if self.checkpoints < 0:
            raise ValueError(f"the number of checkpoints is {self.checkpoints}, which is negative")
        if self.training_steps < EVALUATION_INTERVAL:
            raise ValueError(
                f"the evaluations run every {EVALUATION_INTERVAL} steps, so a run of "
                f"{self.training_steps} steps has none"
            )

    @property
    def base_model(self) -> BaseModel:
        return BASE_MODELS[self.model]

    @property
    def model_source(self) -> str:
        """Returns what the model is loaded from, which is `model_path` or the Hugging Face id."""
        return self.base_model.hugging_face_id if self.model_path is None else str(self.model_path)

    @property
    def d_in(self) -> int:
        return self.base_model.shape.d_in

    @property
    def d_sae(self) -> int:
        return self.base_model.shape.d_sae

    @property
    def k(self) -> int:
        """The number of active latents per token, which is also the L0."""
        return self.base_model.shape.k

    @property
    def learning_rate(self) -> float:
        return self.lr if self.lr is not None else 2e-4 / math.sqrt(self.d_sae / 16_384)

    @property
    def training_tokens(self) -> int:
        return self.training_steps * self.train_batch_size_tokens

    @property
    def hook_name(self) -> str:
        """Returns the Hugging Face module name of the hooked layer."""
        return f"model.layers.{self.layer}"

    @property
    def run_name(self) -> str:
        name = f"{self.model}-L{self.layer}-topk-{self.d_sae // 1024}k-k{self.k}"
        return name if self.implementation == DENSE else f"{name}-{self.implementation}"

    @property
    def output_dir(self) -> Path:
        return SCRATCH_DIR / "train" / self.model / self.implementation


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
        wandb_log_frequency=WANDB_LOG_FREQUENCY,
        eval_every_n_wandb_logs=EVALUATIONS_EVERY_N_LOGS,
        # The final SAE is uploaded as a wandb artifact.
        log_weights_to_wandb=True,
    )
    config = LanguageModelSAERunnerConfig(
        sae=sae_config,
        # The model is a plain Hugging Face model, without TransformerLens.
        model_name=settings.model_source,
        model_class_name="AutoModelForCausalLM",
        hook_name=settings.hook_name,
        # The base model runs in float32, the same dtype as the SAE and the activation buffer.
        model_from_pretrained_kwargs={"dtype": "float32"},
        # The dataset path is only saved as a label. The data comes from load_wikitext.
        dataset_path=DATASET,
        use_cached_activations=settings.cache is not None,
        cached_activations_path=None if settings.cache is None else str(settings.cache),
        context_size=settings.context_size,
        # sae_lens puts a <bos> token at the start of every context window.
        prepend_bos=True,
        # Special tokens such as BOS have very large activation norms, so they are left out.
        exclude_special_tokens=True,
        store_batch_size_prompts=settings.store_batch_size_prompts,
        n_batches_in_buffer=settings.n_batches_in_buffer,
        training_tokens=settings.training_tokens,
        train_batch_size_tokens=settings.train_batch_size_tokens,
        lr=settings.learning_rate,
        lr_warm_up_steps=settings.lr_warm_up_steps,
        lr_decay_steps=settings.lr_decay_steps,
        dead_feature_window=settings.dead_feature_window,
        # The number of batches used to estimate the activation normalization scale.
        n_batches_for_norm_estimate=100,
        logger=logger,
        # These settings only affect the evaluations during training. One prompt per batch keeps the
        # logits small.
        eval_batch_size_prompts=1,
        n_eval_batches=4,
        n_checkpoints=settings.checkpoints,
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


def wikitext_files(split: str) -> list[str]:
    """
    Returns the local parquet files of one split of WikiText-103, in order.

    The first call downloads all four files, 315 MB in total, into the Hugging Face cache. Later calls
    find them there. With HF_HUB_OFFLINE=1 set, they do so without trying the network.
    """
    directory = snapshot_download(DATASET, repo_type="dataset", allow_patterns=f"{DATASET_CONFIG}/*.parquet")
    files = sorted(str(path) for path in (Path(directory) / DATASET_CONFIG).glob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no {split} files of {DATASET_CONFIG} in {directory}")
    return files


def load_wikitext(split: str) -> IterableDataset:
    """Streams one split of WikiText-103 from its local files, without its empty lines."""
    # A list of data files is loaded as a single split, which the datasets library calls "train".
    wikitext = load_dataset("parquet", data_files=wikitext_files(split), split="train", streaming=True)
    return wikitext.filter(lambda row: row["text"].strip() != "")


def shard_tokens(tokens: int, bytes_per_token: int, batch_tokens: int) -> int:
    """
    Returns the number of tokens in each shard of an activation cache.

    sae_lens writes the cache in shards of at most 2 GB and rounds the token count up to a whole number
    of shards. A shard size that divides `tokens` makes the cache hold exactly `tokens` tokens.
    """
    for shards in range(1, tokens // batch_tokens + 1):
        size = tokens // shards
        if tokens % shards == 0 and size % batch_tokens == 0 and size * bytes_per_token <= 2e9:
            return size
    raise ValueError(f"{tokens} tokens cannot be split into shards of whole batches of at most 2 GB")


def cache_activations(settings: TrainingSettings, tokens: int, path: Path) -> None:
    """
    Runs the base model over `tokens` tokens of WikiText-103 and saves its activations under `path`.

    The cache holds the float32 activations of every token, including special tokens, together with
    the token ids. Arrow, which stores the cache, has no bfloat16 type. A training run removes the
    special tokens when it reads the cache, as it does for activations from the base model. The run
    reads the context windows in the order they were written and mixes their tokens in its shuffling
    buffer.
    """
    batch_tokens = settings.store_batch_size_prompts * settings.context_size
    if tokens % batch_tokens != 0:
        raise ValueError(f"{tokens} tokens are not a whole number of base model batches of {batch_tokens}")
    bytes_per_token = settings.d_in * 4
    shard = shard_tokens(tokens, bytes_per_token, batch_tokens)
    config = CacheActivationsRunnerConfig(
        dataset_path=DATASET,
        model_name=settings.model_source,
        model_class_name="AutoModelForCausalLM",
        model_batch_size=settings.store_batch_size_prompts,
        hook_name=settings.hook_name,
        d_in=settings.d_in,
        training_tokens=tokens,
        context_size=settings.context_size,
        new_cached_activations_path=str(path),
        seed=settings.seed,
        dtype="float32",
        device="cuda",
        # sae_lens turns this size back into tokens and rounds down, so half a token of margin keeps
        # each shard at exactly `shard` tokens.
        buffer_size_gb=(shard + 0.5) * bytes_per_token / 1e9,
        model_from_pretrained_kwargs={"dtype": "float32"},
        prepend_bos=True,
    )
    runner = CacheActivationsRunner(config, override_dataset=load_wikitext("train"))
    # The token ids add 4 bytes per token to the activations.
    size = tokens * (bytes_per_token + 4) / 1e9
    print(f"caching {tokens} tokens in shards of {shard} tokens, {size:.2f} GB, under {path}")
    runner.run()


def check_device(implementation: str) -> None:
    """Raises if the implementation cannot run on the current GPU."""
    reason = unavailable_reason(implementation)
    if reason is None and implementation == COMPILED and torch.cuda.get_device_capability() < (7, 0):
        reason = "torch.compile generates Triton kernels, which need compute capability 7.0 or newer"
    if reason is not None:
        device = torch.cuda.get_device_name() if torch.cuda.is_available() else "this machine"
        raise RuntimeError(f"{implementation} cannot train on {device}: {reason}")


class RecordingRunner(LanguageModelSAETrainingRunner):
    """sae_lens's training runner with a TrainingRecorder attached to its trainer."""

    recorder: TrainingRecorder | None = None

    def run_trainer_with_interruption_handling(self, trainer):
        # The runner calls this with the trainer it has built, just before training starts. The
        # evaluations get a store of their own, which reads the validation split through the base
        # model instead of reading the training text or the cache.
        evaluation_config = copy.copy(self.cfg)
        evaluation_config.use_cached_activations = False
        evaluation_config.cached_activations_path = None
        store = ActivationsStore.from_config(
            self.model, evaluation_config, override_dataset=load_wikitext("validation")
        )
        self.recorder = TrainingRecorder(
            trainer,
            self.model,
            store,
            self.cfg.model_kwargs,
            log_interval=WANDB_LOG_FREQUENCY,
            evaluation_interval=EVALUATION_INTERVAL,
        )
        return super().run_trainer_with_interruption_handling(trainer)


def save_result(settings: TrainingSettings, runner: RecordingRunner, comparison) -> Path:
    """Saves the measurements of a finished run to results/train/."""
    metadata = runner.sae.cfg.metadata
    record = {
        "model": settings.model,
        "implementation": settings.implementation,
        "d_in": settings.d_in,
        "d_sae": settings.d_sae,
        "k": settings.k,
        # sae_lens computes these two over the last window of 1,000 steps.
        "final_l0": metadata.l0,
        "dead_latents": metadata.num_dead_features,
        "comparison": None
        if comparison is None
        else {"passed": comparison.passed, "worst": comparison.worst, "errors": comparison.errors},
        **runner.recorder.summary(),
    }
    parameters = asdict(settings)
    parameters["cache"] = None if settings.cache is None else str(settings.cache)
    parameters["model_path"] = None if settings.model_path is None else str(settings.model_path)
    return save_run(RESULTS_DIR, "train", collect_environment(), None, parameters, [record])


def train(settings: TrainingSettings) -> None:
    """
    Trains one SAE and saves its measurements.

    An implementation on a kernel backend is first compared with sae_lens's dense step, and training
    stops if the comparison fails.
    """
    check_device(settings.implementation)
    config = build_runner_config(settings)
    sae = None
    comparison = None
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

    runner = RecordingRunner(config, override_dataset=load_wikitext("train"), override_sae=sae)
    # The first sequence should start with exactly one <bos> token.
    tokens = runner.activations_store.get_batch_tokens()
    print(runner.model.tokenizer.decode(tokens[0, :12]))
    print(f"GPU memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    runner.run()
    recorder = runner.recorder
    # The benchmarks with trained data read these next to the SAE that sae_lens saved.
    path = save_benchmark_inputs(Path(config.output_path), recorder.trainer.dead_neurons, recorder.last_batch)
    print(f"wrote {path}")
    print(f"wrote {save_result(settings, runner, comparison)}")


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
