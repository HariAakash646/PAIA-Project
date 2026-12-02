"""
End-to-end SAE training with sae_lens on the activations of a base model.

The base model reads text from the training split of WikiText-103 and writes activations into a
shuffling buffer. The evaluations run the base model on the validation split, so they never see text
the SAE trained on. Both splits are parquet files kept in the Hugging Face cache, so later runs need
no network connection. `cache_activations` saves the activations of a fixed number of tokens to disk.
A run with `TrainingSettings.cache` trains on them and reads the cache again from the start if it
takes more tokens than the cache holds. The base model is still loaded, because the evaluations run
it.

Each base model trains the SAE shape that the benchmarks use for it, from fsae/configs.py. The SAE
runs on the first CUDA device that PyTorch sees. If the job sees two or more GPUs, the base model and
the activation buffer go on the second one, and the energy of the run is the sum over both GPUs. The
finished SAE, its checkpoints and the wandb logs go under scratch/train/<model>/<implementation>/.
The step times, energy and evaluations of each run go to test/results/train/.
"""

import copy
import json
import math
import os
import sys
import time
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

from fsae.checks.step import compare_with_sae_lens
from fsae.configs import MODEL_CONFIGS, SAEShape
from fsae.evaluation.environment import collect_environment
from fsae.evaluation.recorder import TrainingRecorder
from fsae.evaluation.records import save_run
from fsae.evaluation.step import COMPILE_MODE
from fsae.evaluation.trained import save_benchmark_inputs
from fsae.kernels import unavailable_reason
from fsae.paths import RESULTS_DIR, SCRATCH_DIR
from fsae.sae import COMPILED, DENSE, SAE_LENS_IMPLEMENTATIONS, TORCH_SPARSE, training_sae_class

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
        """Returns the middle layer of the model, which the SAEs train on."""
        return self.layers // 2


# The layer counts are num_hidden_layers from each model's config.json.
BASE_MODELS: dict[str, BaseModel] = {
    "gemma-270m": BaseModel("google/gemma-3-270m", 18, MODEL_CONFIGS[0]),
    "qwen-0.6b": BaseModel("Qwen/Qwen3-0.6B", 28, MODEL_CONFIGS[1]),
    "gemma-1b": BaseModel("google/gemma-3-1b-pt", 26, MODEL_CONFIGS[2]),
    "qwen-1.7b": BaseModel("Qwen/Qwen3-1.7B", 28, MODEL_CONFIGS[3]),
}

# Training metrics are logged every 10 steps, and the evaluations run every 100 logs.
WANDB_LOG_FREQUENCY = 10
EVALUATIONS_EVERY_N_LOGS = 100
EVALUATION_INTERVAL = WANDB_LOG_FREQUENCY * EVALUATIONS_EVERY_N_LOGS


DECODER_BIAS_STARTS = ("zero", "mean", "median")
# The geometric median of b_dec is computed over the first this many tokens of the batches that set
# the activation scale.
MEDIAN_TOKENS = 32_768
# The seed of every training run in the report before the runs over seeds.
DEFAULT_SEED = 42
# The end of a run counts the latents that did not fire in each of these numbers of steps. 2441 steps
# of 4096 tokens are the 10 million tokens after which Gao et al. (2024) count a latent as dead.
DEAD_WINDOWS = (500, 1000, 2441)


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
    # The buffer holds n_batches_in_buffer x context_size tokens of d_in floats.
    n_batches_in_buffer: int = 128
    training_steps: int = 2_500
    # Runs with d_sae = 65_536 set this to 2048.
    train_batch_size_tokens: int = 4096
    # None sets the learning rate to 2e-4 / sqrt(d_sae / 16384).
    lr: float | None = None
    # The learning rate rises linearly over the first 4% of the steps and decays linearly over the
    # last 20%.
    lr_warm_up_steps: int = 100
    lr_decay_steps: int = 500
    # sae_lens counts a latent as dead after this many steps without firing. The AuxK loss trains
    # only dead latents, so it stays zero in a run that is not longer than this window.
    dead_feature_window: int = 500
    # Where b_dec starts. "zero" is sae_lens's start. "mean" is the mean of the normalized activations
    # and "median" their geometric median, which Gao et al. (2024, appendix A.1) use. The residual
    # stream of Gemma 3 270M has a large offset that every token shares, so with b_dec at zero the
    # top-k selects the same few latents for every token, and the rest never fire.
    decoder_bias: str = "mean"
    # If set, every decoder row keeps norm 1, as in Gao et al. (2024, appendix A.3). The gradient of
    # each row loses its component along the row before the optimizer step, and the rows are scaled
    # back to norm 1 after it. sae_lens multiplies each pre-activation by its decoder row's norm before
    # the top-k, so without this a latent whose row grows is selected more often.
    unit_norm_decoder: bool = False
    # Each checkpoint holds the SAE weights and the Adam state, which is twice the size of the weights.
    # The finished SAE is saved either way, but a run without checkpoints cannot be resumed after it stops.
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
    # The seed of the SAE's initial weights and of the shuffle of the activation buffer.
    seed: int = DEFAULT_SEED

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
        if self.decoder_bias not in DECODER_BIAS_STARTS:
            raise ValueError(
                f"decoder_bias is {self.decoder_bias!r}, not one of {', '.join(DECODER_BIAS_STARTS)}"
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
        if self.implementation != DENSE:
            name = f"{name}-{self.implementation}"
        # The runs of the default seed keep their old names, so the benchmarks still find their SAEs.
        return name if self.seed == DEFAULT_SEED else f"{name}-seed{self.seed}"

    @property
    def output_dir(self) -> Path:
        return SCRATCH_DIR / "train" / self.model / self.implementation


def build_runner_config(settings: TrainingSettings) -> LanguageModelSAERunnerConfig:
    # With None, sae_lens puts the base model and the activation buffer on the SAE's device.
    model_device = "cuda:1" if torch.cuda.device_count() > 1 else None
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
        llm_device=model_device,
        act_store_device=model_device,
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

    The first call downloads all four files into the Hugging Face cache. Later calls find them there,
    and with HF_HUB_OFFLINE=1 set they do so without trying the network.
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
    """
    sae_lens's training runner with a TrainingRecorder attached to its trainer.

    `decoder_bias` sets where b_dec starts, and `unit_norm_decoder` keeps the decoder rows at norm 1,
    as TrainingSettings describes.
    """

    recorder: TrainingRecorder | None = None
    decoder_bias: str = "zero"
    unit_norm_decoder: bool = False

    def run_trainer_with_interruption_handling(self, trainer):
        if self.decoder_bias != "zero":
            initialize_decoder_bias(
                trainer, self.cfg.n_batches_for_norm_estimate, self.decoder_bias == "median"
            )
        if self.unit_norm_decoder:
            keep_unit_norm_decoder(trainer)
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


@torch.no_grad()
def initialize_decoder_bias(trainer, batches: int, median: bool) -> None:
    """
    Sets the activation scale and b_dec from the same batches that sae_lens reads for the scale.

    The trainer estimates the scale only if none is set, so it keeps this one. The scale makes the
    average norm of an activation sqrt(d_in). b_dec becomes the mean activation after scaling, or, if
    `median` is set, the geometric median of the first MEDIAN_TOKENS activations after scaling.
    """
    sae = trainer.sae
    norms = 0.0
    total = torch.zeros(sae.cfg.d_in, device=sae.b_dec.device, dtype=torch.float64)
    count = 0
    sample = []
    for _ in range(batches):
        activations = next(trainer.data_provider).to(sae.b_dec.device)
        norms += activations.norm(dim=-1).mean().item()
        total += activations.double().sum(dim=0)
        count += activations.shape[0]
        if median and sum(len(part) for part in sample) < MEDIAN_TOKENS:
            sample.append(activations.double())
    scale = sae.cfg.d_in**0.5 / (norms / batches)
    if sae.cfg.normalize_activations == "expected_average_only_in":
        trainer.activation_scaler.scaling_factor = scale
    else:
        scale = 1.0
    start = geometric_median(torch.cat(sample)[:MEDIAN_TOKENS]) if median else total / count
    sae.b_dec.copy_((start * scale).to(sae.b_dec.dtype))
    name = "geometric median" if median else "mean"
    print(f"b_dec starts at the {name} activation, norm {sae.b_dec.norm().item():.2f}")


def geometric_median(points: torch.Tensor, iterations: int = 100) -> torch.Tensor:
    """
    Returns the point with the least sum of distances to the rows of `points`, by Weiszfeld's
    algorithm. Each iteration replaces the estimate with the average of the points weighted by the
    inverse of their distance to it, starting from the mean.
    """
    median = points.mean(dim=0)
    for _ in range(iterations):
        weights = 1.0 / (points - median).norm(dim=-1).clamp_min(1e-8)
        median = (weights[:, None] * points).sum(dim=0) / weights.sum()
    return median


def keep_unit_norm_decoder(trainer) -> None:
    """
    Keeps every row of W_dec at norm 1, as TrainingSettings.unit_norm_decoder describes.

    A hook on W_dec removes the component of each row's gradient along the row, before the gradient
    is clipped. A hook on the optimizer scales the rows back to norm 1 after every step.
    """
    weights = trainer.sae.W_dec

    def normalize():
        with torch.no_grad():
            weights.div_(weights.norm(dim=-1, keepdim=True))

    def project(gradient):
        rows = weights.detach()
        return gradient - (gradient * rows).sum(dim=-1, keepdim=True) * rows

    normalize()
    weights.register_hook(project)
    trainer.optimizer.register_step_post_hook(lambda optimizer, args, kwargs: normalize())


def save_result(settings: TrainingSettings, runner: RecordingRunner, comparison) -> Path:
    """Saves the measurements of a finished run to test/results/train/."""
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
        # The latents that did not fire in the last `window` steps, for each window that fits.
        "dead_by_window": {
            str(window): int((runner.recorder.trainer.n_forward_passes_since_fired > window).sum())
            for window in DEAD_WINDOWS
            if window < settings.training_steps
        },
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
    # This is the same SAE config that the runner would build.
    sae_config = TrainingSAEConfig.from_dict(config.get_training_sae_cfg_dict())
    if settings.implementation not in SAE_LENS_IMPLEMENTATIONS:
        comparison = compare_with_sae_lens(settings.implementation, sae_config)
        print(comparison)
        if not comparison.passed:
            raise RuntimeError(
                f"{settings.implementation} does not match sae_lens, so it is not used for training"
            )
    # sae_lens uses its seed only to shuffle datasets when it caches or tokenizes them. It does not seed
    # the SAE's initial weights or the shuffle of the activation buffer, and the comparison above seeds
    # the generator with 0. The seed is therefore set here, after the comparison. The dense and the
    # kernel SAEs are built here too, before the base model loads, so that a dense and a kernel run with
    # the same seed start from the same weights and draw the same shuffles.
    torch.manual_seed(settings.seed)
    if settings.implementation == DENSE or settings.implementation not in SAE_LENS_IMPLEMENTATIONS:
        sae = training_sae_class(settings.implementation)(sae_config)

    runner = RecordingRunner(config, override_dataset=load_wikitext("train"), override_sae=sae)
    runner.decoder_bias = settings.decoder_bias
    runner.unit_norm_decoder = settings.unit_norm_decoder
    # The printed start of the first sequence shows whether it begins with exactly one <bos> token.
    tokens = runner.activations_store.get_batch_tokens()
    print(runner.model.tokenizer.decode(tokens[0, :12]))
    print(f"GPU memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    runner.run()
    recorder = runner.recorder
    # The benchmarks with trained data read these next to the SAE that sae_lens saved.
    path = save_benchmark_inputs(Path(config.output_path), recorder.trainer.dead_neurons, recorder.last_batch)
    print(f"wrote {path}")
    print(f"wrote {save_result(settings, runner, comparison)}")


@torch.no_grad()
def evaluate_saved(result: Path, batches: int) -> dict:
    """
    Evaluates the finished SAE of a training run without the training state on the GPU.

    The SAE that the run saved and its base model are loaded, and sae_lens's evaluations run on the
    first `batches` context windows of the validation split, so every run evaluated this way reads
    the same text. The saved SAE has the activation scale folded into its weights, so the activations
    are not scaled. The metrics are added to the run's file as "saved_evaluation" and returned.

    The GPU holds only the SAE and the base model, without the Adam state and the activation buffer
    of training. Raises ValueError if a later run has saved another SAE in the run's directory.
    """
    from sae_lens import SAE
    from sae_lens.evals import run_evals
    from sae_lens.load_model import load_model
    from sae_lens.training.activation_scaler import ActivationScaler

    from fsae.evaluation.recorder import evaluation_config, plain

    document = json.loads(result.read_text())
    parameters = document["parameters"]
    settings = TrainingSettings(**{**parameters, "log_to_wandb": False, "checkpoints": 0})
    config = build_runner_config(settings)
    config.use_cached_activations = False
    config.cached_activations_path = None
    sae = SAE.load_from_disk(config.output_path, device="cuda")
    # A later run of the same model and implementation saves its SAE to the same directory. sae_lens
    # writes the run's dead latent count into the SAE's metadata, which identifies the run.
    saved_dead = sae.cfg.metadata.num_dead_features
    run_dead = document["records"][0]["dead_latents"]
    if saved_dead != run_dead:
        raise ValueError(
            f"the SAE in {config.output_path} has {saved_dead} dead latents and the run has {run_dead}, "
            "so a later run has replaced it"
        )
    sae.eval()
    model = load_model(
        config.model_class_name,
        config.model_name,
        device="cuda",
        model_from_pretrained_kwargs=config.model_from_pretrained_kwargs,
        hook_names=[config.hook_name],
    )
    store = ActivationsStore.from_config(model, config, override_dataset=load_wikitext("validation"))
    excluded = store.exclude_special_tokens
    started = time.perf_counter()
    metrics, _ = run_evals(
        sae=sae,
        activation_store=store,
        model=model,
        activation_scaler=ActivationScaler(),
        eval_config=evaluation_config(batches),
        model_kwargs=config.model_kwargs,
        exclude_special_tokens=False if excluded is None else excluded.tolist(),
    )
    evaluation = {"batches": batches, "seconds": time.perf_counter() - started, **plain(metrics)}
    for record in document["records"]:
        record["saved_evaluation"] = evaluation
    result.write_text(json.dumps(document, indent=2))
    return evaluation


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
