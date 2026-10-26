"""
Records the speed, energy and quality of an SAE training run, with or without wandb.

sae_lens computes its quality metrics only when it logs to wandb. The recorder wraps the trainer's
step method instead, so the same measurements happen in every run.

- Every step is timed with its own pair of CUDA events. The events cover the SAE's forward pass,
  backward pass and optimizer step, and leave out the time spent producing the batch.
- The training metrics of every `log_interval`-th step are kept. They are the loss terms, the
  explained variance, the L0, the dead latents and the learning rate.
- sae_lens's evaluations run every `evaluation_interval` steps and after the last step. They run
  the base model on text from `store` with and without the SAE, and report the change in cross-entropy loss,
  the explained variance, the MSE, the L0 and the norm ratio. An evaluation that runs out of GPU
  memory is recorded as an error, and training continues.
- The energy and the wall time of the training loop are read around the whole loop, and the energy
  and time of the evaluations are subtracted.
"""

import time
from contextlib import nullcontext

import torch
from sae_lens.evals import EvalConfig, run_evals
from sae_lens.training.prefetch import PrefetchingIterator

from source.evaluation.energy import EnergyMeter, PowerSampler
from source.evaluation.timing import Timing

# The first steps include torch.compile and Triton autotuning, so their times are kept in the record
# but left out of the step timing summary.
UNTIMED_STEPS = 100
# One evaluation batch is one context window of 1,024 tokens. One window at a time keeps the base
# model's logits small, which is 1.07 GB in float32 for Gemma 3's 262,144-token vocabulary.
EVALUATION_BATCHES = 4
FINAL_EVALUATION_BATCHES = 64


class EnergyWindow:
    """Measures the GPU energy between its creation and `stop`, in joules."""

    def __init__(self, meter: EnergyMeter):
        self.meter = meter
        torch.cuda.synchronize()
        if meter.source == "counter":
            self.before = meter.read_counter()
        else:
            self.sampler = PowerSampler(meter)
            self.sampler.start()

    def stop(self) -> float:
        torch.cuda.synchronize()
        if self.meter.source == "counter":
            return self.meter.read_counter() - self.before
        return self.sampler.stop()


def plain(value):
    """Turns tensors and other numbers in nested dictionaries and lists into JSON values."""
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [plain(item) for item in value]
    if isinstance(value, torch.Tensor):
        return value.item() if value.numel() == 1 else value.tolist()
    if hasattr(value, "item"):
        return value.item()
    return value


class TrainingRecorder:
    """
    Measures one training run of an sae_lens SAETrainer.

    The recorder replaces `trainer.step`, which SAETrainer.fit calls once per step. It must be
    created after the base model is loaded and while the GPU is idle, because EnergyMeter measures
    the idle power when it is created.
    """

    def __init__(
        self, trainer, model, store, model_kwargs: dict, log_interval: int, evaluation_interval: int
    ):
        self.trainer = trainer
        self.model = model
        self.store = store
        self.model_kwargs = model_kwargs
        self.log_interval = log_interval
        self.evaluation_interval = evaluation_interval
        self.meter = EnergyMeter()
        self.inner_step = trainer.step
        trainer.step = self.step

        self.starts: list[torch.cuda.Event] = []
        self.ends: list[torch.cuda.Event] = []
        self.history: list[dict] = []
        self.evaluations: list[dict] = []
        self.evaluation_seconds = 0.0
        self.evaluation_joules = 0.0
        self.window: EnergyWindow | None = None
        self.started = 0.0
        self.seconds: float | None = None
        self.joules: float | None = None
        self.peak_memory_bytes: int | None = None
        # The raw activations of the last step, which the benchmarks with trained data run on.
        self.last_batch: torch.Tensor | None = None

    def step(self, batch: torch.Tensor):
        trainer = self.trainer
        if self.window is None:
            torch.cuda.reset_peak_memory_stats()
            self.window = EnergyWindow(self.meter)
            self.started = time.perf_counter()

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        output = self.inner_step(batch)
        end.record()
        self.starts.append(start)
        self.ends.append(end)

        # SAETrainer.fit advances n_training_steps after the step, so this is the 1-based step number.
        number = trainer.n_training_steps + 1
        if number % self.log_interval == 0:
            metrics = trainer.build_train_step_log_dict(output, trainer.n_training_samples)
            self.history.append({"step": number, **plain(metrics)})
        last = trainer.n_training_samples >= trainer.cfg.total_training_samples
        if last:
            self.last_batch = batch.detach()
            self.evaluate(number, FINAL_EVALUATION_BATCHES)
            self.seconds = time.perf_counter() - self.started - self.evaluation_seconds
            self.joules = self.window.stop() - self.evaluation_joules
            self.peak_memory_bytes = torch.cuda.max_memory_allocated()
        elif number % self.evaluation_interval == 0:
            self.evaluate(number, EVALUATION_BATCHES)
        return output

    @torch.no_grad()
    def evaluate(self, number: int, batches: int) -> None:
        """Runs sae_lens's evaluations on the next `batches` context windows of the store's text."""
        window = EnergyWindow(self.meter)
        started = time.perf_counter()
        sae = self.trainer.sae
        sae.eval()
        config = EvalConfig(
            batch_size_prompts=1,
            n_eval_reconstruction_batches=batches,
            n_eval_sparsity_variance_batches=batches,
            # The KL divergence holds several more vocabulary-sized tensors per window. With it, the
            # first Gemma 3 270M evaluation ran out of memory on the 11 GB RTX 2080 Ti. sae_lens's
            # own evaluator leaves it out too.
            compute_kl=False,
            compute_ce_loss=True,
            compute_l2_norms=True,
            compute_sparsity_metrics=True,
            compute_variance_metrics=True,
        )
        excluded = self.store.exclude_special_tokens
        # The evaluations read text from the activation store, which a prefetching thread also reads.
        provider = self.trainer.data_provider
        pause = provider.paused() if isinstance(provider, PrefetchingIterator) else nullcontext()
        try:
            with pause:
                metrics, _ = run_evals(
                    sae=sae,
                    activation_store=self.store,
                    model=self.model,
                    activation_scaler=self.trainer.activation_scaler,
                    eval_config=config,
                    model_kwargs=self.model_kwargs,
                    exclude_special_tokens=False if excluded is None else excluded.tolist(),
                )
            result = plain(metrics)
        except torch.OutOfMemoryError as error:
            result = {"error": str(error)}
            torch.cuda.empty_cache()
        sae.train()
        joules = window.stop()
        seconds = time.perf_counter() - started
        self.evaluation_joules += joules
        self.evaluation_seconds += seconds
        self.evaluations.append({"step": number, "batches": batches, "seconds": seconds, **result})
        print(f"evaluation at step {number}: {result}")

    def summary(self) -> dict:
        """Returns the measurements of the finished run."""
        if self.seconds is None or self.joules is None:
            raise RuntimeError("the run has not finished its last step")
        torch.cuda.synchronize()
        samples = [start.elapsed_time(end) for start, end in zip(self.starts, self.ends, strict=True)]
        tokens = self.trainer.n_training_samples
        return {
            "steps": len(samples),
            "tokens": tokens,
            "untimed_steps": UNTIMED_STEPS,
            "step_timing": Timing(tuple(samples[UNTIMED_STEPS:])).summary(),
            "untimed_samples_ms": samples[:UNTIMED_STEPS],
            # The loop time includes producing each batch, from the cache or from the base model.
            "loop_seconds": self.seconds,
            "tokens_per_second": tokens / self.seconds,
            "energy": {
                "joules": self.joules,
                "dynamic_joules": self.joules - self.meter.idle_watts * self.seconds,
                "joules_per_step": self.joules / len(samples),
                "idle_watts": self.meter.idle_watts,
                "source": self.meter.source,
            },
            "peak_memory_bytes": self.peak_memory_bytes,
            "evaluation_seconds": self.evaluation_seconds,
            "history": self.history,
            "evaluations": self.evaluations,
        }
