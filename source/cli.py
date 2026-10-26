"""
The `fsae` command. Run `uv run fsae <command> --help` for the options of each command.

env       prints the environment record that every result file contains
validate  compares one training step of a backend with sae_lens's dense step
kernels   runs the kernel microbenchmarks (E2), checking each kernel against a float64 reference
step      runs the training-step benchmark (E3) against the dense baseline
trace     traces the training step with Nsight Systems: launches, idle time, largest kernels
stages    splits the kernel time of the training step into the products and the other stages
counters  reads the DRAM traffic, L2 hit rate and occupancy of the kernels with Nsight Compute
cache     saves the base model's activations for training
train     trains an SAE end to end with sae_lens (E4)
plot      draws the report figures from benchmark results
summary   compares the speed and the quality of the finished training runs
"""

import argparse
import os
from pathlib import Path

from source.backends import BACKEND_NAMES
from source.configs import SHAPE_SETS, resolve_shapes
from source.paths import FIGURES_DIR, RESULTS_DIR, SCRATCH_DIR
from source.sae import IMPLEMENTATIONS, SPARSIFY

# These are the keys of BASE_MODELS in source/train.py. They are listed here so that --help works
# without importing sae_lens.
MODELS = ["gemma-270m", "qwen-0.6b", "gemma-1b", "qwen-1.7b"]
SHAPES_HELP = f"shape sets ({', '.join(SHAPE_SETS)}) or shape names (d640-n20k-k32, d640-n16k-k64, ...)"


def main(arguments: list[str] | None = None) -> None:
    # The CUDA caching allocator reads this variable when it starts, so it is set before any CUDA work.
    # Expandable segments let the allocator grow its blocks instead of fragmenting memory at large d_sae.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    parser = argparse.ArgumentParser(prog="fsae", description="Fused SAE kernels and their evaluation.")
    commands = parser.add_subparsers(required=True, metavar="command")

    env = commands.add_parser("env", help="print the environment record")
    env.set_defaults(command=run_env)

    validate = commands.add_parser("validate", help="check a training step against sae_lens")
    validate.add_argument("backend", choices=BACKEND_NAMES)
    validate.add_argument("--d-in", type=int, default=640)
    validate.add_argument("--d-sae", type=int, default=16_384)
    validate.add_argument("-k", type=int, default=64)
    validate.set_defaults(command=run_validate)

    kernels = commands.add_parser("kernels", help="kernel microbenchmarks (E2)")
    kernels.add_argument("--backends", nargs="+", default=list(BACKEND_NAMES), choices=BACKEND_NAMES)
    kernels.add_argument("--baseline", default="torch", choices=BACKEND_NAMES, help="speedup denominator")
    kernels.add_argument("--shapes", nargs="+", default=["dev", "auxk"], help=SHAPES_HELP)
    kernels.add_argument("--index-dtype", default="int64", choices=["int32", "int64"])
    add_data_argument(kernels)
    add_measurement_arguments(kernels)
    kernels.set_defaults(command=run_kernels)

    step = commands.add_parser("step", help="training-step benchmark (E3)")
    step.add_argument("--implementations", nargs="+", default=["dense", "triton"], choices=IMPLEMENTATIONS)
    step.add_argument("--shapes", nargs="+", default=["dev"], help=SHAPES_HELP)
    step.add_argument("--dead-fractions", nargs="+", type=float, default=[0.0, 0.3])
    add_data_argument(step)
    add_measurement_arguments(step)
    step.set_defaults(command=run_step)

    trace = commands.add_parser("trace", help="Nsight Systems trace of the training step")
    trace.add_argument("--implementations", nargs="+", default=["dense", "triton"], choices=IMPLEMENTATIONS)
    trace.add_argument("--shapes", nargs="+", default=["dev"], help=SHAPES_HELP)
    trace.add_argument("--dead-fractions", nargs="+", type=float, default=[0.0, 0.3])
    trace.add_argument("--steps", type=int, default=10, help="traced steps per implementation (default: 10)")
    add_data_argument(trace)
    add_output_arguments(trace)
    trace.set_defaults(command=run_trace)

    stages = commands.add_parser("stages", help="kernel time of the training step by stage")
    stages.add_argument("--implementations", nargs="+", default=["dense", "triton"], choices=IMPLEMENTATIONS)
    stages.add_argument("--shapes", nargs="+", default=["dev"], help=SHAPES_HELP)
    stages.add_argument("--dead-fractions", nargs="+", type=float, default=[0.0, 0.3])
    stages.add_argument("--steps", type=int, default=5, help="profiled steps per implementation (default: 5)")
    add_data_argument(stages)
    add_output_arguments(stages)
    stages.set_defaults(command=run_stages)

    counters = commands.add_parser("counters", help="Nsight Compute counters of the kernels")
    counters.add_argument("--backends", nargs="+", default=list(BACKEND_NAMES), choices=BACKEND_NAMES)
    counters.add_argument("--shapes", nargs="+", default=["dev", "auxk"], help=SHAPES_HELP)
    counters.add_argument("--index-dtype", default="int64", choices=["int32", "int64"])
    counters.add_argument(
        "--step", action="store_true", help="read the counters of every kernel of one training step instead"
    )
    counters.add_argument(
        "--implementations",
        nargs="+",
        default=["dense", "sparsify", "openai", "triton", "cuda"],
        choices=IMPLEMENTATIONS,
        help="the training steps that --step reads",
    )
    add_data_argument(counters)
    add_output_arguments(counters)
    counters.set_defaults(command=run_counters)

    cache = commands.add_parser("cache", help="save the base model's activations for training")
    cache.add_argument("--model", default="gemma-270m", choices=MODELS)
    cache.add_argument("--layer", type=int, help="layer of the base model to cache (default: the middle one)")
    cache.add_argument(
        "--tokens", type=int, default=1_048_576, help="tokens to cache, a multiple of 8192 (default: 1048576)"
    )
    cache.add_argument(
        "--out", type=Path, help="directory to write (default: scratch/activations/<model>-L<layer>/)"
    )
    cache.set_defaults(command=run_cache)

    train = commands.add_parser("train", help="train an SAE end to end (E4)")
    # The sparsify step does not run inside sae_lens's training runner, so it cannot train here.
    trainable = [name for name in IMPLEMENTATIONS if name != SPARSIFY]
    train.add_argument("--implementation", default="dense", choices=trainable)
    train.add_argument("--model", default="gemma-270m", choices=MODELS)
    train.add_argument(
        "--layer", type=int, help="layer of the base model to train on (default: the middle layer)"
    )
    train.add_argument(
        "--training-steps", type=int, default=2_500, help="steps of 4096 tokens (default: 2500)"
    )
    train.add_argument("--lr", type=float, help="learning rate (default: 2e-4 / sqrt(d_sae / 16384))")
    train.add_argument(
        "--store-batch-size", type=int, default=8, help="sequences per base model forward pass"
    )
    train.add_argument(
        "--buffer-batches", type=int, default=128, help="context windows in the activation buffer"
    )
    train.add_argument(
        "--checkpoints", type=int, default=0, help="checkpoints saved during training (default: 0)"
    )
    train.add_argument(
        "--cache", type=Path, help="train on activations saved by `fsae cache` for the same model and layer"
    )
    train.add_argument("--model-path", type=Path, help="load the base model from this directory")
    train.add_argument("--wandb-project", default="fused-sae-baselines")
    train.add_argument("--no-wandb", action="store_true", help="do not log to Weights & Biases")
    train.set_defaults(command=run_train)

    plot = commands.add_parser("plot", help="draw the report figures from benchmark results")
    plot.add_argument(
        "runs", nargs="*", type=Path, help="result files (default: the latest of each benchmark)"
    )
    plot.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    plot.add_argument("--out", type=Path, default=FIGURES_DIR)
    plot.add_argument(
        "--slides", action="store_true", help="draw the slide figures from the newest step and stage results"
    )
    plot.set_defaults(command=run_plot)

    summary = commands.add_parser("summary", help="compare the speed and quality of the training runs")
    summary.add_argument("--results-dir", type=Path, default=RESULTS_DIR / "train")
    summary.set_defaults(command=run_summary)

    options = parser.parse_args(arguments)
    options.command(options)


def add_measurement_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--warmup", type=int, default=3, help="untimed repetitions (default: 3)")
    parser.add_argument("--repetitions", type=int, default=10, help="timed repetitions (default: 10)")
    parser.add_argument("--energy-windows", type=int, default=3, help="energy windows (default: 3)")
    parser.add_argument(
        "--energy-duration", type=float, default=1.0, help="seconds per energy window (default: 1)"
    )
    parser.add_argument("--no-energy", action="store_true", help="skip the energy measurement")
    add_output_arguments(parser)


def add_data_argument(parser: argparse.ArgumentParser) -> None:
    # These are RANDOM and TRAINED in source/evaluation/trained.py. They are listed here so that --help
    # works without importing torch.
    parser.add_argument(
        "--data",
        default="random",
        choices=["random", "trained"],
        help="random inputs, or the weights, dead latents and last batch of the trained dense SAEs, "
        "which need --shapes proposal (default: random)",
    )


def add_output_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--no-save", action="store_true", help="print the table without saving the run")


def energy_protocol(options: argparse.Namespace):
    from source.evaluation.energy import EnergyProtocol

    return None if options.no_energy else EnergyProtocol(options.energy_windows, options.energy_duration)


# Each command imports its modules inside the function, so `fsae env` does not load sae_lens.


def run_env(options: argparse.Namespace) -> None:
    from source.evaluation.environment import collect_environment

    print(collect_environment())


def run_validate(options: argparse.Namespace) -> None:
    from sae_lens import TopKTrainingSAEConfig

    from source.sae.validation import compare_with_sae_lens

    config = TopKTrainingSAEConfig(
        d_in=options.d_in, d_sae=options.d_sae, k=options.k, dtype="float32", device="cuda"
    )
    comparison = compare_with_sae_lens(options.backend, config)
    print(comparison)
    raise SystemExit(0 if comparison.passed else 1)


def run_kernels(options: argparse.Namespace) -> None:
    import torch

    from source.evaluation.kernels import run_kernel_benchmark
    from source.evaluation.timing import TimingProtocol

    records = run_kernel_benchmark(
        backends=options.backends,
        shapes=resolve_shapes(options.shapes),
        baseline=options.baseline,
        protocol=TimingProtocol(options.warmup, options.repetitions),
        energy=energy_protocol(options),
        index_dtype=getattr(torch, options.index_dtype),
        results=None if options.no_save else options.results_dir,
        data=options.data,
    )
    # The job fails if any kernel gave a wrong answer.
    raise SystemExit(1 if any(record["status"] == "incorrect" for record in records) else 0)


def run_step(options: argparse.Namespace) -> None:
    from source.evaluation.step import run_step_benchmark
    from source.evaluation.timing import TimingProtocol

    run_step_benchmark(
        implementations=options.implementations,
        shapes=resolve_shapes(options.shapes),
        dead_fractions=options.dead_fractions,
        protocol=TimingProtocol(options.warmup, options.repetitions),
        energy=energy_protocol(options),
        results=None if options.no_save else options.results_dir,
        data=options.data,
    )


def run_trace(options: argparse.Namespace) -> None:
    from source.evaluation.trace import run_trace_benchmark

    run_trace_benchmark(
        implementations=options.implementations,
        shapes=resolve_shapes(options.shapes),
        dead_fractions=options.dead_fractions,
        steps=options.steps,
        results=None if options.no_save else options.results_dir,
        data=options.data,
    )


def run_stages(options: argparse.Namespace) -> None:
    from source.evaluation.stages import run_stage_benchmark

    run_stage_benchmark(
        implementations=options.implementations,
        shapes=resolve_shapes(options.shapes),
        dead_fractions=options.dead_fractions,
        steps=options.steps,
        results=None if options.no_save else options.results_dir,
        data=options.data,
    )


def run_counters(options: argparse.Namespace) -> None:
    import torch

    from source.evaluation.counters import run_counter_benchmark, run_step_counter_benchmark

    if options.step:
        run_step_counter_benchmark(
            implementations=options.implementations,
            shapes=resolve_shapes(options.shapes),
            results=None if options.no_save else options.results_dir,
            data=options.data,
        )
        return
    run_counter_benchmark(
        backends=options.backends,
        shapes=resolve_shapes(options.shapes),
        index_dtype=getattr(torch, options.index_dtype),
        results=None if options.no_save else options.results_dir,
        data=options.data,
    )


def run_cache(options: argparse.Namespace) -> None:
    from source.train import TrainingSettings, cache_activations, exit_without_teardown

    settings = TrainingSettings(model=options.model, layer=options.layer)
    path = options.out or SCRATCH_DIR / "activations" / f"{options.model}-L{settings.layer}"
    cache_activations(settings, options.tokens, path)
    exit_without_teardown()


def run_train(options: argparse.Namespace) -> None:
    from source.train import TrainingSettings, exit_without_teardown, train

    settings = TrainingSettings(
        implementation=options.implementation,
        model=options.model,
        layer=options.layer,
        training_steps=options.training_steps,
        lr=options.lr,
        store_batch_size_prompts=options.store_batch_size,
        n_batches_in_buffer=options.buffer_batches,
        checkpoints=options.checkpoints,
        cache=options.cache,
        model_path=options.model_path,
        wandb_project=options.wandb_project,
        log_to_wandb=not options.no_wandb,
    )
    train(settings)
    exit_without_teardown()


def run_plot(options: argparse.Namespace) -> None:
    from source.plots import latest_runs, plot_run

    if options.slides:
        from source.slides import draw

        for path in draw(options.out, options.results_dir):
            print(f"wrote {path}")
        return
    runs = options.runs or latest_runs(options.results_dir)
    for run in runs:
        for path in plot_run(run, options.out):
            print(f"wrote {path}")


def run_summary(options: argparse.Namespace) -> None:
    from source.evaluation.summary import print_summary

    print_summary(options.results_dir)


if __name__ == "__main__":
    main()
