"""
The `fsae` command. Run `uv run fsae <command> --help` for the options of each command.

env       prints the environment record that every result file contains
validate  compares one training step of a backend with sae_lens's dense step
kernels   runs the kernel microbenchmarks, checking each kernel against a float64 reference
encoder   times the fused encoder against the dense product and torch.topk
step      runs the training step benchmark against the dense baseline
trace     traces the training step with Nsight Systems: launches, idle time, largest kernels
stages    splits the kernel time of the training step into the products and the other stages
counters  reads the DRAM traffic, L2 hit rate and occupancy of the kernels with Nsight Compute
cache     saves the base model's activations for training
train     trains an SAE end to end with sae_lens
evaluate  evaluates the saved SAEs of finished training runs on the same validation text
plot      draws the report figures from benchmark results
summary   compares the speed and the quality of the finished training runs
inputs    describes the selections, tiles and offset of the trained SAEs
components splits the stage times of each step into the same components, with their speedups
seeds     prints the spread of the training quality over seeds
intervals prints the bootstrap intervals of the speedups and the spread between runs
"""

import argparse
import os
from pathlib import Path

from fsae.configs import SHAPE_SETS, resolve_shapes
from fsae.kernels import BACKEND_NAMES, TILED
from fsae.paths import FIGURES_DIR, RESULTS_DIR, SCRATCH_DIR
from fsae.sae import IMPLEMENTATIONS, SPARSIFY

# These are the keys of BASE_MODELS in fsae/train.py. They are listed here so that --help works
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

    kernels = commands.add_parser("kernels", help="kernel microbenchmarks")
    # cuda-tiled is the CUDA backend with the shared-row decoder, decode_tiles, as its sparse_decode.
    kernels.add_argument(
        "--backends", nargs="+", default=list(BACKEND_NAMES), choices=[*BACKEND_NAMES, "cuda" + TILED]
    )
    kernels.add_argument("--baseline", default="torch", choices=BACKEND_NAMES, help="speedup denominator")
    kernels.add_argument("--shapes", nargs="+", default=["dev", "auxk"], help=SHAPES_HELP)
    kernels.add_argument("--index-dtype", default="int64", choices=["int32", "int64"])
    add_data_argument(kernels, zipf=True)
    add_measurement_arguments(kernels)
    kernels.set_defaults(command=run_kernels)

    encoder = commands.add_parser("encoder", help="fused encoder against the dense product and top-k")
    encoder.add_argument(
        "--backends", nargs="+", default=["triton", "cuda"], choices=[*BACKEND_NAMES, "cuda-threshold"]
    )
    encoder.add_argument("--shapes", nargs="+", default=["models"], help=SHAPES_HELP)
    encoder.add_argument("--warmup", type=int, default=3, help="untimed repetitions (default: 3)")
    encoder.add_argument("--repetitions", type=int, default=10, help="timed repetitions (default: 10)")
    add_data_argument(encoder)
    add_output_arguments(encoder)
    encoder.set_defaults(command=run_encoder)

    backward = commands.add_parser(
        "backward", help="fused backward kernels and strategies against separate ones"
    )
    backward.add_argument("--backends", nargs="+", default=["cuda", "openai"], choices=BACKEND_NAMES)
    backward.add_argument("--shapes", nargs="+", default=["models"], help=SHAPES_HELP)
    backward.add_argument("--warmup", type=int, default=3, help="untimed repetitions (default: 3)")
    backward.add_argument("--repetitions", type=int, default=20, help="timed repetitions (default: 20)")
    add_data_argument(backward, zipf=True)
    add_output_arguments(backward)
    backward.set_defaults(command=run_backward)

    step = commands.add_parser("step", help="training-step benchmark")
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

    train = commands.add_parser("train", help="train an SAE end to end")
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
        "--dead-feature-window",
        type=int,
        default=500,
        help="steps without firing after which a latent counts as dead (default: 500)",
    )
    train.add_argument(
        "--decoder-bias",
        default="mean",
        choices=["zero", "mean", "median"],
        help="where b_dec starts: zero, the mean activation, or their geometric median (default: mean)",
    )
    train.add_argument(
        "--unit-norm-decoder", action="store_true", help="keep every decoder row at norm 1 (Gao et al. 2024)"
    )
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
    train.add_argument(
        "--seed", type=int, default=42, help="seed of the initial weights and the data shuffle (default: 42)"
    )
    train.add_argument("--wandb-project", default="fused-sae-baselines")
    train.add_argument("--no-wandb", action="store_true", help="do not log to Weights & Biases")
    train.set_defaults(command=run_train)

    evaluate = commands.add_parser(
        "evaluate", help="evaluate the saved SAEs of training runs on the same validation text"
    )
    evaluate.add_argument("results", nargs="+", type=Path, help="result files in test/results/train/")
    evaluate.add_argument(
        "--batches", type=int, default=64, help="context windows of 1,024 tokens (default: 64)"
    )
    evaluate.set_defaults(command=run_evaluate)

    plot = commands.add_parser("plot", help="draw the report figures from benchmark results")
    plot.add_argument(
        "runs", nargs="*", type=Path, help="result files (default: the latest of each benchmark)"
    )
    plot.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    plot.add_argument(
        "--out",
        type=Path,
        help="figure directory (default: docs/figures, or docs/figures/slides with --slides)",
    )
    plot.add_argument(
        "--slides", action="store_true", help="draw the slide figures from the newest step and stage results"
    )
    plot.add_argument(
        "--report", action="store_true", help="draw the report figures at the size of the report"
    )
    plot.set_defaults(command=run_plot)

    summary = commands.add_parser("summary", help="compare the speed and quality of the training runs")
    summary.add_argument("--results-dir", type=Path, default=RESULTS_DIR / "train")
    summary.set_defaults(command=run_summary)

    described = commands.add_parser(
        "inputs", help="selection, tile and offset statistics of the trained SAEs"
    )
    described.add_argument("--shapes", nargs="+", default=["models"], help=SHAPES_HELP)
    described.add_argument("--no-save", action="store_true", help="print the tables without saving the run")
    described.add_argument(
        "--batches",
        type=int,
        default=0,
        help="also test the tile model on this many new validation batches, which runs the base models",
    )
    described.set_defaults(command=run_inputs)

    parts = commands.add_parser("components", help="time and speedup of each component of the step")
    parts.add_argument("run", type=Path, help="stage result file in test/results/stages/")
    parts.set_defaults(command=run_components)

    seeds = commands.add_parser("seeds", help="spread of the training quality over seeds")
    seeds.add_argument("--results-dir", type=Path, default=RESULTS_DIR / "train")
    seeds.set_defaults(command=run_seeds)

    intervals = commands.add_parser("intervals", help="bootstrap intervals and run-to-run spread")
    intervals.add_argument("run", type=Path, help="step result file whose speedups get intervals")
    intervals.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    intervals.set_defaults(command=run_intervals)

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


def add_data_argument(parser: argparse.ArgumentParser, zipf: bool = False) -> None:
    # These are RANDOM, ZIPF and TRAINED in fsae/evaluation/trained.py. They are listed here so that
    # --help works without importing torch. Only the kernel benchmarks take Zipf indices.
    parser.add_argument(
        "--data",
        default="random",
        choices=["random", "zipf", "trained"] if zipf else ["random", "trained"],
        help="random inputs, "
        + ("random inputs with zipf-distributed indices, " if zipf else "")
        + "or the weights, dead latents and last batch of the trained dense SAEs, "
        "which need --shapes models (default: random)",
    )


def add_output_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--no-save", action="store_true", help="print the table without saving the run")


def energy_protocol(options: argparse.Namespace):
    from fsae.evaluation.energy import EnergyProtocol

    return None if options.no_energy else EnergyProtocol(options.energy_windows, options.energy_duration)


# Each command imports its modules inside the function, so `fsae env` does not load sae_lens.


def run_env(options: argparse.Namespace) -> None:
    from fsae.evaluation.environment import collect_environment

    print(collect_environment())


def run_validate(options: argparse.Namespace) -> None:
    from sae_lens import TopKTrainingSAEConfig

    from fsae.checks.step import compare_with_sae_lens

    config = TopKTrainingSAEConfig(
        d_in=options.d_in, d_sae=options.d_sae, k=options.k, dtype="float32", device="cuda"
    )
    comparison = compare_with_sae_lens(options.backend, config)
    print(comparison)
    raise SystemExit(0 if comparison.passed else 1)


def run_kernels(options: argparse.Namespace) -> None:
    import torch

    from fsae.evaluation.kernels import run_kernel_benchmark
    from fsae.evaluation.timing import TimingProtocol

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


def run_backward(options: argparse.Namespace) -> None:
    from fsae.evaluation.backward import run_backward_benchmark
    from fsae.evaluation.timing import TimingProtocol

    records = run_backward_benchmark(
        backends=options.backends,
        shapes=resolve_shapes(options.shapes),
        protocol=TimingProtocol(options.warmup, options.repetitions),
        results=None if options.no_save else options.results_dir,
        data=options.data,
    )
    # The job fails if any fused kernel gave another result than the separate ones.
    raise SystemExit(1 if any(record["status"] == "incorrect" for record in records) else 0)


def run_encoder(options: argparse.Namespace) -> None:
    from fsae.evaluation.encoder import run_encoder_benchmark
    from fsae.evaluation.timing import TimingProtocol

    records = run_encoder_benchmark(
        backends=options.backends,
        shapes=resolve_shapes(options.shapes),
        protocol=TimingProtocol(options.warmup, options.repetitions),
        results=None if options.no_save else options.results_dir,
        data=options.data,
    )
    # The job fails if the fused encoder selected other latents than torch.topk.
    raise SystemExit(1 if any(record["status"] == "incorrect" for record in records) else 0)


def run_step(options: argparse.Namespace) -> None:
    from fsae.evaluation.step import run_step_benchmark
    from fsae.evaluation.timing import TimingProtocol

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
    from fsae.evaluation.trace import run_trace_benchmark

    run_trace_benchmark(
        implementations=options.implementations,
        shapes=resolve_shapes(options.shapes),
        dead_fractions=options.dead_fractions,
        steps=options.steps,
        results=None if options.no_save else options.results_dir,
        data=options.data,
    )


def run_stages(options: argparse.Namespace) -> None:
    from fsae.evaluation.stages import run_stage_benchmark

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

    from fsae.evaluation.counters import run_counter_benchmark, run_step_counter_benchmark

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
    from fsae.train import TrainingSettings, cache_activations, exit_without_teardown

    settings = TrainingSettings(model=options.model, layer=options.layer)
    path = options.out or SCRATCH_DIR / "activations" / f"{options.model}-L{settings.layer}"
    cache_activations(settings, options.tokens, path)
    exit_without_teardown()


def run_train(options: argparse.Namespace) -> None:
    from fsae.train import TrainingSettings, exit_without_teardown, train

    settings = TrainingSettings(
        implementation=options.implementation,
        model=options.model,
        layer=options.layer,
        training_steps=options.training_steps,
        lr=options.lr,
        dead_feature_window=options.dead_feature_window,
        decoder_bias=options.decoder_bias,
        unit_norm_decoder=options.unit_norm_decoder,
        store_batch_size_prompts=options.store_batch_size,
        n_batches_in_buffer=options.buffer_batches,
        checkpoints=options.checkpoints,
        cache=options.cache,
        model_path=options.model_path,
        wandb_project=options.wandb_project,
        log_to_wandb=not options.no_wandb,
        seed=options.seed,
    )
    train(settings)
    exit_without_teardown()


def run_evaluate(options: argparse.Namespace) -> None:
    import gc

    import torch

    from fsae.train import evaluate_saved, exit_without_teardown

    failed = False
    for result in options.results:
        # The previous run's base model must leave the GPU before the next one loads.
        gc.collect()
        torch.cuda.empty_cache()
        try:
            print(f"{result}: {evaluate_saved(result, options.batches)}")
        except ValueError as error:
            print(f"{result}: not evaluated, because {error}")
            failed = True
    exit_without_teardown(1 if failed else 0)


def run_plot(options: argparse.Namespace) -> None:
    from fsae.evaluation.plots import latest_runs, plot_run

    if options.report:
        from fsae.evaluation.slides import draw_report

        for path in draw_report(options.out or FIGURES_DIR / "report", options.results_dir):
            print(f"wrote {path}")
        return
    if options.slides:
        from fsae.evaluation.slides import draw

        for path in draw(options.out or FIGURES_DIR / "slides", options.results_dir):
            print(f"wrote {path}")
        return
    runs = options.runs or latest_runs(options.results_dir)
    for run in runs:
        for path in plot_run(run, options.out or FIGURES_DIR):
            print(f"wrote {path}")


def run_summary(options: argparse.Namespace) -> None:
    from fsae.evaluation.summary import print_summary

    print_summary(options.results_dir)


def run_inputs(options: argparse.Namespace) -> None:
    from fsae.evaluation.inputs import run_inputs_benchmark

    run_inputs_benchmark(options.shapes, save=not options.no_save, batches=options.batches)


def run_components(options: argparse.Namespace) -> None:
    from fsae.evaluation.components import print_components

    print_components(options.run)


def run_seeds(options: argparse.Namespace) -> None:
    from fsae.evaluation.summary import print_seeds

    print_seeds(options.results_dir)


def run_intervals(options: argparse.Namespace) -> None:
    from fsae.evaluation.intervals import print_intervals

    print_intervals(options.run, options.results_dir)


if __name__ == "__main__":
    main()
