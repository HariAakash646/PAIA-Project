"""
Draws the two report figures from the newest result files in test/results/. The figures of the final
slides also use the style and the helpers in this module.

The figures use the shapes of MODEL_CONFIGS, named by their base models, and the implementations keep
the colours of fsae.evaluation.plots.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from fsae.configs import MODEL_CONFIGS
from fsae.evaluation.plots import INK, apply_style, load_run

WIDTH = 4.6
HEIGHT = 2.8
# The report figures in inches. The text block of the report is 6.3 inches wide.
REPORT_FULL = (6.3, 2.3)
REPORT_HALF = (4.4, 2.6)

# The model names on the x axes, with a line break so that four of them fit side by side.
MODELS = {shape.name: shape.base_model.replace(" ", "\n", 1) for shape in MODEL_CONFIGS}
SHAPES = [shape.name for shape in MODEL_CONFIGS]


def style() -> None:
    """Sets the report style with larger text for a slide."""
    apply_style()
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
        }
    )


def report_style() -> None:
    """Sets the report style, in which every text of a figure is 9 pt, the size of the report's tables."""
    apply_style()
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8,
        }
    )


# The base models of the training runs, in the order of MODEL_CONFIGS, with colours that pass the
# palette validator in this order.
TRAINED_MODELS = {
    "gemma-270m": "#8e2f63",
    "qwen-0.6b": "#e48bb4",
    "gemma-1b": "#6c3483",
    "qwen-1.7b": "#b88bc9",
}
# The smallest vertical distance between two line labels, in percentage points.
LABEL_GAP = 8.0
# The lowest height of a label at the end of a line, in percent, so that no label touches the x axis.
LABEL_FLOOR = 6.0
MODEL_NAMES = {
    "gemma-270m": "Gemma 3 270M",
    "qwen-0.6b": "Qwen3 0.6B",
    "gemma-1b": "Gemma 3 1B",
    "qwen-1.7b": "Qwen3 1.7B",
}


def dead_latents(runs: list[dict], size: tuple[float, float] = (WIDTH, HEIGHT)) -> Figure | None:
    """
    Plots the share of dead latents over training for each base model.

    Each model gets its newest 5000-step run with the default settings, dense if one exists and cuda
    otherwise. A latent is dead after 500 steps without firing, so the AuxK loss starts at step 500.
    It returns None if no such run exists.
    """
    chosen = {}
    for run in runs:
        parameters = run["parameters"]
        record = run["records"][-1]
        if (
            record["steps"] != 5000
            or parameters.get("dead_feature_window") != 500
            or parameters.get("decoder_bias") != "mean"
            or parameters.get("unit_norm_decoder")
            or parameters.get("lr") is not None
            or record["implementation"] not in ("dense", "cuda")
        ):
            continue
        model = record["model"]
        # The runs come oldest first, and a dense run replaces a cuda run.
        earlier = chosen.get(model, {}).get("implementation")
        replaces = record["implementation"] == "dense" or earlier == "cuda"
        if model not in chosen or replaces:
            chosen[model] = record
    if not chosen:
        return None
    figure, axes = plt.subplots(layout="constrained", figsize=size)
    ends = {}
    for model, color in TRAINED_MODELS.items():
        if model not in chosen:
            continue
        record = chosen[model]
        steps = [entry["step"] for entry in record["history"]]
        shares = [100 * entry["sparsity/dead_features"] / record["d_sae"] for entry in record["history"]]
        axes.plot(steps, shares, color=color, linewidth=2)
        name = MODEL_NAMES[model] + ("" if record["implementation"] == "dense" else " (cuda)")
        ends[f"{name}, {shares[-1]:.0f}%"] = (steps[-1], shares[-1])
    # We raise the labels at the line ends so that each is at least LABEL_GAP above the one below. The
    # lowest label is at least LABEL_FLOOR above the x axis.
    height = None
    for label, (step, share) in sorted(ends.items(), key=lambda item: item[1][1]):
        height = max(share, LABEL_FLOOR) if height is None else max(share, height + LABEL_GAP)
        axes.text(step + 80, height, label, fontsize=plt.rcParams["legend.fontsize"], color=INK, va="center")
    axes.set_xlim(0, 6900)
    axes.set_ylim(0, 100)
    axes.set_xlabel("training step (4096 tokens)")
    axes.set_ylabel("% of latents dead")
    axes.set_title("dead latents, 500-step window, lower is better")
    return figure


# The causes that keep the fused step above one encoder product, in the order of the bar segments, as
# (label, colour). The first segment is the dense encoder product itself, which a sparse step cannot
# avoid.
CAUSES = (
    ("encoder product (cuBLAS)", "#5f5e5a"),
    ("encoder selection", "#6c3483"),
    ("top-k of candidates", "#e9a3c3"),
    ("sparse decode", "#8e2f63"),
    ("fused decoder backward", "#d36f9e"),
    ("fused encoder backward", "#d9c2e3"),
    ("elementwise", "#a5609d"),
    ("optimizer", "#c9c7c1"),
)


def stage_ms(record: dict, *names: str) -> float:
    return sum(record["stages"].get(name, {"ms": 0.0})["ms"] for name in names)


def causes(fused: dict, dense: dict) -> dict[str, float]:
    """
    Splits the kernel time of a fused step into the dense encoder product and the causes above it.

    The dense step's encoder product stage is one cuBLAS product, so the fused step's encoder stage
    minus that time is the cost of the fused encoder's selection and of the products of the tokens that
    fall back.
    The stage results keep the three slowest kernels of each stage by name, and the rest of the
    sparse stage is counted as sparse decode, its slowest kernel.
    """
    # Every dense step runs one encoder product. In some runs, the profiler links the product kernel to
    # its operation in only some of the profiled steps. We therefore divide by the share of linked steps.
    linked = dense["stages"]["encoder product"]["operations"]
    product = stage_ms(dense, "encoder product") / linked
    sparse = {"sparse decode": 0.0, "fused decoder backward": 0.0, "fused encoder backward": 0.0}
    for kernel in fused["stages"]["sparse operations"]["kernels"]:
        name = kernel["name"]
        if "decode_backward" in name:
            sparse["fused decoder backward"] += kernel["ms"]
        elif "scatter_add" in name or "encode_backward" in name:
            sparse["fused encoder backward"] += kernel["ms"]
        else:
            sparse["sparse decode"] += kernel["ms"]
    sparse["sparse decode"] += stage_ms(fused, "sparse operations") - sum(sparse.values())
    return {
        "encoder product (cuBLAS)": product,
        "encoder selection": stage_ms(fused, "encoder product") - product,
        "top-k of candidates": stage_ms(fused, "top-k selection"),
        **sparse,
        "elementwise": stage_ms(fused, "forward elementwise", "backward elementwise", "unattributed"),
        "optimizer": stage_ms(fused, "optimizer", "gradient clipping"),
    }


def speedup_map(
    stages: dict, implementation: str = "cuda", size: tuple[float, float] = (WIDTH, HEIGHT), bar: float = 0.6
) -> Figure | None:
    """
    Plots the fused step of each model in units of one dense encoder product.

    One encoder product is the shortest step that a sparse step can reach, because top-k needs every
    pre-activation. The dense step's position on the same axis is the ceiling speedup of the whole
    step, and each segment after the first is a cause of the gap between the ceiling and the
    measured speedup. The label also gives the ceiling of the six matrix products alone, which leaves
    out the dense step's elementwise kernels, top-k and optimizer. The times are the kernel times of
    the stage benchmark on the trained SAEs. It returns None if the run lacks the dense or the fused
    step of some model.
    """
    found = {
        (record["shape"]["name"], record["implementation"]): record
        for record in stages["records"]
        if record["status"] == "ok"
    }
    shapes = [shape for shape in SHAPES if (shape, "dense") in found and (shape, implementation) in found]
    if not shapes:
        return None
    figure, axes = plt.subplots(layout="constrained", figsize=size)
    rows = range(len(shapes))
    for row, shape in zip(rows, shapes, strict=True):
        dense = found[(shape, "dense")]
        fused = found[(shape, implementation)]
        parts = causes(fused, dense)
        unit = parts["encoder product (cuBLAS)"]
        left = 0.0
        for label, colour in CAUSES:
            width = parts[label] / unit
            axes.barh(
                row,
                width,
                left=left,
                height=bar,
                color=colour,
                edgecolor="white",
                linewidth=0.8,
                label=label if row == 0 else None,
            )
            left += width
        ceiling = dense["kernel_ms"] / unit
        axes.plot(
            [ceiling, ceiling],
            [row - bar / 2 - 0.05, row + bar / 2 + 0.05],
            color=INK,
            linewidth=1.5,
            label="dense step" if row == 0 else None,
        )
        measured = dense["kernel_ms"] / fused["kernel_ms"]
        axes.text(
            left + 0.15,
            row,
            f"{measured:.1f}x faster than dense",
            va="center",
            fontsize=plt.rcParams["legend.fontsize"],
            color=INK,
        )
    axes.set_yticks(list(rows), [MODELS[shape].replace("\n", " ") for shape in shapes])
    axes.invert_yaxis()
    axes.set_xlim(
        0,
        max(
            found[(shape, "dense")]["kernel_ms"]
            / causes(found[(shape, implementation)], found[(shape, "dense")])["encoder product (cuBLAS)"]
            for shape in shapes
        )
        + 0.5,
    )
    axes.set_xlabel("step kernel time in dense encoder products, lower is better")
    axes.grid(axis="y", visible=False)
    axes.grid(axis="x", visible=True)
    axes.spines["left"].set_visible(False)
    figure.legend(ncols=4, loc="outside upper center", handlelength=1.0, columnspacing=0.8)
    return figure


def newest(results: Path, benchmark: str, keep) -> dict | None:
    """Returns the newest run of a benchmark for which `keep` is true, or None."""
    for path in sorted((results / benchmark).glob("*.json"), reverse=True):
        run = load_run(path)
        if keep(run):
            return run
    return None


def implementations(run: dict) -> set[str]:
    return {record.get("implementation") for record in run["records"]}


def draw_report(directory: Path, results: Path) -> list[Path]:
    """
    Draws the two report figures at the size at which the report prints them, into `directory`. It
    returns the files it wrote.
    """
    report_style()
    directory.mkdir(parents=True, exist_ok=True)
    mapped = newest(
        results,
        "stages",
        lambda run: {"dense", "cuda"} <= implementations(run) and run["parameters"].get("data") == "trained",
    )
    trains = [load_run(path) for path in sorted((results / "train").glob("*.json"))]
    figures = {
        "time_parts": mapped and speedup_map(mapped, size=REPORT_FULL, bar=0.45),
        "dead_latents": dead_latents(trains, size=REPORT_HALF),
    }
    written = []
    for name, figure in figures.items():
        if figure is None:
            continue
        target = directory / f"{name}.pdf"
        figure.savefig(target)
        plt.close(figure)
        written.append(target)
    return written
