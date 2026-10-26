"""
Figures for the slides, drawn from the newest result files in results/.

Each figure answers one question and fills the slide below its title. A 4:3 beamer slide is 12.8 cm
by 9.6 cm, so a figure is 4.6 by 2.8 inches and its text is 9 to 10 pt. Values are named on the plot
where a reader would otherwise look them up in a legend, and each axis says what it measures and
whether lower or higher is better. The figures use the four proposal shapes, named by their base
models, and the measurements without dead latents. The implementations keep the colours of the
report's figures.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from source.configs import PROPOSAL_CONFIGS
from source.plots import COLORS, INK, PEAK_FLOPS, SECONDARY_INK, apply_style, latest_run, load_run

WIDTH = 4.6
HEIGHT = 2.8

# The model names on the x axes, with a line break so that four of them fit side by side.
MODELS = {shape.name: shape.base_model.replace(" ", "\n", 1) for shape in PROPOSAL_CONFIGS}
SHAPES = [shape.name for shape in PROPOSAL_CONFIGS]
# The shape of the stage breakdown and the roofline.
EXAMPLE = "d1024-n32k-k32"

LABELS = {
    "dense": "dense (sae_lens)",
    "compiled": "compiled",
    "sparsify": "sparsify",
    "openai": "OpenAI kernels",
    "torch": "gather",
    "triton": "Triton (ours)",
    "cuda": "CUDA (ours)",
}
BASELINES = ("dense", "compiled", "sparsify", "openai", "torch")
OURS = ("triton", "cuda")

# The stages of the dense step, as (label, stage names in the stage result file).
STAGES = (
    ("five products that sparsity shrinks", ("decoder product", "latent gradient", "decoder weight gradient",
                                              "input gradient", "encoder weight gradient")),
    ("elementwise kernels", ("forward elementwise", "backward elementwise")),
    ("optimizer and gradient clipping", ("optimizer", "gradient clipping")),
    ("encoder product", ("encoder product",)),
    ("top-k selection", ("top-k selection",)),
)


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


def records(run: dict, implementations, fraction: float = 0.0) -> list[dict]:
    """Returns the finished records of a step run on the proposal shapes at one dead fraction."""
    return [
        record
        for record in run["records"]
        if record["status"] == "ok"
        and record["shape"]["name"] in MODELS
        and record["implementation"] in implementations
        and record["dead_fraction"] == fraction
    ]


def grouped_bars(axes, values: dict[tuple[str, str], float], series: list[str], label: str | None = None) -> None:
    """
    Draws vertical bars with one group per model and one bar per implementation in each group.

    If `label` is a format string, each bar carries its value above it.
    """
    width = 0.8 / len(series)
    for index, name in enumerate(series):
        positions = [SHAPES.index(shape) - 0.4 + width * (index + 0.5) for shape in SHAPES if (shape, name) in values]
        heights = [values[(shape, name)] for shape in SHAPES if (shape, name) in values]
        bars = axes.bar(positions, heights, width=width * 0.9, color=COLORS[name], label=LABELS[name])
        if label is not None:
            axes.bar_label(bars, [label.format(height) for height in heights], padding=1.5, fontsize=7.5,
                           color=SECONDARY_INK)
    axes.set_xticks(range(len(SHAPES)), [MODELS[shape] for shape in SHAPES])
    axes.set_xlim(-0.5, len(SHAPES) - 0.5)
    axes.spines["left"].set_visible(False)


def baselines(step: dict) -> Figure:
    """Plots the time per training step and the energy per billion tokens of every baseline."""
    rows = records(step, BASELINES)
    series = [name for name in BASELINES if any(row["implementation"] == name for row in rows)]
    times = {(row["shape"]["name"], row["implementation"]): row["timing"]["median_ms"] for row in rows}
    # The energy of one step on the batch, scaled to 10^9 tokens and converted from joules to kWh.
    energies = {
        (row["shape"]["name"], row["implementation"]): row["energy"]["median_j"] * 1e9 / row["shape"]["batch"] / 3.6e6
        for row in rows
        if "energy" in row
    }
    figure, (left, right) = plt.subplots(1, 2, layout="constrained", figsize=(WIDTH, HEIGHT))
    grouped_bars(left, times, series)
    left.set_title("time per training step (ms)")
    grouped_bars(right, energies, series)
    right.set_title("energy per billion tokens (kWh)")
    for axes in (left, right):
        axes.text(0.0, 0.97, "lower is better", transform=axes.transAxes, fontsize=8, color=SECONDARY_INK, va="top")
    handles, labels = left.get_legend_handles_labels()
    figure.legend(handles, labels, ncols=len(series), loc="outside upper center", handlelength=1.0,
                  columnspacing=1.0, fontsize=8)
    return figure


def dense_stages(stages: dict) -> Figure:
    """Plots where the GPU time of one dense step goes, one bar per stage, largest first."""
    record = next(
        record
        for record in stages["records"]
        if record["status"] == "ok"
        and record["implementation"] == "dense"
        and record["shape"]["name"] == EXAMPLE
        and record["dead_fraction"] == 0
    )
    total = record["kernel_ms"]
    times = {label: sum(record["stages"].get(name, {"ms": 0.0})["ms"] for name in names) for label, names in STAGES}
    labels = sorted(times, key=times.get)
    figure, axes = plt.subplots(layout="constrained", figsize=(WIDTH, HEIGHT * 0.85))
    bars = axes.barh(labels, [times[label] for label in labels], height=0.6, color=COLORS["dense"])
    axes.bar_label(
        bars, [f"{times[label]:.1f} ms, {100 * times[label] / total:.0f}%" for label in labels], padding=3, fontsize=9
    )
    axes.set_xlim(0, max(times.values()) * 1.35)
    axes.set_xlabel(f"GPU time per step (ms), of {total:.1f} ms in total")
    axes.set_title(f"dense step on {MODELS[EXAMPLE].replace(chr(10), ' ')}, 4096 tokens", loc="left")
    axes.grid(axis="y", visible=False)
    axes.grid(axis="x", visible=True)
    axes.spines["left"].set_visible(False)
    return figure


def roofline(counters: dict) -> Figure | None:
    """
    Places the sparse_decode kernel of each implementation on the roofline of the GPU.

    The sloped line is the peak DRAM bandwidth and the flat line is the peak FP32 rate. A kernel below
    the sloped line is limited by memory, and one below the flat line by arithmetic. Each point is
    named on the plot. It returns None if the counters lack the example shape or the GPU's peak rate.
    """
    peak = PEAK_FLOPS.get(counters["environment"]["gpu"])
    rows = [
        record
        for record in counters["records"]
        if record["status"] == "ok" and record["shape"]["name"] == EXAMPLE
    ]
    if peak is None or not rows:
        return None
    bandwidth = counters["environment"]["peak_bandwidth_gbs"] * 1e9
    ridge = peak / bandwidth
    points = {}
    for row in rows:
        operations = 2 * row["shape"]["batch"] * row["shape"]["k"] * row["shape"]["d_in"]
        traffic = row["dram_read_bytes"] + row["dram_write_bytes"]
        points[row["backend"]] = (operations / traffic, operations / row["duration"])

    figure, axes = plt.subplots(layout="constrained", figsize=(WIDTH, HEIGHT))
    low, high = 0.05, ridge * 8
    axes.plot([low, ridge, high], [low * bandwidth, peak, peak], color=INK, linewidth=1.4)
    # A dotted line at the ridge divides the two regions.
    axes.axvline(ridge, color=SECONDARY_INK, linewidth=0.8, linestyle=(0, (1, 2)))
    axes.text(0.07, peak * 0.5, "memory-bound region,\nlimited by DRAM bandwidth", fontsize=8.5, color=INK, va="top")
    axes.text(high / 1.2, peak / 6, "compute-bound region,\nlimited by FP32 rate", fontsize=8.5, color=INK, ha="right")
    axes.text(high / 1.2, peak * 1.3, f"peak {peak / 1e12:.1f} TFLOP/s", fontsize=8, color=SECONDARY_INK, ha="right")
    axes.text(ridge / 250, ridge / 250 * bandwidth * 2.6, f"peak {bandwidth / 1e9:.0f} GB/s", fontsize=8,
              color=SECONDARY_INK, ha="center", rotation=33)
    # The Triton and CUDA kernels sit at nearly the same point, so they share one label.
    names = {"torch": "gather", "openai": "OpenAI", "cuda": "Triton and CUDA (ours)"}
    places = {"torch": (1.4, 1.0, "left"), "openai": (0.7, 1.0, "right"), "cuda": (1.4, 1.0, "left")}
    for backend, (intensity, rate) in points.items():
        axes.plot(intensity, rate, "o", color=COLORS[backend], markersize=8, markeredgecolor="white",
                  markeredgewidth=0.8)
        if backend in names:
            dx, dy, align = places[backend]
            axes.text(intensity * dx, rate * dy, names[backend], fontsize=9, color=INK, va="center", ha=align)
    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.set_xlim(low, high)
    axes.set_ylim(low * bandwidth / 2, peak * 3)
    axes.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:g}"))
    axes.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value / 1e12:g}"))
    axes.set_xlabel("floating-point operations per DRAM byte")
    axes.set_ylabel("TFLOP/s, higher is better")
    axes.set_title(f"sparse_decode on {MODELS[EXAMPLE].replace(chr(10), ' ')}, from Nsight Compute", loc="left")
    axes.grid(axis="x", visible=True)
    return figure


def speedup(step: dict) -> Figure:
    """Plots how many times faster than the dense step our two steps are, with the ideal speedup."""
    rows = records(step, ("dense", *OURS))
    dense = {row["shape"]["name"]: row["timing"]["median_ms"] for row in rows if row["implementation"] == "dense"}
    values = {
        (row["shape"]["name"], row["implementation"]): dense[row["shape"]["name"]] / row["timing"]["median_ms"]
        for row in rows
        if row["implementation"] in OURS and row["shape"]["name"] in dense
    }
    ideal = {row["shape"]["name"]: row["ideal_speedup"] for row in rows}
    figure, axes = plt.subplots(layout="constrained", figsize=(WIDTH / 2, HEIGHT))
    grouped_bars(axes, values, list(OURS), label="{:.1f}")
    for index, shape in enumerate(SHAPES):
        axes.hlines(ideal[shape], index - 0.4, index + 0.4, color=INK, linewidth=1.4)
    axes.text(-0.4, max(ideal.values()) * 1.04, "ideal", fontsize=8.5, color=INK)
    axes.set_ylim(0, max(ideal.values()) * 1.18)
    axes.set_ylabel("times faster than dense")
    axes.tick_params(axis="x", labelsize=7.5)
    figure.legend(ncols=2, loc="outside upper center", handlelength=1.0, columnspacing=1.0, fontsize=8)
    return figure


def draw(directory: Path, results: Path) -> list[Path]:
    """Draws every slide figure into `directory` and returns the files it wrote."""
    style()
    directory.mkdir(parents=True, exist_ok=True)
    step = load_run(latest_run(results, "step"))
    figures = {
        "slide_baselines": baselines(step),
        "slide_stages": dense_stages(load_run(latest_run(results, "stages"))),
        "slide_roofline": roofline(load_run(latest_run(results, "counters"))),
        "slide_speedup": speedup(step),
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
