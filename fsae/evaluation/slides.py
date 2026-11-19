"""
Draws the figures for the slides from the newest result files in test/results/.

A 4:3 beamer slide is 12.8 cm by 9.6 cm, so a figure is 4.6 by 2.8 inches and its text is 9 to 10 pt.
The figures use the shapes of MODEL_CONFIGS, named by their base models, and the measurements
without dead latents. The implementations keep the colours of the report's figures.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from fsae.configs import MODEL_CONFIGS
from fsae.evaluation.plots import COLORS, INK, PEAK_FLOPS, SECONDARY_INK, apply_style, dead_title, load_run

WIDTH = 4.6
HEIGHT = 2.8
# The report figures in inches. The text block of the report is 6.3 inches wide.
REPORT_FULL = (6.3, 2.3)
REPORT_HALF = (4.4, 2.6)

# The model names on the x axes, with a line break so that four of them fit side by side.
MODELS = {shape.name: shape.base_model.replace(" ", "\n", 1) for shape in MODEL_CONFIGS}
SHAPES = [shape.name for shape in MODEL_CONFIGS]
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

# The stages of the dense step, as (label, stage names in the stage result file). The labels are short,
# because the stage plot is half as wide as the slide.
STAGES = (
    (
        "5 shrinkable\nproducts",
        (
            "decoder product",
            "latent gradient",
            "decoder weight gradient",
            "input gradient",
            "encoder weight gradient",
        ),
    ),
    ("elementwise", ("forward elementwise", "backward elementwise")),
    ("optimizer", ("optimizer", "gradient clipping")),
    ("encoder\nproduct", ("encoder product",)),
    ("top-k", ("top-k selection",)),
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


def records(run: dict, implementations, fraction: float = 0.0) -> list[dict]:
    """Returns the finished records of a step run on the MODEL_CONFIGS shapes at one dead fraction."""
    return [
        record
        for record in run["records"]
        if record["status"] == "ok"
        and record["shape"]["name"] in MODELS
        and record["implementation"] in implementations
        and record["dead_fraction"] == fraction
    ]


def grouped_bars(
    axes,
    values: dict[tuple[str, str], float],
    series: list[str],
    label: str | None = None,
    colors: dict[str, str] = COLORS,
    labels: dict[str, str] = LABELS,
    hollow=(),
) -> None:
    """
    Draws vertical bars with one group per model and one bar per series in each group.

    If `label` is a format string, each bar carries its value above it. A series in `hollow` is drawn
    as an outline in its colour.
    """
    width = 0.8 / len(series)
    for index, name in enumerate(series):
        positions = [
            SHAPES.index(shape) - 0.4 + width * (index + 0.5) for shape in SHAPES if (shape, name) in values
        ]
        heights = [values[(shape, name)] for shape in SHAPES if (shape, name) in values]
        if name in hollow:
            style = {"facecolor": "white", "edgecolor": colors[name], "linewidth": 1.0}
        else:
            style = {"color": colors[name]}
        bars = axes.bar(positions, heights, width=width * 0.9, label=labels[name], **style)
        if label is not None:
            axes.bar_label(
                bars,
                [label.format(height) for height in heights],
                padding=1.5,
                fontsize=7.5,
                color=SECONDARY_INK,
            )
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
        (row["shape"]["name"], row["implementation"]): row["energy"]["median_j"]
        * 1e9
        / row["shape"]["batch"]
        / 3.6e6
        for row in rows
        if "energy" in row
    }
    figure, (left, right) = plt.subplots(1, 2, layout="constrained", figsize=(WIDTH, HEIGHT))
    grouped_bars(left, times, series)
    left.set_title("time per training step (ms)")
    grouped_bars(right, energies, series)
    right.set_title("energy per billion tokens (kWh)")
    for axes in (left, right):
        axes.text(
            0.0, 0.97, "lower is better", transform=axes.transAxes, fontsize=8, color=SECONDARY_INK, va="top"
        )
    handles, labels = left.get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        ncols=len(series),
        loc="outside upper center",
        handlelength=1.0,
        columnspacing=1.0,
        fontsize=8,
    )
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
    times = {
        label: sum(record["stages"].get(name, {"ms": 0.0})["ms"] for name in names) for label, names in STAGES
    }
    labels = sorted(times, key=times.get)
    figure, axes = plt.subplots(layout="constrained", figsize=(WIDTH / 2, HEIGHT))
    bars = axes.barh(labels, [times[label] for label in labels], height=0.6, color=COLORS["dense"])
    axes.bar_label(bars, [f"{100 * times[label] / total:.0f}%" for label in labels], padding=3, fontsize=9)
    axes.set_xlim(0, max(times.values()) * 1.3)
    axes.set_xlabel(f"ms of the {total:.1f} ms step")
    axes.set_title(f"dense step, {MODELS[EXAMPLE].replace(chr(10), ' ')}", loc="left")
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

    figure, axes = plt.subplots(layout="constrained", figsize=(WIDTH / 2, HEIGHT))
    low, high = 0.05, ridge * 8
    axes.plot([low, ridge, high], [low * bandwidth, peak, peak], color=INK, linewidth=1.4)
    axes.axvline(ridge, color=SECONDARY_INK, linewidth=0.8, linestyle=(0, (1, 2)))
    axes.text(0.07, peak * 0.6, "memory-\nbound", fontsize=9, color=INK, va="top")
    axes.text(high / 1.3, peak / 4, "compute-\nbound", fontsize=9, color=INK, ha="right", va="top")
    axes.text(
        high / 1.3, peak * 1.3, f"{peak / 1e12:.1f} TFLOP/s", fontsize=7.5, color=SECONDARY_INK, ha="right"
    )
    axes.text(
        0.09,
        0.09 * bandwidth * 3.2,
        f"{bandwidth / 1e9:.0f} GB/s",
        fontsize=7.5,
        color=SECONDARY_INK,
        ha="center",
        rotation=40,
    )
    # The Triton and CUDA kernels lie at nearly the same point, so the CUDA point carries both names.
    names = {"torch": "gather", "openai": "OpenAI", "cuda": "Triton,\nCUDA"}
    places = {"torch": (1.5, 1.0, "left"), "openai": (0.65, 1.0, "right"), "cuda": (1.5, 0.75, "left")}
    for backend, (intensity, rate) in points.items():
        axes.plot(
            intensity,
            rate,
            "o",
            color=COLORS[backend],
            markersize=7,
            markeredgecolor="white",
            markeredgewidth=0.8,
        )
        if backend in names:
            dx, dy, align = places[backend]
            axes.text(
                intensity * dx, rate * dy, names[backend], fontsize=8.5, color=INK, va="center", ha=align
            )
    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.set_xlim(low, high)
    axes.set_ylim(low * bandwidth / 2, peak * 3)
    axes.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:g}"))
    axes.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value / 1e12:g}"))
    axes.set_xlabel("FLOP per DRAM byte")
    axes.set_ylabel("TFLOP/s")
    axes.set_title("sparse_decode roofline", loc="left")
    axes.grid(axis="x", visible=True)
    return figure


def speedup(step: dict) -> Figure:
    """Plots the speedup of the Triton and CUDA steps over the dense step, with the ideal speedup."""
    rows = records(step, ("dense", *OURS))
    dense = {
        row["shape"]["name"]: row["timing"]["median_ms"] for row in rows if row["implementation"] == "dense"
    }
    values = {
        (row["shape"]["name"], row["implementation"]): dense[row["shape"]["name"]]
        / row["timing"]["median_ms"]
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


# The fused CUDA step runs the fused encoder, the fused decoder backward and the fused encoder backward.
# The figures compare it with the CUDA step that keeps the separate kernels, which is drawn as an
# outline in the colour of the CUDA implementation.
FUSED = ("cuda", "cuda-separate")
FUSED_LABELS = {"cuda": "CUDA, fused kernels", "cuda-separate": "CUDA, separate kernels"}
# The target speedups over the compiled step.
TARGETS = {"d1024-n32k-k32": 3.0, "d2048-n32k-k64": 2.5}

# The accumulation strategies of the fused backward kernels and the OpenAI kernels, as (workload in the
# backward result file, label). The colours pass the palette validator in this order.
STRATEGIES = (
    ("step K3+K4 sort", "sort"),
    ("step K3+K4 atomic", "atomic"),
    ("step K3+K4 chunk", "chunk"),
    ("step K3+K4 range", "range"),
    ("step openai separate", "OpenAI kernels"),
)
STRATEGY_COLORS = {
    "sort": "#6c3483",
    "atomic": "#e9a3c3",
    "chunk": "#8e2f63",
    "range": "#d9c2e3",
    "OpenAI kernels": "#d36f9e",
}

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


def fused_speedup(step: dict) -> Figure:
    """
    Plots how many times faster than the compiled step the fused and the separate CUDA steps are.

    Random inputs give one panel per dead fraction. Trained inputs give one panel, because each shape
    has the dead fraction of its trained SAE. The target speedups are short black lines.
    """
    rows = [row for row in step["records"] if row["status"] == "ok" and row["shape"]["name"] in MODELS]
    trained = step["parameters"].get("data") == "trained"
    fractions = [None] if trained else sorted({row["dead_fraction"] for row in rows})
    figure, panels = plt.subplots(
        1, len(fractions), layout="constrained", figsize=(WIDTH, HEIGHT), sharey=True, squeeze=False
    )
    top = 0.0
    for axes, fraction in zip(panels[0], fractions, strict=True):
        selected = [row for row in rows if fraction is None or row["dead_fraction"] == fraction]
        compiled = {
            row["shape"]["name"]: row["timing"]["median_ms"]
            for row in selected
            if row["implementation"] == "compiled"
        }
        values = {
            (row["shape"]["name"], row["implementation"]): compiled[row["shape"]["name"]]
            / row["timing"]["median_ms"]
            for row in selected
            if row["implementation"] in FUSED and row["shape"]["name"] in compiled
        }
        colors = COLORS | {"cuda-separate": COLORS["cuda"]}
        grouped_bars(
            axes,
            values,
            list(FUSED),
            label="{:.1f}",
            colors=colors,
            labels=FUSED_LABELS,
            hollow=("cuda-separate",),
        )
        for shape, target in TARGETS.items():
            index = SHAPES.index(shape)
            axes.hlines(target, index - 0.42, index + 0.42, color=INK, linewidth=1.4, label="target")
        top = max(top, *values.values(), *TARGETS.values())
        axes.set_title("trained SAEs" if fraction is None else dead_title(fraction).split(",")[0])
        axes.tick_params(axis="x", labelsize=7.5)
    panels[0][0].set_ylabel("times faster than compiled")
    panels[0][0].set_ylim(0, top * 1.2)
    # Each target line adds a legend entry, so the legend keeps the first entry of each label.
    handles, labels = panels[0][0].get_legend_handles_labels()
    entries = dict(zip(labels, handles, strict=True))
    figure.legend(
        entries.values(),
        entries.keys(),
        ncols=3,
        loc="outside upper center",
        handlelength=1.0,
        columnspacing=1.0,
        fontsize=8,
    )
    return figure


def fused_stages(stages: dict) -> Figure | None:
    """
    Plots where the GPU time of one fused CUDA step goes.

    The encoder product stage holds the fused encoder and the dense products of the tokens that fall
    back, so the figure splits it by kernel name. The top-k stage holds only the top-k of the tokens
    that fall back, because the fused encoder selects the other tokens' latents. It returns None if
    the run has no fused CUDA step.
    """
    candidates = [
        record
        for record in stages["records"]
        if record["status"] == "ok" and record["implementation"] in ("cuda", "cuda-chunk")
    ]
    if not candidates:
        return None
    shapes = [record["shape"]["name"] for record in candidates]
    shape = EXAMPLE if EXAMPLE in shapes else shapes[0]
    record = next(record for record in candidates if record["shape"]["name"] == shape)
    parts = record["stages"]

    def milliseconds(*names: str) -> float:
        return sum(parts.get(name, {"ms": 0.0})["ms"] for name in names)

    fused = sum(
        kernel["ms"]
        for kernel in parts["encoder product"]["kernels"]
        if "encode_candidates" in kernel["name"] or "encode_tiles" in kernel["name"]
    )
    times = {
        "fused encoder\nand top-k": fused,
        "fallback product\nand top-k": milliseconds("encoder product", "top-k selection") - fused,
        "fused backward\nand sparse decode": milliseconds("sparse operations"),
        "elementwise": milliseconds("forward elementwise", "backward elementwise", "unattributed"),
        "optimizer": milliseconds("optimizer", "gradient clipping"),
    }
    total = record["kernel_ms"]
    labels = sorted(times, key=times.get)
    figure, axes = plt.subplots(layout="constrained", figsize=(WIDTH / 2, HEIGHT))
    bars = axes.barh(labels, [times[label] for label in labels], height=0.6, color=COLORS["cuda"])
    axes.bar_label(bars, [f"{100 * times[label] / total:.0f}%" for label in labels], padding=3, fontsize=9)
    axes.set_xlim(0, max(times.values()) * 1.3)
    axes.set_xlabel(f"ms of the {total:.1f} ms step")
    axes.set_title(
        f"fused step, {MODELS[shape].replace(chr(10), ' ')}, {record['dead_fraction']:.0%} dead",
        loc="left",
        fontsize=9,
    )
    axes.grid(axis="y", visible=False)
    axes.grid(axis="x", visible=True)
    axes.spines["left"].set_visible(False)
    return figure


def strategies(backward: dict) -> Figure:
    """Plots how many times faster than the separate CUDA kernels each backward strategy is."""
    rows = [row for row in backward["records"] if row["status"] == "ok" and row["shape"]["name"] in MODELS]
    separate = {
        row["shape"]["name"]: row["timing"]["median_ms"]
        for row in rows
        if row["workload"] == "step cuda separate"
    }
    names = dict(STRATEGIES)
    values = {
        (row["shape"]["name"], names[row["workload"]]): separate[row["shape"]["name"]]
        / row["timing"]["median_ms"]
        for row in rows
        if row["workload"] in names and row["shape"]["name"] in separate
    }
    series = [label for _, label in STRATEGIES if any(name == label for _, name in values)]
    figure, axes = plt.subplots(layout="constrained", figsize=(WIDTH, HEIGHT))
    grouped_bars(
        axes, values, series, label="{:.2f}", colors=STRATEGY_COLORS, labels={name: name for name in series}
    )
    for bar_label in axes.texts:
        bar_label.set_fontsize(6)
    axes.axhline(1.0, color=INK, linewidth=1.0)
    axes.text(3.45, 1.02, "separate\nkernels", fontsize=7, color=INK, ha="right", va="bottom")
    axes.set_ylim(0, max(values.values()) * 1.2)
    axes.set_ylabel("times faster than separate")
    data = backward["parameters"]["data"]
    axes.set_title(f"sparse backward on {data} latents, higher is better", fontsize=9)
    figure.legend(
        ncols=len(series), loc="outside upper center", handlelength=1.0, columnspacing=1.0, fontsize=8
    )
    return figure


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


def has_dense_shapes(run: dict) -> bool:
    """Returns whether a step run has the dense step on every MODEL_CONFIGS shape without dead latents."""
    return len({row["shape"]["name"] for row in records(run, ("dense",))}) == len(SHAPES)


def on_rtx_4090(run: dict) -> bool:
    return "RTX 4090" in run["environment"]["gpu"]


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


def draw(directory: Path, results: Path) -> list[Path]:
    """
    Draws every slide figure into `directory` and returns the files it wrote.

    Each figure comes from the newest run that has its data. The baseline, stage, roofline and speedup
    figures come from runs on the RTX 4090.
    """
    style()
    directory.mkdir(parents=True, exist_ok=True)
    step = newest(results, "step", lambda run: on_rtx_4090(run) and has_dense_shapes(run))
    stages = newest(
        results,
        "stages",
        lambda run: (
            on_rtx_4090(run)
            and any(
                row["implementation"] == "dense"
                and row["shape"]["name"] == EXAMPLE
                and row["dead_fraction"] == 0
                for row in run["records"]
            )
        ),
    )
    counters = newest(results, "counters", on_rtx_4090)
    # The fused speedup is against the compiled step, so only runs that include it qualify.
    fused = {
        data: newest(
            results,
            "step",
            lambda run, data=data: (
                {"compiled", "cuda-separate"} <= implementations(run)
                and run["parameters"].get("data") == data
            ),
        )
        for data in ("random", "trained")
    }
    fused_stage_run = newest(
        results,
        "stages",
        lambda run: (
            implementations(run) & {"cuda", "cuda-chunk"} and run["parameters"].get("data") == "trained"
        ),
    )
    backward = {
        data: newest(results, "backward", lambda run, data=data: run["parameters"]["data"] == data)
        for data in ("trained", "zipf")
    }
    mapped = newest(
        results,
        "stages",
        lambda run: {"dense", "cuda"} <= implementations(run) and run["parameters"].get("data") == "trained",
    )
    trains = [load_run(path) for path in sorted((results / "train").glob("*.json"))]
    figures = {
        "slide_baselines": step and baselines(step),
        "slide_stages": stages and dense_stages(stages),
        "slide_roofline": counters and roofline(counters),
        "slide_speedup": step and speedup(step),
        "slide_fused_speedup": fused["random"] and fused_speedup(fused["random"]),
        "slide_fused_speedup_trained": fused["trained"] and fused_speedup(fused["trained"]),
        "slide_fused_stages": fused_stage_run and fused_stages(fused_stage_run),
        "slide_strategies_trained": backward["trained"] and strategies(backward["trained"]),
        "slide_strategies_zipf": backward["zipf"] and strategies(backward["zipf"]),
        "slide_dead_latents": dead_latents(trains),
        "slide_speedup_map": mapped and speedup_map(mapped),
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
