"""
Figures for the report, drawn from the JSON files that the benchmarks write to results/.

The text uses C059, which is the report's font, at the report's sizes. Each figure is as wide as the
report's text, which is A4 with 1.9 cm margins. The figures have no titles, because the report gives
each one a caption. The output is PDF with the font embedded, and Typst includes it with
#image("figures/<name>.pdf").

Bar charts use thin horizontal bars. The bars of one shape sit together under the shape's name, and
each bar ends in its value, so a value can be read without the axis.

`plot_slides` draws the step speedup and the stage breakdown again for the slides. It keeps the four
proposal shapes, names each by its base model, and sizes the figures to fit a 4:3 beamer slide.
"""

import copy
import json
import warnings
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from matplotlib.transforms import blended_transform_factory

from source.configs import PROPOSAL_CONFIGS

FONT = "C059"
TEXT_WIDTH = (21.0 - 2 * 1.9) / 2.54  # The text width in inches.

# Each implementation has one fixed colour and marker in every figure, and the bars of a group follow
# this order. The colours are soft tones that pass the colour-vision checks of the dataviz validator
# for every combination that appears in one chart.
ORDER = ("dense", "compiled", "torchsparse", "sparsify", "torch", "openai", "triton", "cuda")
COLORS = {
    "dense": "#5b8fd1",
    "compiled": "#d9a53c",
    "torchsparse": "#d9675f",
    "sparsify": "#4a3aa7",
    "torch": "#e8865a",
    "openai": "#b5579a",
    "triton": "#3fae8a",
    "cuda": "#8a7cc9",
}
MARKERS = {
    "dense": "s",
    "compiled": "v",
    "torchsparse": "P",
    "sparsify": "X",
    "torch": "o",
    "openai": "h",
    "triton": "^",
    "cuda": "D",
}
# The names that figures show for implementations. The report's figures use the names in the code, and
# plot_slides replaces some with the names the slides use.
NAMES: dict[str, str] = {}
SLIDE_NAMES = {"torch": "gather", "openai": "OpenAI", "triton": "Triton (ours)", "cuda": "CUDA (ours)"}
# The most entries in one legend row. None puts every entry in one row.
LEGEND_COLUMNS: int | None = None
INK = "#2b2a28"
SECONDARY_INK = "#6b6a66"
GRID = "#ecebe6"
AXIS = "#cfcec6"

# The height of one bar row in inches, and the space in rows for a group's name and after a group.
ROW_HEIGHT = 0.14
LABEL_ROWS = 1.2
GAP_ROWS = 0.5

# A 4:3 beamer slide is 12.8 cm wide and 9.6 cm high. A slide figure is as wide as the slide's text,
# and its bar rows are thinner, so that the four proposal shapes fit below the frame title.
SLIDE_WIDTH = 4.6
SLIDE_ROW_HEIGHT = 0.095

# The stages of the stage breakdown, as (label, colour, stage names in the result file). The colours
# are the first six categorical slots of the dataviz reference palette, in its order, which pass its
# validator for adjacent segments. The unattributed kernel time is drawn in the axis grey.
STAGES = (
    ("encoder product", "#2a78d6", ("encoder product",)),
    ("top-k", "#eb6834", ("top-k selection",)),
    (
        "five dense products",
        "#1baf7a",
        ("decoder product", "latent gradient", "decoder weight gradient", "input gradient", "encoder weight gradient"),
    ),
    ("sparse kernels", "#eda100", ("sparse operations",)),
    ("elementwise", "#e87ba4", ("forward elementwise", "backward elementwise")),
    ("optimizer", "#4a3aa7", ("gradient clipping", "optimizer")),
    ("other", AXIS, ("unattributed",)),
)


def apply_style() -> None:
    """Sets the matplotlib defaults for every figure."""
    try:
        font_manager.findfont(font_manager.FontProperties(family=FONT), fallback_to_default=False)
        family = [FONT]
    except ValueError:
        warnings.warn(f"font {FONT} not found, so TeX Gyre Schola or the default serif is used", stacklevel=2)
        family = ["TeX Gyre Schola", "serif"]
    plt.rcParams.update(
        {
            "font.family": family,
            # Math text uses the report font too.
            "mathtext.fontset": "custom",
            "mathtext.rm": family[0],
            "mathtext.it": f"{family[0]}:italic",
            "font.size": 8,
            "axes.titlesize": 8.5,
            "axes.titlelocation": "left",
            "axes.labelsize": 8.5,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": SECONDARY_INK,
            "ytick.color": SECONDARY_INK,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.minor.size": 0,
            "ytick.minor.size": 0,
            "legend.frameon": False,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            # Type 42 embeds the font as TrueType, so the text in the PDF stays selectable text.
            "pdf.fonttype": 42,
        }
    )


def latest_run(directory: Path, benchmark: str) -> Path:
    """Returns the newest result file of a benchmark. File names start with a timestamp."""
    runs = sorted((directory / benchmark).glob("*.json"))
    if not runs:
        raise FileNotFoundError(f"no {benchmark} results in {directory / benchmark}")
    return runs[-1]


def latest_runs(directory: Path) -> list[Path]:
    """Returns the newest result file of every benchmark that has figures and at least one result."""
    return [
        latest_run(directory, benchmark)
        for benchmark in FIGURES
        if any((directory / benchmark).glob("*.json"))
    ]


def load_run(path: Path) -> dict:
    return json.loads(path.read_text())


def kernel_time(run: dict) -> Figure:
    """
    Plots the median kernel time for each shape and backend on a log scale.

    The whiskers show the interquartile range.
    """
    records = [record for record in run["records"] if record["status"] == "ok"]
    shapes = unique(record["shape"]["name"] for record in records)
    backends = ordered(record["backend"] for record in records)

    figure, axes = plt.subplots(layout="constrained", figsize=(TEXT_WIDTH, 2.3))
    for backend, offset in zip(backends, offsets(len(backends), width=0.45), strict=True):
        rows = [record for record in records if record["backend"] == backend]
        positions = [shapes.index(record["shape"]["name"]) + offset for record in rows]
        medians = [record["timing"]["median_ms"] for record in rows]
        spreads = [record["timing"]["iqr_ms"] / 2 for record in rows]
        # The whiskers and the markers are drawn separately, so the legend shows only the marker.
        axes.errorbar(positions, medians, yerr=spreads, fmt="none", ecolor=COLORS[backend], elinewidth=0.8)
        axes.plot(
            positions,
            medians,
            MARKERS[backend],
            color=COLORS[backend],
            markersize=5.5,
            markeredgecolor="white",
            markeredgewidth=0.7,
            label=backend,
        )
    axes.set_yscale("log")
    # Ticks at 1, 2 and 5 times each power of ten, written as plain numbers.
    axes.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    axes.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axes.yaxis.set_minor_formatter(NullFormatter())
    axes.set_ylabel("median time (ms)")
    axes.spines["left"].set_visible(False)
    axes.set_xticks(range(len(shapes)), shapes)
    axes.set_xlim(-0.5, len(shapes) - 0.5)
    axes.legend(ncols=len(backends), loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    return figure


def kernel_bandwidth(run: dict) -> Figure:
    """
    Plots the effective bandwidth for each shape and backend, with the GPU's theoretical peak.

    The effective bandwidth counts every selected weight row as read from memory, so a bar can pass
    the peak where the L2 cache serves repeated rows. A dark mark on each bar shows the compulsory
    bandwidth, which counts each distinct row once. The bandwidth that memory delivered lies between
    the mark and the smaller of the bar and the peak.
    """
    records = [record for record in run["records"] if record["status"] == "ok"]
    shapes = unique(record["shape"]["name"] for record in records)
    backends = ordered(record["backend"] for record in records)
    peak = run["environment"]["peak_bandwidth_gbs"]
    values = {(record["shape"]["name"], record["backend"]): record["effective_gbs"] for record in records}

    figure, axes = plt.subplots(
        layout="constrained", figsize=(TEXT_WIDTH, figure_height(shapes, backends, values))
    )
    rows = horizontal_bars(axes, shapes, backends, values, "{:.0f}")
    for record in records:
        row = rows[(record["shape"]["name"], record["backend"])]
        axes.vlines(record["compulsory_gbs"], row - 0.38, row + 0.38, color=INK, linewidth=1.3)
    axes.axvline(peak, color=SECONDARY_INK, linewidth=0.8, linestyle=(0, (4, 2)))
    axes.set_xlim(0, max(max(values.values()), peak) * 1.12)
    axes.set_xlabel("effective bandwidth (GB/s)")
    extra = [
        Line2D([], [], color=INK, linewidth=1.3, label="compulsory"),
        Line2D(
            [], [], color=SECONDARY_INK, linewidth=0.8, linestyle=(0, (4, 2)), label=f"peak {peak:.0f} GB/s"
        ),
    ]
    legend(figure, backends, extra)
    return figure


def kernel_energy(run: dict) -> Figure | None:
    """Plots the energy of one kernel call for each shape and backend, or returns None without energy data."""
    records = [record for record in run["records"] if record["status"] == "ok" and "energy" in record]
    if not records:
        return None
    shapes = unique(record["shape"]["name"] for record in records)
    backends = ordered(record["backend"] for record in records)
    values = {
        (record["shape"]["name"], record["backend"]): 1e3 * record["energy"]["median_j"] for record in records
    }

    figure, axes = plt.subplots(
        layout="constrained", figsize=(TEXT_WIDTH, figure_height(shapes, backends, values))
    )
    horizontal_bars(axes, shapes, backends, values, "{:.0f}")
    axes.set_xlim(0, max(values.values()) * 1.12)
    axes.set_xlabel("energy per call (mJ)")
    legend(figure, backends)
    return figure


def dram_bandwidth(run: dict) -> Figure:
    """Plots the DRAM bandwidth that Nsight Compute measured for each shape and backend, with the peak."""
    records = [record for record in run["records"] if record["status"] == "ok"]
    shapes = unique(record["shape"]["name"] for record in records)
    backends = ordered(record["backend"] for record in records)
    peak = run["environment"]["peak_bandwidth_gbs"]
    values = {(record["shape"]["name"], record["backend"]): record["dram_gbs"] for record in records}

    figure, axes = plt.subplots(
        layout="constrained", figsize=(TEXT_WIDTH, figure_height(shapes, backends, values))
    )
    horizontal_bars(axes, shapes, backends, values, "{:.0f}")
    axes.axvline(peak, color=SECONDARY_INK, linewidth=0.8, linestyle=(0, (4, 2)))
    axes.set_xlim(0, max(max(values.values()), peak) * 1.12)
    axes.set_xlabel("DRAM bandwidth (GB/s)")
    extra = [
        Line2D(
            [], [], color=SECONDARY_INK, linewidth=0.8, linestyle=(0, (4, 2)), label=f"peak {peak:.0f} GB/s"
        )
    ]
    legend(figure, backends, extra)
    return figure


def step_speedup(run: dict) -> Figure:
    """
    Plots the speedup of every implementation over the dense step, with one panel per dead fraction.

    A dark line across each group marks the ideal speedup of the shape, and a light line marks a
    speedup of 1.
    """
    records = [record for record in run["records"] if record["status"] == "ok"]
    dense = {
        (record["shape"]["name"], record["dead_fraction"]): record["timing"]["median_ms"]
        for record in records
        if record["implementation"] == "dense"
    }
    others = [
        record
        for record in records
        if record["implementation"] != "dense" and (record["shape"]["name"], record["dead_fraction"]) in dense
    ]
    implementations = ordered(record["implementation"] for record in others)
    shapes = unique(record["shape"]["name"] for record in others)
    fractions = unique(record["dead_fraction"] for record in others)
    ideal = {record["shape"]["name"]: record["ideal_speedup"] for record in others}

    def speedups(fraction: float) -> dict[tuple[str, str], float]:
        return {
            (record["shape"]["name"], record["implementation"]): dense[(record["shape"]["name"], fraction)]
            / record["timing"]["median_ms"]
            for record in others
            if record["dead_fraction"] == fraction
        }

    height = figure_height(shapes, implementations, speedups(fractions[0]))
    figure, panels = plt.subplots(
        1, len(fractions), sharex=True, layout="constrained", figsize=(TEXT_WIDTH, height), squeeze=False
    )
    for axes, fraction in zip(panels[0], fractions, strict=True):
        rows = horizontal_bars(axes, shapes, implementations, speedups(fraction), "{:.2f}")
        for shape in shapes:
            group = [row for (name, _), row in rows.items() if name == shape]
            axes.vlines(ideal[shape], min(group) - 0.45, max(group) + 0.45, color=INK, linewidth=1.2)
        axes.axvline(1.0, color=AXIS, linewidth=0.8)
        axes.set_title(dead_title(fraction))
        axes.set_xlabel("speedup over dense")
    panels[0][0].set_xlim(0, max(ideal.values()) * 1.08)
    legend(figure, implementations, [Line2D([], [], color=INK, linewidth=1.2, label="ideal")])
    return figure


def step_energy(run: dict) -> Figure | None:
    """
    Plots the energy of one training step for each implementation, with one panel per dead fraction.

    It returns None if the run has no energy data.
    """
    records = [record for record in run["records"] if record["status"] == "ok" and "energy" in record]
    if not records:
        return None
    implementations = ordered(record["implementation"] for record in records)
    shapes = unique(record["shape"]["name"] for record in records)
    fractions = unique(record["dead_fraction"] for record in records)

    def energies(fraction: float) -> dict[tuple[str, str], float]:
        return {
            (record["shape"]["name"], record["implementation"]): record["energy"]["median_j"]
            for record in records
            if record["dead_fraction"] == fraction
        }

    height = figure_height(shapes, implementations, energies(fractions[0]))
    figure, panels = plt.subplots(
        1, len(fractions), sharex=True, layout="constrained", figsize=(TEXT_WIDTH, height), squeeze=False
    )
    for axes, fraction in zip(panels[0], fractions, strict=True):
        horizontal_bars(axes, shapes, implementations, energies(fraction), "{:.1f}")
        axes.set_title(dead_title(fraction))
        axes.set_xlabel("energy per step (J)")
    largest = max(record["energy"]["median_j"] for record in records)
    panels[0][0].set_xlim(0, largest * 1.15)
    legend(figure, implementations)
    return figure


def stage_breakdown(run: dict) -> Figure:
    """
    Plots the GPU kernel time of one training step on one shape, split into stages.

    Each dead fraction has its own panel, with one stacked bar per implementation that ends in the
    total time. The panels sit one above the other and share the time axis.
    """
    records = [record for record in run["records"] if record["status"] == "ok"]
    shapes = unique(record["shape"]["name"] for record in records)
    if len(shapes) != 1:
        raise ValueError(f"the stage breakdown draws one shape, not {len(shapes)}")
    implementations = ordered(record["implementation"] for record in records)
    fractions = unique(record["dead_fraction"] for record in records)

    def times(fraction: float) -> dict[str, list[float]]:
        return {
            record["implementation"]: [
                sum(record["stages"].get(name, {"ms": 0.0})["ms"] for name in names) for _, _, names in STAGES
            ]
            for record in records
            if record["dead_fraction"] == fraction
        }

    height = len(fractions) * (len(implementations) * ROW_HEIGHT * 1.5 + 0.35) + 0.45
    figure, panels = plt.subplots(
        len(fractions), 1, sharex=True, layout="constrained", figsize=(TEXT_WIDTH, height), squeeze=False
    )
    for axes, fraction in zip(panels[:, 0], fractions, strict=True):
        parts = times(fraction)
        names = [name for name in implementations if name in parts]
        rows = list(range(len(names)))
        for index, (stage, color, _) in enumerate(STAGES):
            # A white edge leaves a gap between neighbouring segments.
            axes.barh(
                rows,
                [parts[name][index] for name in names],
                left=[sum(parts[name][:index]) for name in names],
                height=0.72,
                color=color,
                edgecolor="white",
                linewidth=0.6,
            )
        for row, name in zip(rows, names, strict=True):
            axes.text(sum(parts[name]), row, f" {sum(parts[name]):.1f}", va="center", fontsize=6.8, color=SECONDARY_INK)
        axes.set_yticks(rows, [NAMES.get(name, name) for name in names])
        axes.set_ylim(len(names) - 0.4, -0.6)
        axes.spines["left"].set_visible(False)
        axes.grid(axis="y", visible=False)
        axes.grid(axis="x", visible=True)
        axes.set_title(f"{shapes[0]}, {dead_title(fraction)}")
    panels[-1, 0].set_xlabel("GPU kernel time per step (ms)")
    largest = max(sum(parts) for fraction in fractions for parts in times(fraction).values())
    panels[0, 0].set_xlim(0, largest * 1.12)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color, label=stage) for stage, color, _ in STAGES]
    figure.legend(handles=handles, ncols=4, loc="outside upper left", handlelength=1.4)
    return figure


def slide_run(run: dict, implementations: tuple[str, ...]) -> dict:
    """
    Returns a copy of a run with only the proposal shapes and the given implementations.

    Each shape is renamed to its base model, such as "Qwen3 0.6B", which is the name the slides use.
    """
    models = {shape.name: shape.base_model for shape in PROPOSAL_CONFIGS}
    run = copy.deepcopy(run)
    run["records"] = [
        record
        for record in run["records"]
        if record["shape"]["name"] in models and record["implementation"] in implementations
    ]
    for record in run["records"]:
        record["shape"]["name"] = models[record["shape"]["name"]]
    return run


def plot_slides(directory: Path, results: Path) -> list[Path]:
    """
    Draws the slide figures from the newest step and stage results into `directory`.

    The stage breakdown shows Qwen3 0.6B only, so that it leaves room for text on its slide. It leaves
    out the gather step, whose 186 ms with dead latents would compress every other bar, and which the
    speedup figure shows.
    """
    global TEXT_WIDTH, ROW_HEIGHT, NAMES, LEGEND_COLUMNS
    apply_style()
    directory.mkdir(parents=True, exist_ok=True)
    saved = TEXT_WIDTH, ROW_HEIGHT, NAMES, LEGEND_COLUMNS
    TEXT_WIDTH, ROW_HEIGHT, NAMES, LEGEND_COLUMNS = SLIDE_WIDTH, SLIDE_ROW_HEIGHT, SLIDE_NAMES, 4
    try:
        step = slide_run(load_run(latest_run(results, "step")), ORDER)
        stages = slide_run(
            load_run(latest_run(results, "stages")), ("dense", "sparsify", "openai", "triton", "cuda")
        )
        stages["records"] = [record for record in stages["records"] if record["shape"]["name"] == "Qwen3 0.6B"]
        written = []
        for name, figure in (("slide_step_speedup", step_speedup(step)), ("slide_stages", stage_breakdown(stages))):
            target = directory / f"{name}.pdf"
            figure.savefig(target)
            plt.close(figure)
            written.append(target)
    finally:
        TEXT_WIDTH, ROW_HEIGHT, NAMES, LEGEND_COLUMNS = saved
    return written


def dead_title(fraction: float) -> str:
    """Returns the panel title for a dead fraction."""
    return "no dead latents" if fraction == 0 else f"{fraction:.0%} dead latents, AuxK loss on"


# The figures drawn for each benchmark, as (file name, drawing function) pairs. A drawing function
# returns None when the run lacks the data for its figure.
FIGURES: dict[str, list[tuple[str, Callable[[dict], Figure | None]]]] = {
    "kernels": [
        ("kernel_time", kernel_time),
        ("kernel_bandwidth", kernel_bandwidth),
        ("kernel_energy", kernel_energy),
    ],
    "step": [("step_speedup", step_speedup), ("step_energy", step_energy)],
    "counters": [("dram_bandwidth", dram_bandwidth)],
}


def plot_run(path: Path, directory: Path) -> list[Path]:
    """Draws every figure for one benchmark run into `directory` and returns the files it wrote."""
    apply_style()
    run = load_run(path)
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    for name, draw in FIGURES[run["benchmark"]]:
        figure = draw(run)
        if figure is None:
            continue
        target = directory / f"{name}.pdf"
        figure.savefig(target)
        plt.close(figure)
        written.append(target)
    return written


def bar_rows(groups, series, values) -> tuple[dict[tuple[str, str], float], dict[str, float], float]:
    """
    Lays out the rows of a horizontal bar chart, from the top down.

    Each group gets a row for its name, then one row per bar it has in `values`, then a gap. The
    function returns the centre of each bar, the centre of each group name, and the total height, all
    in rows.
    """
    bars, labels = {}, {}
    row = 0.0
    for group in groups:
        present = [name for name in series if (group, name) in values]
        if not present:
            continue
        labels[group] = row + LABEL_ROWS / 2
        row += LABEL_ROWS
        for name in present:
            bars[(group, name)] = row + 0.5
            row += 1
        row += GAP_ROWS
    return bars, labels, row


def figure_height(groups, series, values) -> float:
    """Returns the figure height in inches for a horizontal bar chart, including the legend and axis."""
    _, _, rows = bar_rows(groups, series, values)
    return rows * ROW_HEIGHT + 0.65


def horizontal_bars(axes, groups, series, values: dict[tuple[str, str], float], label: str) -> dict:
    """
    Draws one thin horizontal bar for each (group, series) pair in `values`.

    The group's name sits above its bars at the left edge, and each bar ends in its value, formatted
    with `label`. The function returns the row of each bar, so callers can draw marks on the bars.
    """
    rows, labels, total = bar_rows(groups, series, values)
    for name in series:
        keys = [key for key in rows if key[1] == name]
        if not keys:
            continue
        bars = axes.barh(
            [rows[key] for key in keys],
            [values[key] for key in keys],
            height=0.72,
            color=COLORS[name],
            label=name,
        )
        texts = [label.format(values[key]) for key in keys]
        axes.bar_label(bars, texts, padding=2.5, fontsize=6.8, color=SECONDARY_INK)
    # The group names are placed in axes coordinates across and in rows down.
    transform = blended_transform_factory(axes.transAxes, axes.transData)
    for group, row in labels.items():
        axes.text(0, row, group, transform=transform, ha="left", va="center", fontsize=7.8, color=INK)
    axes.set_ylim(total, 0)
    axes.set_yticks([])
    axes.spines["left"].set_visible(False)
    axes.grid(axis="y", visible=False)
    axes.grid(axis="x", visible=True)
    return rows


def legend(figure: Figure, series, extra: list | None = None) -> None:
    """Places one legend in a row above the whole figure, with a patch per series and any extra lines."""
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[name], label=NAMES.get(name, name)) for name in series]
    handles += extra or []
    # Constrained layout places an "outside" legend above the axes and keeps the space it needs.
    columns = len(handles) if LEGEND_COLUMNS is None else min(len(handles), LEGEND_COLUMNS)
    figure.legend(handles=handles, ncols=columns, loc="outside upper left", handlelength=1.4)


def ordered(names) -> list[str]:
    """Returns the distinct implementation names in the fixed order of ORDER."""
    return sorted(set(names), key=ORDER.index)


def offsets(count: int, width: float) -> list[float]:
    """Returns the x offsets that spread `count` items evenly over `width`, centred on zero."""
    step = width / count
    return [-width / 2 + step * (index + 0.5) for index in range(count)]


def unique(values) -> list:
    """Returns the distinct values in the order they first appear."""
    return list(dict.fromkeys(values))
