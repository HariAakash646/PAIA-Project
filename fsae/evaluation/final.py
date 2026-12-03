"""
Draws the figures of the final slides from the result files in test/results/.

The step figure has the newest step run on trained data with the compiled, OpenAI and CUDA steps on
each GPU. The figure of the speedup of each part has the newest stage run on the RTX 2080 Ti. The DRAM
figure has the newest step-counter run on the RTX 4090.
"""

from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from fsae.configs import MODEL_CONFIGS
from fsae.evaluation.components import components
from fsae.evaluation.plots import COLORS, INK, SECONDARY_INK, load_run
from fsae.evaluation.slides import MODELS, SHAPES, implementations, speedup_map, style

# The width of the beamer text block in inches.
WIDTH = 4.5
GPUS = ("RTX 2080 Ti", "L40S", "RTX 4090")
STEPS = ("compiled", "openai", "cuda")
LABELS = {
    "compiled": "compiled dense step",
    "openai": "OpenAI kernels",
    "cuda": "ours, with speedup over compiled",
    "dense": "dense",
}
# Short model names for the x axes of the narrow panels.
SHORT = {
    shape.name: shape.base_model.replace("Gemma 3 ", "Gemma\n").replace("Qwen3 ", "Qwen\n")
    for shape in MODEL_CONFIGS
}
# The parts of the per-part speedup figure, as (label, component of fsae.evaluation.components).
PARTS_SHOWN = (
    ("encoder\nand top-k", "encoder + top-k"),
    ("decode", "decode"),
    ("decoder\nbackward", "  decoder backward"),
    ("encoder\nbackward", "  encoder backward"),
    ("elementwise", "elementwise"),
    ("optimizer", "optimizer"),
    ("whole step", "total"),
)
MODEL_COLOURS = ("#f5c6d8", "#d36f9e", "#a5609d", "#6c3483")
# The kernel groups of the step counters, merged into the parts of the DRAM figure.
PARTS = (
    ("matrix products and top-k", ("matrix products", "fused encoder", "top-k selection"), "#8e2f63"),
    ("sparse kernels", ("sparse kernels",), "#d36f9e"),
    ("elementwise", ("elementwise and other",), "#d9c2e3"),
    ("optimizer", ("optimizer",), "#9a9893"),
)
COUNTED = ("dense", "openai", "cuda-separate", "cuda")
COUNTED_LABELS = {
    "dense": "dense",
    "openai": "OpenAI",
    "cuda-separate": "Eval. 1",
    "cuda": "ours",
}


def newest(directory: Path, keep: Callable[[dict], bool]) -> dict:
    """Returns the newest run in a directory for which `keep` is true."""
    for path in sorted(directory.glob("*.json"), reverse=True):
        run = load_run(path)
        if keep(run):
            return run
    raise SystemExit(f"no matching run in {directory}")


def step_run(results: Path, gpu: str) -> dict:
    return newest(
        results / "step",
        lambda run: (
            gpu in run["environment"]["gpu"]
            and run["parameters"].get("data") == "trained"
            and set(STEPS) <= implementations(run)
        ),
    )


def step_times(run: dict) -> dict[tuple[str, str], float]:
    """Returns the median step time in ms of each shape and step of a run."""
    return {
        (record["shape"]["name"], record["implementation"]): record["timing"]["median_ms"]
        for record in run["records"]
        if record["status"] == "ok" and record["implementation"] in STEPS
    }


def step_time(results: Path) -> Figure:
    """Plots the step time of the compiled, OpenAI and fused steps on each GPU, with our speedup."""
    figure, panels = plt.subplots(1, len(GPUS), layout="constrained", figsize=(WIDTH, 1.6))
    width = 0.8 / len(STEPS)
    for axes, gpu in zip(panels, GPUS, strict=True):
        times = step_times(step_run(results, gpu))
        for index, name in enumerate(STEPS):
            positions = [SHAPES.index(shape) - 0.4 + width * (index + 0.5) for shape in SHAPES]
            heights = [times[(shape, name)] for shape in SHAPES]
            axes.bar(positions, heights, width=width * 0.9, color=COLORS[name], label=LABELS[name])
        top = max(times.values())
        for column, shape in enumerate(SHAPES):
            speedup = times[(shape, "compiled")] / times[(shape, "cuda")]
            axes.text(
                column,
                max(times[(shape, name)] for name in STEPS) + 0.02 * top,
                f"{speedup:.2f}x",
                ha="center",
                va="bottom",
                fontsize=6,
                color=INK,
            )
        axes.set_title(gpu, fontsize=8.5)
        axes.set_xticks(range(len(SHAPES)), [SHORT[shape] for shape in SHAPES], fontsize=6.5)
        axes.set_xlim(-0.5, len(SHAPES) - 0.5)
        axes.set_ylim(0, top * 1.13)
        axes.tick_params(axis="y", labelsize=7)
        axes.grid(axis="x", visible=False)
    panels[0].set_ylabel("median step time (ms)", fontsize=7.5)
    handles, labels = panels[0].get_legend_handles_labels()
    figure.legend(handles, labels, ncols=3, loc="outside upper center", fontsize=7, handlelength=1.0)
    return figure


def dram_traffic(results: Path) -> Figure:
    """Plots the DRAM bytes of one step of each counted step, split into the parts of the step."""
    run = newest(results / "step_counters", lambda run: "RTX 4090" in run["environment"]["gpu"])
    traffic: dict[tuple[str, str], dict[str, float]] = {}
    for record in run["records"]:
        if record["status"] != "ok" or record["implementation"] not in COUNTED:
            continue
        groups: dict[str, float] = {}
        for kernel in record["kernels"]:
            groups[kernel["group"]] = groups.get(kernel["group"], 0.0) + kernel["dram_bytes"] / 1e9
        traffic[(record["shape"]["name"], record["implementation"])] = groups
    figure, panels = plt.subplots(1, len(SHAPES), layout="constrained", figsize=(WIDTH, 1.35), sharey=True)
    for axes, shape in zip(panels, SHAPES, strict=True):
        rows = range(len(COUNTED))
        for row, name in zip(rows, COUNTED, strict=True):
            groups = traffic[(shape, name)]
            left = 0.0
            for label, members, colour in PARTS:
                size = sum(groups.get(member, 0.0) for member in members)
                axes.barh(row, size, left=left, height=0.7, color=colour, label=label if row == 0 else None)
                left += size
            axes.text(left + 1, row, f"{left:.1f}", va="center", fontsize=6, color=INK)
        axes.set_title(MODELS[shape].replace("\n", " "), fontsize=7.5)
        axes.set_xlim(0, max(sum(groups.values()) for groups in traffic.values()) * 1.3)
        axes.tick_params(axis="x", labelsize=6)
        axes.grid(axis="y", visible=False)
    panels[0].set_yticks(list(range(len(COUNTED))), [COUNTED_LABELS[name] for name in COUNTED], fontsize=7)
    panels[0].invert_yaxis()
    figure.supxlabel(
        "DRAM traffic of one step on the RTX 4090 (GB). The dense step is uncompiled.", fontsize=7
    )
    handles, labels = panels[0].get_legend_handles_labels()
    figure.legend(handles, labels, ncols=4, loc="outside upper center", fontsize=6.5, handlelength=1.0)
    return figure


def stage_run(results: Path) -> dict:
    return newest(
        results / "stages",
        lambda run: (
            "RTX 2080 Ti" in run["environment"]["gpu"]
            and {"dense", "cuda"} <= implementations(run)
            and run["parameters"].get("data") == "trained"
        ),
    )


def part_speedups(results: Path) -> Figure:
    """
    Plots the speedup of our step over the uncompiled dense step for each part of the step. The times
    are kernel times from the stage benchmark on the RTX 2080 Ti. We cannot split the compiled step into
    parts, because the profiler does not attribute the kernels of a CUDA graph to operations.
    """
    found = {
        (record["shape"]["name"], record["implementation"]): record
        for record in stage_run(results)["records"]
        if record["status"] == "ok"
    }
    figure, axes = plt.subplots(layout="constrained", figsize=(WIDTH, 1.55))
    width = 0.8 / len(SHAPES)
    for index, shape in enumerate(SHAPES):
        dense = components(found[(shape, "dense")])
        ours = components(found[(shape, "cuda")])
        heights = [dense[name] / ours[name] for _, name in PARTS_SHOWN]
        positions = [group - 0.4 + width * (index + 0.5) for group in range(len(PARTS_SHOWN))]
        bars = axes.bar(
            positions,
            heights,
            width=width * 0.9,
            color=MODEL_COLOURS[index],
            label=MODELS[shape].replace("\n", " "),
        )
        axes.bar_label(bars, [f"{height:.1f}" for height in heights], padding=1, fontsize=5, color=INK)
    axes.axhline(1, color=SECONDARY_INK, linewidth=0.6)
    axes.set_xticks(range(len(PARTS_SHOWN)), [label for label, _ in PARTS_SHOWN], fontsize=6.5)
    axes.set_ylabel("speedup over uncompiled\ndense, RTX 2080 Ti", fontsize=7)
    axes.tick_params(axis="y", labelsize=7)
    axes.grid(axis="x", visible=False)
    figure.legend(ncols=4, loc="outside upper center", fontsize=6.5, handlelength=1.0)
    return figure


def time_parts(results: Path) -> Figure:
    """Draws the time of each part of our step on the RTX 2080 Ti, in units of one dense encoder product."""
    figure = speedup_map(stage_run(results), size=(WIDTH, 1.5), bar=0.6)
    # The legend of the report figure has four columns, which is too tall for half a slide.
    handles, labels = figure.axes[0].get_legend_handles_labels()
    labels = ["uncompiled dense step" if label == "dense step" else label for label in labels]
    figure.legends[0].remove()
    figure.legend(
        handles,
        labels,
        ncols=5,
        loc="outside upper center",
        fontsize=6.5,
        handlelength=1.0,
        columnspacing=0.7,
    )
    for text in figure.axes[0].texts:
        text.set_fontsize(7)
        text.set_text(text.get_text().replace(" faster than dense", ""))
    figure.axes[0].set_xlabel(
        "kernel time of our step on the RTX 2080 Ti, in dense encoder products\n"
        "labels: speedup over the uncompiled dense step"
    )
    figure.axes[0].tick_params(labelsize=7)
    figure.axes[0].xaxis.label.set_fontsize(7.5)
    return figure


def draw_final(directory: Path, results: Path) -> list[Path]:
    """Draws every figure of the final slides into `directory` and returns the files it wrote."""
    style()
    directory.mkdir(parents=True, exist_ok=True)
    figures = {
        "final_step_time": step_time(results),
        "final_part_speedups": part_speedups(results),
        "final_dram": dram_traffic(results),
        "final_time_parts": time_parts(results),
    }
    written = []
    for name, figure in figures.items():
        target = directory / f"{name}.pdf"
        # The slides have a grey background, so the figures have none.
        figure.savefig(target, transparent=True)
        plt.close(figure)
        written.append(target)
    return written
