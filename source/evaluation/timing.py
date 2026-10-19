"""
GPU timing with CUDA events.

The protocol follows Section 8.1 of the proposal. A workload runs a few times untimed to warm up, then
a fixed number of times timed. The result is the median of the timed runs, reported with its
interquartile range.

Each timed run records its own pair of CUDA events. The host waits for the GPU only once, after the
last run, so the timed region contains no synchronization that the workload does not have itself.
"""

import statistics
from collections.abc import Callable
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TimingProtocol:
    warmup: int = 3
    repetitions: int = 10

    def __post_init__(self):
        if self.warmup < 0 or self.repetitions < 2:
            raise ValueError("warmup must be at least 0 and repetitions at least 2")


@dataclass(frozen=True)
class Timing:
    """The time of each timed run in milliseconds, in the order the runs happened."""

    samples_ms: tuple[float, ...]

    @property
    def median_ms(self) -> float:
        return statistics.median(self.samples_ms)

    @property
    def iqr_ms(self) -> float:
        lower, _, upper = statistics.quantiles(self.samples_ms, n=4)
        return upper - lower

    @property
    def coefficient_of_variation(self) -> float:
        return statistics.stdev(self.samples_ms) / statistics.mean(self.samples_ms)

    def summary(self) -> dict[str, float | list[float]]:
        return {
            "median_ms": self.median_ms,
            "iqr_ms": self.iqr_ms,
            "cv": self.coefficient_of_variation,
            "samples_ms": list(self.samples_ms),
        }


@dataclass(frozen=True)
class Measurement:
    timing: Timing
    # The most memory the PyTorch allocator held at once during the timed runs.
    peak_memory_bytes: int


def measure(workload: Callable[[], object], protocol: TimingProtocol) -> Measurement:
    """Runs the workload `protocol.warmup` times untimed, then `protocol.repetitions` times timed."""
    for _ in range(protocol.warmup):
        workload()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(protocol.repetitions)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(protocol.repetitions)]
    for start, end in zip(starts, ends, strict=True):
        start.record()
        workload()
        end.record()
    torch.cuda.synchronize()

    samples = tuple(start.elapsed_time(end) for start, end in zip(starts, ends, strict=True))
    return Measurement(Timing(samples), torch.cuda.max_memory_allocated())
