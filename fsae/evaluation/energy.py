"""
GPU energy measurement with NVML, the library behind nvidia-smi.

Volta and newer GPUs keep a counter of the energy used since the driver loaded. On those GPUs, a
measurement reads the counter before and after the workload. Older GPUs, such as the GTX 1080 Ti,
only report the current power draw. On those, a background thread reads the power every 0.1 s and
the measurement integrates the readings over time.

One kernel call uses far less energy than either source can resolve. The workload therefore repeats
until it has run for about `duration` seconds, and the energy of that window is divided by the
number of calls. Each measurement uses `windows` windows, 3 by default, and reports their median.
"""

import math
import statistics
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import pynvml
import torch

SAMPLE_INTERVAL = 0.1


@dataclass(frozen=True)
class EnergyProtocol:
    windows: int = 3
    duration: float = 1.0

    def __post_init__(self):
        if self.windows < 2 or self.duration <= 0:
            raise ValueError("windows must be at least 2 and duration must be positive")


@dataclass(frozen=True)
class Energy:
    """
    The energy of one call of a workload.

    `samples_j` holds the energy per call from each window, in joules. `seconds` is the time of one
    call measured during the windows. `idle_watts` is the power the GPU draws while it runs nothing.
    """

    samples_j: tuple[float, ...]
    seconds: float
    idle_watts: float
    source: str

    @property
    def median_j(self) -> float:
        return statistics.median(self.samples_j)

    @property
    def dynamic_j(self) -> float:
        """Returns the energy per call above what the idle GPU would have used in the same time."""
        return self.median_j - self.idle_watts * self.seconds

    @property
    def coefficient_of_variation(self) -> float:
        return statistics.stdev(self.samples_j) / statistics.mean(self.samples_j)

    def summary(self) -> dict:
        return {
            "median_j": self.median_j,
            "dynamic_j": self.dynamic_j,
            "cv": self.coefficient_of_variation,
            "seconds": self.seconds,
            "idle_watts": self.idle_watts,
            "source": self.source,
            "samples_j": list(self.samples_j),
        }


class EnergyMeter:
    """
    Measures the energy of workloads on a set of GPUs.

    The energy and the power are the sums over the CUDA devices in `devices`. The meter measures the
    idle power once, when it is created, so it must be created while the GPUs are not running
    anything.
    """

    def __init__(self, devices: tuple[int, ...] = (0,)):
        pynvml.nvmlInit()
        # NVML numbers GPUs differently from CUDA under SLURM, so each GPU is found by its UUID.
        self.handles = [
            pynvml.nvmlDeviceGetHandleByUUID(f"GPU-{torch.cuda.get_device_properties(device).uuid}")
            for device in devices
        ]
        self.source = "counter" if self.has_counter() else "power"
        torch.cuda.synchronize()
        self.idle_watts = statistics.median(self.read_power() for _ in self.ticks(1.0))

    def has_counter(self) -> bool:
        try:
            for handle in self.handles:
                pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
        except pynvml.NVMLError:
            return False
        return True

    def read_power(self) -> float:
        """Returns the current power draw in watts. NVML reports it in milliwatts."""
        return sum(pynvml.nvmlDeviceGetPowerUsage(handle) for handle in self.handles) / 1e3

    def read_counter(self) -> float:
        """Returns the energy used since the driver loaded, in joules. NVML reports it in millijoules."""
        return sum(pynvml.nvmlDeviceGetTotalEnergyConsumption(handle) for handle in self.handles) / 1e3

    @staticmethod
    def ticks(duration: float):
        """Yields once every SAMPLE_INTERVAL seconds for `duration` seconds."""
        end = time.perf_counter() + duration
        while time.perf_counter() < end:
            yield
            time.sleep(SAMPLE_INTERVAL)

    def measure(self, workload: Callable[[], object], seconds: float, protocol: EnergyProtocol) -> Energy:
        """
        Measures the energy per call of `workload`.

        `seconds` is an estimate of the time of one call, such as the median from the timing
        benchmark. It sets how many calls fill one window.
        """
        calls = max(1, math.ceil(protocol.duration / seconds))
        samples = []
        elapsed = 0.0
        for _ in range(protocol.windows):
            joules, window = self.window(workload, calls)
            samples.append(joules / calls)
            elapsed += window
        return Energy(tuple(samples), elapsed / (calls * protocol.windows), self.idle_watts, self.source)

    def window(self, workload: Callable[[], object], calls: int) -> tuple[float, float]:
        """Runs the workload `calls` times and returns the energy used and the time taken."""
        torch.cuda.synchronize()
        if self.source == "counter":
            before = self.read_counter()
            start = time.perf_counter()
            for _ in range(calls):
                workload()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            return self.read_counter() - before, elapsed

        sampler = PowerSampler(self)
        sampler.start()
        start = time.perf_counter()
        for _ in range(calls):
            workload()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        return sampler.stop(), elapsed


class PowerSampler(threading.Thread):
    """
    Reads the power draw every SAMPLE_INTERVAL seconds in a background thread.

    `stop` returns the energy as the integral of the readings over time, using the trapezoid rule.
    """

    def __init__(self, meter: EnergyMeter):
        super().__init__(daemon=True)
        self.meter = meter
        self.done = threading.Event()
        self.readings: list[tuple[float, float]] = []

    def run(self):
        while not self.done.is_set():
            self.readings.append((time.perf_counter(), self.meter.read_power()))
            self.done.wait(SAMPLE_INTERVAL)

    def stop(self) -> float:
        self.done.set()
        self.join()
        self.readings.append((time.perf_counter(), self.meter.read_power()))
        joules = 0.0
        for (start, first), (end, second) in zip(self.readings, self.readings[1:], strict=False):
            joules += (end - start) * (first + second) / 2
        return joules
