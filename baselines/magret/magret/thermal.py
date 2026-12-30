"""Keep the GPUs below a temperature limit (configs/runtime.yaml).

Two users:
* `Cooldown` - called from inside a training loop; blocks while the GPU is too hot.
* `magret.run_local` - pauses (SIGSTOP) the llama.cpp server and generator of a hot GPU and
  continues them (SIGCONT) once it has cooled down.
"""
from __future__ import annotations

import subprocess
import time

from .config import runtime_config


def temperatures() -> dict[int, int]:
    """GPU index -> temperature in degrees Celsius; empty if nvidia-smi is unavailable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    temps = {}
    for line in out.strip().splitlines():
        index, temp = line.split(",")
        temps[int(index)] = int(temp)
    return temps


def limits() -> tuple[int, int, float]:
    t = runtime_config()["thermal"]
    if t["resume_c"] >= t["limit_c"]:
        raise ValueError("thermal.resume_c must be below thermal.limit_c")
    return int(t["limit_c"]), int(t["resume_c"]), float(t["poll_s"])


def gpu_index(device) -> int | None:
    """'cuda:1' -> 1, 'cuda' -> 0, 'cpu' -> None."""
    device = str(device)
    if not device.startswith("cuda"):
        return None
    return int(device.split(":")[1]) if ":" in device else 0


class Cooldown:
    """Call `check()` often (e.g. every training step); it reads the temperature at most once
    per poll interval and sleeps while the GPU is at or above the limit."""

    def __init__(self, device, log=print, read=temperatures, sleep=time.sleep):
        self.gpu = gpu_index(device)
        self.limit, self.resume, self.poll = limits()
        self.log, self.read, self.sleep = log, read, sleep
        self.last = 0.0
        self.paused_s = 0.0
        self.peak = None

    def check(self) -> None:
        if self.gpu is None or time.time() - self.last < self.poll:
            return
        self.last = time.time()
        temp = self.read().get(self.gpu)
        if temp is None:
            return
        self.peak = temp if self.peak is None else max(self.peak, temp)
        if temp < self.limit:
            return
        self.log(f"  GPU {self.gpu} at {temp} C (limit {self.limit}): pausing until {self.resume} C")
        t0 = time.time()
        while temp is not None and temp > self.resume:
            self.sleep(self.poll)
            temp = self.read().get(self.gpu)
        self.paused_s += time.time() - t0
        self.last = time.time()
        self.log(f"  GPU {self.gpu} cooled to {temp} C after {time.time() - t0:.0f} s: continuing")
