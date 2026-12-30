"""Where a detector runs: one text at a time per device, and a pause when an NVIDIA card gets hot."""
import contextlib
import subprocess
import threading
import time

import torch

HOT, COOL = 80, 70      # degrees Celsius: a card that has reached HOT gets no new text before it is back at COOL


class Device:
    def __init__(self, name):
        self.name, self.lock = name, threading.RLock()
        self.uuid = f"GPU-{torch.cuda.get_device_properties(name).uuid}" if name.startswith("cuda") else None

    def ask(self, what):
        """A number from nvidia-smi, None where there is no such program."""
        try:
            return int(subprocess.run(["nvidia-smi", f"--id={self.uuid}", f"--query-gpu={what}", "--format=csv,noheader,nounits"],
                                      capture_output=True, text=True, timeout=10).stdout)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return None

    def cool(self):
        if self.uuid and (self.ask("temperature.gpu") or 0) >= HOT:
            while (self.ask("temperature.gpu") or 0) > COOL:
                time.sleep(2)

    @contextlib.contextmanager
    def turn(self):
        with self.lock:
            self.cool()
            yield

    def free(self):
        """Free memory in GiB; only NVIDIA cards are checked."""
        return torch.cuda.mem_get_info(self.name)[0] / 2**30 if self.uuid else float("inf")


if torch.cuda.is_available():
    DEVICES = [Device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
else:
    DEVICES = [Device("mps" if torch.backends.mps.is_available() else "cpu")]
NVIDIA = DEVICES[0].uuid is not None
CPU = Device("cpu")


def place(memory, first=0):
    """The device for a model of `memory` GiB: card `first`, or the other one if that is full. None: no room."""
    order = DEVICES[first:] + DEVICES[:first] if first < len(DEVICES) else DEVICES
    return next((d for d in order if d.free() >= memory), None)
