"""Generate the benchmark texts of all local models, one llama.cpp server per GPU.

    python -m magret.run_local                                  # GPUs of configs/runtime.yaml
    python -m magret.run_local --gpus 1 --models qwen --phases greedy --limit 4

The GPUs share one job list and each takes the next job when it becomes free, so a slower
(e.g. thermally throttled) card simply ends up doing less. Jobs are ordered by phase group first:
every model gets its greedy + diagonal texts (enough for Tables 3-5 and Fig. 3) before any model
starts the off-diagonal cells. Two jobs of the same model never run at once, because they append
to the same files. Everything is resumable: rerunning skips finished records, and SIGTERM / Ctrl-C
stops the servers and generators cleanly.

A thermal guard watches the GPUs in use: when one reaches `thermal.limit_c` its server and
generator are frozen (SIGSTOP) until it has cooled to `thermal.resume_c`.
"""
from __future__ import annotations

import argparse
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import thermal
from .config import OUT_DIR, ROOT, bench_config, model_names, models_config, runtime_config
from .serve import base_url_for, http_json, server_command

LOG_DIR = OUT_DIR / "logs"
PHASE_GROUPS = [["greedy", "diagonal"], ["offdiagonal"]]


class Scheduler:
    """Shared job list with clean shutdown of every child process."""

    def __init__(self, jobs: list[tuple[str, list[str]]]):
        self.jobs = list(jobs)
        self.active: set[str] = set()
        self.procs: dict[subprocess.Popen, int] = {}     # child process -> GPU it belongs to
        self.paused: set[int] = set()                    # GPUs frozen by the thermal guard
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.finished = threading.Event()

    def take(self):
        """Next job whose model is idle; None when finished or stopping; "wait" when every
        remaining job belongs to a model that is currently running on the other GPU."""
        with self.lock:
            if self.stop.is_set() or not self.jobs:
                return None
            for i, (model, _) in enumerate(self.jobs):
                if model not in self.active:
                    self.active.add(model)
                    return self.jobs.pop(i)
            return "wait"

    def release(self, model: str) -> None:
        with self.lock:
            self.active.discard(model)

    def spawn(self, cmd: list[str], gpu: int, **kwargs) -> subprocess.Popen:
        with self.lock:
            if self.stop.is_set():
                raise RuntimeError("stopping")
            proc = subprocess.Popen(cmd, **kwargs)
            self.procs[proc] = gpu
            return proc

    def _signal_gpu(self, gpu: int, sig: int) -> None:
        for proc, g in self.procs.items():
            if g == gpu and proc.poll() is None:
                proc.send_signal(sig)

    def cool(self, temps: dict[int, int], limit: int, resume: int, log=print) -> None:
        """One step of the thermal guard: freeze the jobs of hot GPUs, thaw those of cooled ones."""
        with self.lock:
            busy = {g for p, g in self.procs.items() if p.poll() is None}
            for gpu in sorted(busy | self.paused):
                temp = temps.get(gpu)
                if temp is None:
                    continue
                if gpu not in self.paused and gpu in busy and temp >= limit:
                    self._signal_gpu(gpu, signal.SIGSTOP)
                    self.paused.add(gpu)
                    log(f"[thermal] GPU {gpu} at {temp} C (limit {limit}): paused")
                elif gpu in self.paused and temp <= resume:
                    self._signal_gpu(gpu, signal.SIGCONT)
                    self.paused.discard(gpu)
                    log(f"[thermal] GPU {gpu} cooled to {temp} C: continuing")

    def reap(self, proc: subprocess.Popen, timeout: float = 60) -> None:
        if proc.poll() is None:
            proc.send_signal(signal.SIGCONT)     # a frozen process cannot act on SIGTERM
            proc.terminate()
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        with self.lock:
            self.procs.pop(proc, None)

    def shutdown(self, *_) -> None:
        self.stop.set()
        with self.lock:
            procs = list(self.procs)
        for proc in procs:
            if proc.poll() is None:
                proc.send_signal(signal.SIGCONT)
                proc.terminate()


def thermal_guard(sched: Scheduler, report_every: float = 600) -> None:
    limit, resume, poll = thermal.limits()
    last_report = 0.0
    while not sched.finished.is_set():
        temps = thermal.temperatures()
        sched.cool(temps, limit, resume, log=lambda s: print(s, flush=True))
        if temps and time.time() - last_report >= report_every:
            last_report = time.time()
            print("[thermal] " + ", ".join(f"GPU {g}: {t} C" for g, t in sorted(temps.items())),
                  flush=True)
        sched.finished.wait(poll)


def wait_healthy(proc: subprocess.Popen, gpu: int, timeout: float = 300) -> None:
    url = base_url_for(gpu).removesuffix("/v1") + "/health"
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server on GPU {gpu} exited with code {proc.returncode}")
        try:
            if http_json(url, timeout=2).get("status") == "ok":
                return
        except OSError:   # not listening yet, or 503 while the model loads
            pass
        time.sleep(2)
    raise TimeoutError(f"llama-server on GPU {gpu} not healthy after {timeout:.0f}s")


def run_job(sched: Scheduler, gpu: int, model: str, phases: list[str], extra: list[str]) -> int:
    tag = f"{model}_{'+'.join(phases)}"
    cmd, env = server_command(model, gpu)
    with open(LOG_DIR / f"server_{tag}.log", "w") as slog, \
            open(LOG_DIR / f"generate_{tag}.log", "a") as glog:
        server = sched.spawn(cmd, gpu, env=env, stdout=slog, stderr=subprocess.STDOUT)
        try:
            wait_healthy(server, gpu)
            gen = sched.spawn(
                [sys.executable, "-m", "magret.generate", "--models", model, "--phases", *phases,
                 "--base-url", base_url_for(gpu), *extra], gpu,
                cwd=ROOT, stdout=glog, stderr=subprocess.STDOUT)
            try:
                return gen.wait()
            finally:
                sched.reap(gen)
        finally:
            sched.reap(server)


def worker(sched: Scheduler, gpu: int, extra: list[str], failures: list) -> None:
    while True:
        job = sched.take()
        if job is None:
            return
        if job == "wait":
            time.sleep(10)
            continue
        model, phases = job
        t0 = time.time()
        print(f"[gpu {gpu}] start {model} {phases}", flush=True)
        try:
            rc = run_job(sched, gpu, model, phases, extra)
        except Exception as e:  # keep going with the next job; the run is resumable
            rc = repr(e)
        finally:
            sched.release(model)
        if rc != 0 and not sched.stop.is_set():
            failures.append((gpu, model, phases, rc))
        print(f"[gpu {gpu}] done  {model} {phases} rc={rc} ({(time.time() - t0) / 3600:.2f} h)",
              flush=True)


def build_jobs(models: list[str], phases: list[str]) -> list[tuple[str, list[str]]]:
    jobs = []
    for group in PHASE_GROUPS:
        selected = [ph for ph in group if ph in phases]
        if selected:
            jobs += [(model, selected) for model in models]
    return jobs


def main() -> None:
    local = [m for m in model_names() if models_config()["models"][m]["backend"] == "llamacpp"]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--gpus", type=int, nargs="+", default=list(runtime_config()["gpus"]))
    p.add_argument("--models", nargs="+", default=local, choices=local)
    p.add_argument("--phases", nargs="+", default=list(bench_config()["phases"]))
    p.add_argument("--limit", type=int)
    p.add_argument("--tasks", nargs="+")
    p.add_argument("--splits", nargs="+")
    p.add_argument("--gen-dir", type=Path)
    args = p.parse_args()

    extra: list[str] = []
    for flag, value in (("--limit", args.limit), ("--gen-dir", args.gen_dir)):
        if value is not None:
            extra += [flag, str(value)]
    for flag, values in (("--tasks", args.tasks), ("--splits", args.splits)):
        if values:
            extra += [flag, *values]

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    sched = Scheduler(build_jobs(args.models, args.phases))
    print(f"jobs: {sched.jobs}  gpus: {args.gpus}", flush=True)
    signal.signal(signal.SIGTERM, sched.shutdown)
    signal.signal(signal.SIGINT, sched.shutdown)

    failures: list = []
    threads = [threading.Thread(target=worker, args=(sched, g, extra, failures)) for g in args.gpus]
    guard = threading.Thread(target=thermal_guard, args=(sched,), daemon=True)
    guard.start()
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        time.sleep(1)
    sched.finished.set()
    if sched.stop.is_set():
        print("stopped by signal; rerun to resume", flush=True)
        sys.exit(130)
    if failures:
        print("FAILED:", failures, flush=True)
        sys.exit(1)
    print("all local generation jobs finished", flush=True)


if __name__ == "__main__":
    main()
