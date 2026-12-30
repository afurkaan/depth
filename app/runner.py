"""Loads the detectors and runs them.

Every request becomes a job: one detector on one text in a thread of its own. It finishes even when the page that
asked is gone, and whoever asks for the same text again gets the same events. The last jobs are kept in memory.
"""
import contextlib
import threading
import traceback
from collections import OrderedDict

import gpu
from detectors import DETECTORS, Combined, Detector, free_memory

KEEP = 150                      # finished jobs that stay in memory


class Job:
    def __init__(self, work):
        self.events, self.news = [], threading.Condition()
        threading.Thread(target=self._run, args=(work,), daemon=True).start()

    def _run(self, work):
        try:
            for event in work():
                self._add(event)
        except Exception as e:
            traceback.print_exc()
            self._add({"type": "error", "message": f"{type(e).__name__}: {e}"})
        self._add(None)

    def _add(self, event):
        with self.news:
            self.events.append(event)
            self.news.notify_all()

    def __iter__(self):
        at = 0
        while True:
            with self.news:
                self.news.wait_for(lambda: len(self.events) > at)
                event = self.events[at]
            if event is None:
                return
            yield event
            at += 1

    @property
    def failed(self):
        return len(self.events) > 1 and self.events[-1] is None and self.events[-2]["type"] == "error"


class Runner:
    def __init__(self):
        self.detectors = {d.id: d for d in DETECTORS}
        self.state = dict.fromkeys(self.detectors, "loading")
        self.turn = {i: threading.Lock() for i in self.detectors}      # a detector works on one text at a time
        self.jobs, self.lock = OrderedDict(), threading.Lock()
        self.card, self.waiting, self.paused = threading.Lock(), 0, []      # see whole_card
        Combined.ask = staticmethod(self.ask)
        Detector.whole_card = lambda detector: self.whole_card(detector.device)

    # ------------------------------------------------------------------ loading
    def load(self, d):
        """Sets the state: ready, missing (files), gpu (needs an NVIDIA card), memory (card is full), error, off."""
        try:
            blocked = [self.state[x.id] for x in d.needs if self.state[x.id] not in ("ready", "paused")]
            if d.nvidia and not gpu.NVIDIA:
                self.state[d.id] = "gpu"
            elif d.missing():
                self.state[d.id] = "missing"
            elif blocked:
                self.state[d.id] = blocked[0]
            else:
                d.load()
                self.state[d.id] = "ready"
        except MemoryError as e:
            self.state[d.id] = "memory"
            print(f"{d.id}: {e}", flush=True)
        except Exception:
            self.state[d.id] = "error"
            traceback.print_exc()
        print(f"{d.id}: {self.state[d.id]}", flush=True)

    def load_all(self, only=None):
        for d in DETECTORS:
            if only and d.id not in only:
                self.state[d.id] = "off"
            else:
                self.load(d)

    @contextlib.contextmanager
    def whole_card(self, device):
        """Clears a card for a model that needs all of it, one such model at a time."""
        with self.lock:
            self.waiting += 1
        with self.card:
            with self.lock:
                self.waiting -= 1
            for d in DETECTORS:
                if d.device is device and d.memory and not d.slow and self.state[d.id] == "ready":
                    self.turn[d.id].acquire()               # waits for a running text; new ones wait for the reload
                    self.state[d.id] = "paused"
                    d.unload()
                    self.paused.append(d)
            free_memory()
            try:
                with device.lock:
                    yield
            finally:
                threading.Thread(target=self._reload, daemon=True).start()

    def _reload(self):
        """Loads what whole_card removed, unless the next model is waiting for the card already."""
        with self.card:
            if not self.waiting:
                while self.paused:
                    d = self.paused.pop(0)
                    self.load(d)
                    self.turn[d.id].release()

    # ------------------------------------------------------------------ running
    def job(self, detector_id, text, **request):
        key = (detector_id, text, *sorted(request.items()))
        with self.lock:
            job = self.jobs.get(key)
            if job is None or job.failed:
                job = self.jobs[key] = Job(lambda: self._work(detector_id, text, request))
            self.jobs.move_to_end(key)
            while len(self.jobs) > KEEP:
                self.jobs.popitem(last=False)
        return job

    def _work(self, detector_id, text, request):
        d = self.detectors[detector_id]
        with self.turn[d.id], self.turn[d.borrows.id] if d.borrows else contextlib.nullcontext():
            yield from d.run(text, **request)

    def ask(self, detector_id, text):
        """Result of a detector, computed now if nobody has asked for it before."""
        last = list(self.job(detector_id, text))[-1]
        if last["type"] != "result":
            raise RuntimeError(f"{detector_id} failed")
        return last
