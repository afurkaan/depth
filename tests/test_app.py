"""The app without any language model: the list of versions, probabilities, stored results and the job runner."""
import contextlib
import gzip
import hashlib
import json
import os
import sys
import threading
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
import detectors  # noqa: E402
import gpu  # noqa: E402
import options  # noqa: E402
import runner as runners  # noqa: E402
import server  # noqa: E402

VERSIONS = [o for f in options.families() for g in f["groups"] for o in g["options"]]
SAMPLES = server.samples()


# ------------------------------------------------------------------ versions
def test_every_version_has_a_detector_and_names_in_both_languages():
    known = {d.id for d in detectors.DETECTORS}
    assert len({o["id"] for o in VERSIONS}) == len(VERSIONS)
    for o in VERSIONS:
        assert o["id"].split(":")[0] in known and o["tr"] and o["en"], o


def test_every_family_has_one_default():
    for f in options.families():
        assert sum(o.get("default", False) for g in f["groups"] for o in g["options"]) == 1, f["id"]


def test_levels_leave_the_middle_uncertain():
    for o in VERSIONS:
        low, high = o["levels"]
        assert 0 <= low <= 0.5 <= high <= 1, o["id"]


def test_a_higher_score_never_means_less_ai():
    for name, o in options.SCORES["options"].items():
        if "fit" in o:
            for tokens in (15, 60, 200, 512):
                p = [options.probability(name, s, tokens) for s in (-50, -5, -1, -.1, 0, .1, 1, 5, 50)]
                assert p == sorted(p), (name, tokens)
    assert options.probability("gpt2:raw_depth", None, 100) is None and options.probability("no such version", 1.0, 100) is None


def test_switched_off_versions_disappear(monkeypatch):
    off = json.loads(json.dumps(options._read("options.json")))
    off[1]["groups"][0]["options"][0]["on"] = False                       # the only version of SGG-ATD
    monkeypatch.setattr(options, "_read", lambda name: off)
    assert "sgg-atd" not in [f["id"] for f in options.families()]


# ------------------------------------------------------------------ stored results of the example texts
def test_example_texts():
    assert len({s["id"] for s in SAMPLES}) == len(SAMPLES) and {s["ai"] for s in SAMPLES} == {True, False}
    for s in SAMPLES:
        assert s["text"] == s["text"].strip() and bool(s["generator"]) == s["ai"] and ("task" in s) == ("prompt" in s)


@pytest.mark.parametrize("sample", SAMPLES, ids=lambda s: s["id"])
def test_stored_results_answer_every_version(sample):
    """Whatever cannot run on a computer can still be shown for the examples."""
    results = server.stored(sample)
    assert results, "run app/store_results.py: the text has changed or was never stored"
    for o in VERSIONS:
        detector, version = o["id"].split(":", 1)
        if detector.startswith("magret-") and detector != "magret-squad" and sample.get("task") != detector[7:]:
            continue                                                      # needs a prompt that this text does not have
        last = results[detector][-1]
        assert last["type"] == "result", o["id"]
        p = last["versions"][version]["p"]
        assert p is not None and 0 <= p <= 1, o["id"]


def test_stored_result_is_ignored_when_the_text_has_changed():
    assert server.stored({**SAMPLES[0], "text": SAMPLES[0]["text"] + " more"}) == {}


# ------------------------------------------------------------------ the runner, with stand-ins for the detectors
class Fake(detectors.Detector):
    def __init__(self, name, log, memory=1, wait=0.0, slow=0, fail=False, needs=(), borrows=None):
        self.id, self.log, self.memory, self.wait, self.slow, self.fail, self.needs, self.borrows = name, log, memory, wait, slow, fail, needs, borrows

    def load(self):
        self.device, self.loaded = gpu.DEVICES[0], True
        self.log.append(f"load {self.id}")

    def unload(self):
        self.loaded = False
        self.log.append(f"unload {self.id}")

    def run(self, text):
        yield {"type": "progress"}
        if self.fail:
            raise ValueError("broken")
        with self.whole_card() if self.slow else contextlib.nullcontext():
            assert self.slow or self.loaded
            self.log.append(f"run {self.id}")
            time.sleep(self.wait)
        yield {"type": "result", "p_ai": 0.5, "text": text}


@pytest.fixture
def make(monkeypatch):
    def build(*fakes):
        monkeypatch.setattr(runners, "DETECTORS", list(fakes))
        r = runners.Runner()
        r.load_all()
        return r
    yield build
    runners.Runner()                                                      # puts the real detectors back


def test_same_text_is_analysed_once(make):
    log = []
    r = make(Fake("a", log, wait=.1))
    out, threads = [], []
    for _ in range(3):
        threads.append(threading.Thread(target=lambda: out.append(list(r.job("a", "text")))))
        threads[-1].start()
    for t in threads:
        t.join()
    assert log.count("run a") == 1 and out[0] == out[1] == out[2] and out[0][-1]["type"] == "result"
    assert r.ask("a", "other")["text"] == "other" and log.count("run a") == 2


def test_a_failure_is_reported_and_tried_again(make):
    log = []
    a = Fake("a", log, fail=True)
    r = make(a)
    assert list(r.job("a", "text"))[-1] == {"type": "error", "message": "ValueError: broken"}
    with pytest.raises(RuntimeError):
        r.ask("a", "text")
    a.fail = False
    assert list(r.job("a", "text"))[-1]["type"] == "result"


def test_large_model_gets_the_card_and_gives_it_back(make):
    log = []
    big, small = Fake("big", log, memory=0, wait=.3, slow=1), Fake("small", log)
    r = make(small, big)
    first = r.job("big", "text")
    time.sleep(.1)
    assert r.state["small"] == "paused" and not small.loaded
    assert list(r.job("small", "text"))[-1]["type"] == "result"           # waits until it is loaded again
    assert list(first)[-1]["type"] == "result" and r.state["small"] == "ready"
    assert log == ["load small", "load big", "unload small", "run big", "load small", "run small"]


def test_two_large_models_in_a_row_reload_once(make):
    log = []
    r = make(Fake("small", log), Fake("big", log, memory=0, wait=.2, slow=1), Fake("huge", log, memory=0, wait=.1, slow=1))
    jobs = [r.job("big", "text"), r.job("huge", "text")]
    assert [list(j)[-1]["type"] for j in jobs] == ["result"] * 2
    assert list(r.job("small", "text"))[-1]["type"] == "result"
    assert log.count("load small") == 2 and log.count("unload small") == 1


def test_borrowed_model_is_not_taken_away(make):
    log = []
    owner = Fake("owner", log)
    guest = Fake("guest", log, memory=0, wait=.2, needs=(owner,), borrows=owner)
    big = Fake("big", log, memory=0, slow=1)
    r = make(owner, guest, big)
    a = r.job("guest", "text")
    time.sleep(.05)
    b = r.job("big", "text")
    assert list(a)[-1]["type"] == list(b)[-1]["type"] == "result"
    assert log.index("run guest") < log.index("unload owner") < log.index("run big")


def test_states(make, monkeypatch):
    log = []
    broken, lost = Fake("broken", log), Fake("lost", log)
    broken.load = lambda: 1 / 0
    lost.files = ["no/such/file"]
    follower = Fake("follower", log, needs=(lost,))
    card = Fake("card", log)
    card.nvidia = True
    monkeypatch.setattr(gpu, "NVIDIA", False)
    r = make(broken, lost, follower, card)
    assert r.state == {"broken": "error", "lost": "missing", "follower": "missing", "card": "gpu"}
    r.load_all(only=["lost"])
    assert r.state["broken"] == "off"


# ------------------------------------------------------------------ the server
def test_server_answers_from_the_store_when_a_detector_cannot_run(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "STORED", str(tmp_path))
    s, saved = SAMPLES[0], [{"type": "result", "p_ai": 0.25, "versions": {}}]
    with gzip.open(tmp_path / f"{s['id']}.json.gz", "wt") as f:
        json.dump({"sha256": hashlib.sha256(s["text"].encode()).hexdigest(), "results": {"gpt2": saved}}, f)
    assert server.get_samples()[0]["stored"] == ["gpt2"] and server.get_samples()[1]["stored"] == []
    monkeypatch.setitem(server.runner.state, "gpt2", "missing")
    got = server.events_for(server.Request(model="gpt2", text=s["text"]))
    assert list(got) == [{"type": "stored"}, *saved]
    for request, status in ((server.Request(model="gpt2", text="another text"), 409), (server.Request(model="nothing", text="x"), 404)):
        with pytest.raises(server.HTTPException) as e:
            server.events_for(request)
        assert e.value.status_code == status


def test_page_lists_all_versions_with_states():
    page = server.models()
    assert {f["id"] for f in page["families"]} >= {"depth", "sgg-atd", "m-range", "magret"}
    assert set(page["detectors"]) == {d.id for d in detectors.DETECTORS} and json.dumps(page)
