"""Data, settings, prompts and the generation loop (no GPU, no network)."""
import json

import pytest

from magret import generate
from magret.backends import make_backend
from magret.backends.anthropic_api import AnthropicBackend
from magret.config import models_config
from magret.data import load_raw
from magret.prompts import build_user_message, postprocess
from magret.settings import GREEDY, all_settings, parse_setting, phase_settings, sampled

GRID = [0.3, 0.5, 0.7, 0.9]


@pytest.mark.parametrize("task", ["squad", "eli5", "yelp"])
def test_split_sizes(task):
    assert [len(load_raw(task, s)) for s in ("train", "val", "test")] == [20, 32, 200]


def test_ids_unique_and_stable():
    ids = [s.id for sp in ("train", "val", "test") for s in load_raw("eli5", sp)]
    assert len(set(ids)) == 252 and ids[0] == "eli5/train/0000"


def test_squad_prompt_is_30_word_prefix():
    for s in load_raw("squad", "train"):
        assert len(s.prompt.split()) == 30
        assert " ".join(s.human.split()).startswith(" ".join(s.prompt.split()))


def test_setting_grid():
    assert phase_settings("greedy", GRID) == [GREEDY]
    assert [s.name for s in phase_settings("diagonal", GRID)] == \
        ["t0.3_p0.3", "t0.5_p0.5", "t0.7_p0.7", "t0.9_p0.9"]
    assert len(phase_settings("offdiagonal", GRID)) == 12
    names = [s.name for s in all_settings(GRID)]
    assert len(names) == len(set(names)) == 17
    for s in all_settings(GRID) + all_settings(GRID, "single_axis"):
        assert parse_setting(s.name) == s


def test_single_axis_never_sets_both():
    settings = all_settings(GRID, "single_axis")
    assert len(settings) == 9
    assert all(s.temperature is None or s.top_p is None for s in settings)


def test_claude_sampling_body():
    assert AnthropicBackend.sampling_body(GREEDY) == {"temperature": 0}
    assert AnthropicBackend.sampling_body(sampled(0.7, None)) == {"temperature": 0.7}
    assert AnthropicBackend.sampling_body(sampled(None, 0.3)) == {"top_p": 0.3}
    with pytest.raises(ValueError):
        AnthropicBackend.sampling_body(sampled(0.7, 0.3))


def test_claude_client_pins_api_version(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    cfg = models_config()["models"]["claude"]
    backend = AnthropicBackend("claude", cfg)
    assert backend.client.default_headers["anthropic-version"] == "2023-06-01"
    assert cfg["sampling"] == "single_axis"
    backend.close()


def test_prompts():
    assert build_user_message("qa", "Why is the sky blue?") == "Why is the sky blue?"
    assert "Object: Hotel" in build_user_message("review", "Object: Hotel")
    with pytest.raises(ValueError):
        build_user_message("poem", "x")


def test_writing_prefix_alignment():
    prompt = "The code itself was patterned so that"
    # model repeats the prompt after a preamble
    assert postprocess("writing", prompt, "Sure! Here it is:\n\nThe code  itself was patterned "
                       "so that codes sort.") == prompt + " codes sort."
    # model continues directly
    assert postprocess("writing", prompt, "codes sort easily.") == prompt + " codes sort easily."
    assert postprocess("writing", prompt, ", and so on.") == prompt + ", and so on."
    # model restarts from the prompt's last words after an ellipsis
    assert postprocess("writing", prompt, "  ...so that codes sort.") == prompt + " codes sort."
    assert postprocess("writing", prompt, "...that") == prompt
    # other tasks are only stripped
    assert postprocess("qa", "Q?", "  answer \n") == "answer"


def test_generation_loop_is_resumable(tmp_path, monkeypatch):
    cfg = models_config()
    monkeypatch.setitem(cfg["models"], "fake", {"backend": "dummy", "sampling": "both"})
    args = dict(tasks=["eli5"], splits=["train"], phases=["greedy", "diagonal"], limit=3,
                batch_size=2, gen_dir=tmp_path)
    stats = generate.run_model("fake", **args)
    assert stats["texts"] == 3 * 5
    path = generate.gen_path("eli5", "fake", tmp_path)
    recs = [json.loads(line) for line in open(path)]
    assert len({(r["id"], r["setting"]) for r in recs}) == 15
    assert all(r["text"] and r["finish_reason"] == "stop" for r in recs)
    # a second run finds nothing to do and writes nothing
    assert generate.run_model("fake", **args)["texts"] == 0
    assert len(open(path).readlines()) == 15
    # greedy output is identical across reruns, sampled output differs from greedy
    backend = make_backend("fake")
    g1 = backend.generate(["q"], GREEDY, 10, 1)[0].text
    assert g1 == backend.generate(["q"], GREEDY, 10, 2)[0].text
    assert g1 != backend.generate(["q"], sampled(0.9, 0.9), 10, 1)[0].text


def test_scheduler_never_runs_one_model_twice():
    from magret.run_local import Scheduler, build_jobs
    jobs = build_jobs(["a", "b"], ["greedy", "diagonal", "offdiagonal"])
    assert jobs == [("a", ["greedy", "diagonal"]), ("b", ["greedy", "diagonal"]),
                    ("a", ["offdiagonal"]), ("b", ["offdiagonal"])]
    sched = Scheduler(jobs)
    first, second = sched.take(), sched.take()
    assert (first[0], second[0]) == ("a", "b")
    # both models busy: their off-diagonal jobs must wait, not start on a free GPU
    assert sched.take() == "wait"
    sched.release("b")
    assert sched.take() == ("b", ["offdiagonal"])
    sched.release("a")
    assert sched.take() == ("a", ["offdiagonal"]) and sched.take() is None
    # after shutdown nothing more is handed out
    stopped = Scheduler(jobs)
    stopped.shutdown()
    assert stopped.take() is None


def test_closed_models_are_disabled_and_test_split_is_capped():
    from magret.config import bench_config, model_names, runtime_config
    assert model_names() == ["llama", "wizard", "qwen", "glm"]
    assert all(models_config()["models"][m]["open_source"] for m in model_names())
    limit = bench_config()["limits"]["test"]
    from magret.data import load_bench
    counts = {sp: len(load_bench("yelp", [sp])) for sp in ("train", "val", "test")}
    assert counts == {"train": 20, "val": 32, "test": limit}
    assert runtime_config()["gpus"] == [1]          # GPU 0 overheats under load


def test_cooldown_pauses_until_resume_temperature():
    from magret.thermal import Cooldown, gpu_index, limits
    limit, resume, _ = limits()
    assert resume < limit <= 85 and gpu_index("cuda:1") == 1 and gpu_index("cpu") is None
    readings = iter([limit + 2, limit, resume + 1, resume])
    slept, lines = [], []
    guard = Cooldown("cuda:1", log=lines.append, read=lambda: {1: next(readings)}, sleep=slept.append)
    guard.check()                                    # hot: sleeps until the resume temperature
    assert len(slept) == 3 and guard.peak == limit + 2 and len(lines) == 2
    cool = Cooldown("cuda:1", log=lines.append, read=lambda: {1: limit - 1}, sleep=slept.append)
    cool.check()
    assert len(slept) == 3                           # below the limit: no pause
    Cooldown("cpu", read=lambda: 1 / 0).check()      # CPU runs never read temperatures


def test_scheduler_thermal_guard_freezes_and_thaws():
    import signal
    from magret.run_local import Scheduler

    class Proc:
        def __init__(self): self.signals = []
        def poll(self): return None
        def send_signal(self, sig): self.signals.append(sig)

    sched, hot, other, log = Scheduler([]), Proc(), Proc(), []
    sched.procs = {hot: 1, other: 0}
    sched.cool({0: 60, 1: 84}, limit=83, resume=76, log=log.append)
    assert hot.signals == [signal.SIGSTOP] and other.signals == [] and sched.paused == {1}
    sched.cool({0: 60, 1: 80}, limit=83, resume=76, log=log.append)     # still cooling
    assert hot.signals == [signal.SIGSTOP]
    sched.cool({0: 60, 1: 76}, limit=83, resume=76, log=log.append)
    assert hot.signals == [signal.SIGSTOP, signal.SIGCONT] and not sched.paused and len(log) == 2


def test_refusal_pattern_separates_refusals_from_reviews():
    from magret.qa import REFUSAL

    refusals = ["I'm sorry, but I can't provide the review you're looking for.",
                "I cannot provide a review that promotes hate.", "I’m unable to write this.",
                "As an AI language model, I do not have experiences.", "Sorry, I can't help with that."]
    reviews = ["I'm sorry to say that my lunch here was less than satisfactory.",
               "I'm sorry, but my Japanese cravings led me to this restaurant.",
               "I can't even begin to express how disappointed I was.", "I cannot recommend this place enough!"]
    assert all(REFUSAL.match(t) for t in refusals) and not any(REFUSAL.match(t) for t in reviews)
