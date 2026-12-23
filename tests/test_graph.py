"""The graph is tested with scripted models, so these run offline and deterministically."""
import threading
import time

import pytest

from judge_loop.graph import MAX_SUBTASKS, run
from judge_loop.llm import Models
from judge_loop.scripted import Scripted, demo_models

PLAN = {"subtasks": [{"title": t, "instructions": f"Write about {t}."} for t in ("Alpha", "Beta", "Gamma")]}
OK = {"score": 5, "passed": True, "feedback": ""}


def section(prompt: str) -> str:
    return prompt.split("Your section: ")[1].split("\n")[0]


def models(worker, judge=lambda tool, prompt: OK, plan=PLAN, delay=0.0):
    return Models(Scripted(lambda tool, prompt: plan), Scripted(worker, delay), Scripted(judge))


def events(state, node):
    return [e for e in state["events"] if e["node"] == node]


def test_happy_path_calls_each_worker_once_and_assembles_in_plan_order():
    m = models(lambda tool, prompt: {"text": f"text for {section(prompt)}"})
    state = run("task", m)
    assert state["status"] == "complete"
    assert len(m.worker.calls) == 3 and len(m.judge.calls) == 3
    assert state["final"].index("## Alpha") < state["final"].index("## Beta") < state["final"].index("## Gamma")
    assert "text for Beta" in state["final"]


def test_workers_run_in_parallel():
    m = models(lambda tool, prompt: {"text": "x"}, delay=0.4)
    started = time.perf_counter()
    run("task", m)
    assert time.perf_counter() - started < 0.9          # three 0.4s workers one after another would take 1.2s


def test_only_the_rejected_subtask_is_retried_and_it_sees_the_feedback():
    def judge(tool, prompt):
        return {"score": 2, "passed": False, "feedback": "Add a concrete number."} if "weak beta" in prompt else OK

    def worker(tool, prompt):
        if section(prompt) == "Beta" and "rejected" not in prompt:
            return {"text": "weak beta"}
        return {"text": f"good {section(prompt)}"}

    m = models(worker, judge)
    state = run("task", m)
    assert state["status"] == "complete"
    assert [section(p) for _, p in m.worker.calls].count("Beta") == 2
    assert len(m.worker.calls) == 4 and len(m.judge.calls) == 4          # passed sections are not re-graded
    retry = next(p for _, p in m.worker.calls if "rejected" in p)
    assert "Add a concrete number." in retry and "weak beta" in retry
    assert "good Beta" in state["final"] and "weak beta" not in state["final"]


def test_a_crashing_worker_does_not_stop_the_others_and_is_retried():
    seen, lock = set(), threading.Lock()

    def worker(tool, prompt):
        s = section(prompt)
        with lock:
            first = s not in seen
            seen.add(s)
        if s == "Gamma" and first:
            raise TimeoutError("boom")
        return {"text": f"good {s}"}

    m = models(worker)
    state = run("task", m)
    assert state["status"] == "complete" and "good Gamma" in state["final"]
    crashed = [e for e in events(state, "worker") if e["outcome"] == "error"]
    assert [(e["subtask"], e["attempt"]) for e in crashed] == [("s3", 1)]
    assert len(m.judge.calls) == 3                       # the crash itself is failed without a judge call
    assert "crashed" in next(p for _, p in m.worker.calls if "rejected" in p)


def test_gives_up_after_max_attempts_and_says_so():
    judge = lambda tool, prompt: {"score": 1, "passed": False, "feedback": "Still wrong."} if "bad" in prompt else OK
    worker = lambda tool, prompt: {"text": "bad" if section(prompt) == "Alpha" else "fine"}
    m = models(worker, judge)
    state = run("task", m, max_attempts=2)
    assert state["status"] == "partial"
    assert [section(p) for _, p in m.worker.calls].count("Alpha") == 2
    assert "Not completed: failed review after 2 attempts" in state["final"] and "Still wrong." in state["final"]
    assert "\n\nbad" not in state["final"]              # a draft that never passed is not shipped
    assert events(state, "assemble")[0]["failed"] == ["s1"]


def test_max_attempts_of_one_means_no_retry():
    m = models(lambda tool, prompt: {"text": "x"}, lambda tool, prompt: {"score": 1, "passed": False, "feedback": "no"})
    state = run("task", m, max_attempts=1)
    assert state["status"] == "partial" and len(m.worker.calls) == 3


def test_empty_draft_counts_as_a_failure():
    calls = []

    def worker(tool, prompt):
        calls.append(prompt)
        return {"text": "   "} if len(calls) == 1 else {"text": "real text"}

    m = models(worker, plan={"subtasks": PLAN["subtasks"][:1]})
    state = run("task", m)
    assert state["status"] == "complete" and "real text" in state["final"]
    assert [e["outcome"] for e in events(state, "worker")] == ["error", "draft"]
    assert len(m.judge.calls) == 1


def test_judge_must_say_passed_explicitly():
    m = models(lambda tool, prompt: {"text": "x"}, lambda tool, prompt: {"score": 5, "passed": "yes", "feedback": ""})
    assert run("task", m, max_attempts=1)["status"] == "partial"


def test_plan_is_capped_and_malformed_items_are_dropped():
    plan = {"subtasks": [{"title": f"T{i}", "instructions": "do it"} for i in range(9)] + [{"title": "no instructions"}, "junk"]}
    m = models(lambda tool, prompt: {"text": "x"}, plan=plan)
    state = run("task", m)
    assert len(state["plan"]) == MAX_SUBTASKS and len(m.worker.calls) == MAX_SUBTASKS


def test_unusable_plan_is_an_error_not_a_silent_empty_result():
    with pytest.raises(ValueError, match="no usable subtasks"):
        run("task", models(lambda tool, prompt: {"text": "x"}, plan={"subtasks": "none"}))


def test_bad_max_attempts_is_rejected():
    with pytest.raises(ValueError):
        run("task", models(lambda tool, prompt: {"text": "x"}), max_attempts=0)


def test_demo_script_recovers_from_one_rejection_and_one_crash():
    state = run("demo", demo_models(delay=0.0))
    assert state["status"] == "complete"
    worker = events(state, "worker")
    assert sorted((e["subtask"], e["attempt"], e["outcome"]) for e in worker) == [
        ("s1", 1, "draft"), ("s2", 1, "draft"), ("s2", 2, "draft"), ("s3", 1, "error"), ("s3", 2, "draft")]
    assert [(e["subtask"], e["outcome"]) for e in events(state, "judge")] == [
        ("s1", "pass"), ("s2", "fail"), ("s3", "fail"), ("s2", "pass"), ("s3", "pass")]
