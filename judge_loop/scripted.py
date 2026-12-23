"""A stand-in for the model that follows a script. Used by the tests and by `python -m judge_loop demo`
to show the control flow without a key. It is not a model and its text is not model output."""
from __future__ import annotations

import threading
import time
from typing import Any, Callable

from .llm import Models


class Scripted:
    """Wraps a function (tool name, prompt) -> tool input. Records every call, thread-safely."""

    def __init__(self, fn: Callable[[str, str], dict[str, Any]], delay: float = 0.0):
        self.fn, self.delay = fn, delay
        self.calls: list[tuple[str, str]] = []
        self._lock = threading.Lock()

    def call_tool(self, system: str, user: str, tool: dict[str, Any], max_tokens: int = 8000) -> dict[str, Any]:
        with self._lock:
            self.calls.append((tool["name"], user))
        if self.delay:
            time.sleep(self.delay)
        return self.fn(tool["name"], user)


def demo_models(delay: float = 0.3) -> Models:
    """Three subtasks. The second draft is too thin on the first try and the judge sends it back;
    the third worker crashes once. Both recover on the second attempt."""
    worker_tries: dict[str, int] = {}
    lock = threading.Lock()

    def planner(tool: str, prompt: str) -> dict:
        return {"subtasks": [
            {"title": "Retrieval", "instructions": "Explain how the right passages are found. Name the metric used to check it."},
            {"title": "Orchestration", "instructions": "Explain how work is split, run in parallel and checked. Say what happens on failure."},
            {"title": "Browser control", "instructions": "Explain how an agent acts on a web page and how it knows it is done."},
        ]}

    def worker(tool: str, prompt: str) -> dict:
        section = prompt.split("Your section: ")[1].split("\n")[0]
        with lock:
            worker_tries[section] = n = worker_tries.get(section, 0) + 1
        if section == "Browser control" and n == 1:
            raise TimeoutError("scripted timeout on the first call")
        if section == "Orchestration" and n == 1:
            return {"text": "Work is split up and then checked."}
        return {"text": f"(scripted draft for '{section}', attempt {n}; a real run puts the model's section here)"}

    def judge(tool: str, prompt: str) -> dict:
        if "Work is split up and then checked." in prompt:
            return {"score": 2, "passed": False, "feedback": "Does not say how work runs in parallel or what happens on failure."}
        return {"score": 5, "passed": True, "feedback": ""}

    return Models(Scripted(planner), Scripted(worker, delay), Scripted(judge))
