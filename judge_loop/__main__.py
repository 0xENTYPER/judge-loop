"""python -m judge_loop demo            scripted run, no key: shows the control flow
python -m judge_loop run "task"      real run with Claude (needs ANTHROPIC_API_KEY)
python -m judge_loop graph           print the graph as Mermaid"""
from __future__ import annotations

import argparse
import sys
import time

from .graph import build_graph, run
from .llm import Models


def print_trace(state, seconds: float) -> None:
    for e in state["events"]:
        who = e["node"] + (f" {e['subtask']}" if "subtask" in e else "")
        extra = f"attempt {e['attempt']}" if "attempt" in e else ""
        took = f"{e['seconds']:.2f}s" if "seconds" in e else ""
        score = f"score {e['score']}" if "score" in e else ""
        print(f"  {who:<12} {extra:<10} {e['outcome']:<12} {score:<8} {took}", file=sys.stderr)
    print(f"  status: {state['status']}, wall time {seconds:.2f}s", file=sys.stderr)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="judge_loop", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo")
    sub.add_parser("graph")
    r = sub.add_parser("run")
    r.add_argument("task")
    r.add_argument("--max-attempts", type=int, default=3)
    args = p.parse_args(argv)

    if args.cmd == "graph":
        from .scripted import demo_models

        print(build_graph(demo_models()).get_graph().draw_mermaid())
        return 0
    if args.cmd == "demo":
        from .scripted import demo_models

        print("scripted run: no model is called, the drafts are placeholders\n", file=sys.stderr)
        task, models, attempts = "Explain the three parts of an agent stack", demo_models(), 3
    else:
        task, models, attempts = args.task, Models.from_env(), args.max_attempts
    started = time.perf_counter()
    state = run(task, models, attempts)
    print_trace(state, time.perf_counter() - started)
    print(state["final"])
    return 0 if state["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
