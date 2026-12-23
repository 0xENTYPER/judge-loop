# judge-loop

A multi-agent pipeline on LangGraph: a planner splits the task, workers run in parallel, a judge grades every
piece, and only what failed goes back for another attempt.

![Figure 1. Timeline of one scripted run: three workers in parallel, one draft rejected, one worker timed out, both recovered on the second attempt](media/timeline.png)

```mermaid
flowchart LR
  T[task] --> P[planner]
  P -->|one job per subtask| W1[worker 1]
  P --> W2[worker 2]
  P --> W3[worker 3]
  W1 --> J[judge]
  W2 --> J
  W3 --> J
  J -->|failed: back with the reason| W2
  J -->|all passed, or out of attempts| A[assemble]
```

The interesting part of a pipeline like this is not the happy path. It is what happens when a worker times
out, returns nothing, or returns something that looks fine and is not. Here every one of those is a tested
case:

| Failure | What the graph does |
|---|---|
| The judge rejects a draft | That subtask alone is sent back, with the judge's feedback and the rejected draft. Passed sections are not redone or graded again. |
| A worker raises (timeout, bad reply) | The error is recorded as that subtask's result. The other workers finish normally, and the failed one is retried without spending a judge call on it. |
| A worker returns an empty draft | Treated as a failure, same as above. |
| A subtask never passes | After `max_attempts` it is given up on. The output says so in place of that section and the run ends as `partial`. A draft that never passed is not shipped. |
| The planner returns nothing usable | The run stops with an error. |
| The API is briefly unavailable | The SDK retries the request; the planner and judge nodes also carry a LangGraph retry policy. |

## Run it

```bash
pip install -e ".[dev]"
pytest -q                       # 16 tests, offline
python -m judge_loop demo       # scripted run, no key
```

The demo uses a script in place of the model to show the control flow: three subtasks, one draft rejected by
the judge, one worker that times out, both recovered on the second attempt.

```
  planner                 3 subtasks
  worker s1    attempt 1  draft                 0.30s
  worker s2    attempt 1  draft                 0.30s
  worker s3    attempt 1  error                 0.30s
  judge s1     attempt 1  pass         score 5
  judge s2     attempt 1  fail         score 2
  judge s3     attempt 1  fail         score 0
  worker s2    attempt 2  draft                 0.30s
  worker s3    attempt 2  draft                 0.30s
  judge s2     attempt 2  pass         score 5
  judge s3     attempt 2  pass         score 5
  assemble                complete
  status: complete, wall time 0.61s
```

Five worker calls of 0.3 s each finish in 0.61 s of wall time, because each round runs its workers at the same
time.

With Claude:

```bash
export ANTHROPIC_API_KEY=...
python -m judge_loop run "Compare SQLite, Postgres and DuckDB for an analytics side project"
```

The planner and the judge use `JUDGE_LOOP_STRONG_MODEL` (default `claude-sonnet-5-5`); the workers use
`JUDGE_LOOP_FAST_MODEL` (default `claude-haiku-5-5`). The cheap model does the volume and the strong one decides
what is good enough.

## How it is built

- `judge_loop/graph.py` is the whole pipeline: four nodes and two conditional edges. Workers are started with
  LangGraph's `Send`, one per subtask, so the number of workers follows the plan. Their results are merged into
  shared state by a reducer, which is what makes the parallel writes safe.
- Every step appends to an `events` list in the state, so a finished run carries its own trace: who did what,
  on which attempt, with what result.
- `judge_loop/llm.py` is the only file that talks to Claude. The graph takes a `Models` object with one model
  per role, which is how the tests and the demo substitute a script.
- Structured output is done with tool use. The tool is offered and named in the prompt instead of forced,
  because current Claude models think before answering and several reject a forced tool choice.

## Limits

- The tests and the demo exercise the graph with scripted models. The Claude path is tested against a stand-in
  for the SDK client and has not been run against the live API from this repository's CI, which has no key.
- The judge grades each section on its own. It does not check that sections agree with each other.
- Workers write from the model's own knowledge. Giving them tools (search, retrieval) is the natural next step.

MIT licensed.
