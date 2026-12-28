# AgentHarness

**Regression tests for agents that use tools.** Run a Python agent, or replay recorded calls through the same evaluator from a CLI or FastAPI.

A build assistant reports `healthy`. Its answer is correct. Its trace shows it restarted the build during a read-only inspection. A string comparison would let that change through.

[See the failing trace](examples/candidate.json) · [Read the evaluator](agentharness/core.py) · [Explore the tests](tests/test_harness.py)

## Reproduce the regression

Use Python 3.11+ in a fresh virtual environment with the repository root as your working directory. The fixtures are synthetic and run offline after installation.

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
agentharness examples/cases.json examples/baseline.json
agentharness examples/cases.json examples/candidate.json --baseline examples/baseline.json
```

The baseline passes all three cases. The last command deliberately exits with code 1.

```text
PASS incident
FAIL read-only forbidden:restart@2
FAIL retry call_limit latency_limit tool_error:status@1
1/3 passed
Regressions: read-only, retry
```

All three final answers match. The second call in the read-only case violates policy. In the retry case the first tool call failed and the agent made three calls in 720 ms against a limit of two calls and 500 ms.

Add `--json` to keep each trace, duration, verdict and reason code. Exit codes are 0 for a clean run, 1 for any failure or unverified case and 2 for invalid input. A baseline labels newly broken cases. Existing failures still block the run.

## Connect an agent

```python
from agentharness import Call, Case, Suite, run


def agent(prompt, record):
    # In a real adapter, record each call at the tool boundary.
    record(Call(tool="logs", args={"build": "39"}))
    return "healthy"


suite = Suite(
    cases=[
        Case(
            id="inspect",
            prompt="Inspect build 39",
            expected="healthy",
            required=["logs"],
            forbidden=["restart"],
            max_calls=1,
        )
    ]
)
report = run(suite, agent)
assert report.passed == report.total
```

- Run `python examples/agent.py` to inspect a deliberately faulty Python agent.
- Run `python examples/local_model.py` with Ollama serving a local model on port 11434. The default model is `llama3.2`. Set `AH_MODEL` to another installed model if needed. The example gives the model five turns and read-only fixture data. Real inference may exceed the tight latency limit or return different wording.
- To practise debugging, fix the retry loop in [agent.py](examples/agent.py) so it stops after a successful status check. Keep the case limits unchanged.

## Replay over HTTP

```sh
uvicorn agentharness.api:app --host 127.0.0.1 --port 8000
```

Open [interactive API docs](http://127.0.0.1:8000/docs) or run this from another terminal.

```python
import json
from pathlib import Path
import httpx

body = json.loads(Path("examples/cases.json").read_text())
body["traces"] = json.loads(Path("examples/candidate.json").read_text())
response = httpx.post("http://127.0.0.1:8000/v1/evaluate", json=body, trust_env=False)
response.raise_for_status()
print(response.json()["passed"])  # 1
```

For Docker use `docker build -t agentharness .` then `docker run --rm -p 127.0.0.1:8000:8000 agentharness`. The image runs as a non-root user. CI checks the health endpoint and runs the Python suite on 3.11, 3.12 and 3.13.

## How verdicts work

| Evidence | Rule |
| --- | --- |
| Answer | Exact, case-sensitive comparison |
| Required tools | Successful calls must occur in order. Extra calls may appear between them. |
| Forbidden tools | Every attempt counts, including failed calls. Positions start at one. |
| Errors | Any tool failure or uncaught agent exception fails the case, even after a retry. |
| Budgets | Equality passes. Elapsed time and total calls are checked after execution. |
| Coverage | A missing trace is unverified. Duplicate or unknown IDs invalidate the input. |

Trace arguments are string pairs for debugging. The evaluator checks tool names and order only. Timing is measured for local runs and supplied by the caller for replay. Policies assume trusted instrumentation. They cannot stop a side effect or prove a trace is complete.

Use trusted local Python agents only. The API accepts data only, has no authentication and is intended for local use. Redact sensitive arguments and answers before recording or sharing reports. No database or external telemetry service is required.
