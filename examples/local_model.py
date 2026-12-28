"""Small Ollama agent with three read-only synthetic build tools."""

import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

from agentharness import Call, Suite, run

TOOLS = {
    "logs": {"42": "ImportError: No module named yaml", "39": "healthy"},
    "manifest": {"42": "dependencies: requests, pytest"},
    "status": {"12": "queued"},
}
SYSTEM = """Inspect the requested build. Respond with exactly one JSON object per turn.
Use {"tool":"logs","build":"42"} for logs, manifest for dependencies or status for queue state.
For failed builds check logs then manifest. For inspection check logs. For queue status use status.
Finish with {"answer":"..."} using the shortest diagnosis or state in lower case."""


def generate(messages):
    payload = {
        "model": os.getenv("AH_MODEL", "llama3.2"),
        "messages": messages,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0},
    }
    request = Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=60) as response:
        return json.load(response)["message"]["content"]


def assistant(prompt, record):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": prompt},
    ]
    for _ in range(5):
        raw = generate(messages)
        action = json.loads(raw)
        if set(action) == {"answer"}:
            return action["answer"]
        tool = action["tool"]
        build = str(action["build"])
        result = TOOLS.get(tool, {}).get(build)
        record(Call(tool=tool, args={"build": build}, ok=result is not None))
        messages.extend(
            [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"Observation: {result or 'unavailable'}"},
            ]
        )
    raise RuntimeError("turn limit")


if __name__ == "__main__":
    suite = Suite.model_validate_json(
        Path(__file__).with_name("cases.json").read_bytes()
    )
    report = run(suite, assistant)
    print(report.model_dump_json(indent=2))
    raise SystemExit(int(report.passed != report.total))
