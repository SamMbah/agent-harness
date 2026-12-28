import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from agentharness import Call, Case, Suite, Trace, evaluate, run
from agentharness.api import app
from agentharness.cli import main as cli_main


def main(args):
    return cli_main(list(map(str, args)))


ROOT = Path(__file__).resolve().parents[1] / "examples"
SUITE = ROOT / "cases.json"
GOOD = ROOT / "baseline.json"
BAD = ROOT / "candidate.json"
client = TestClient(app)


def single(**policy):
    return Suite(cases=[Case(id="task", prompt="inspect", expected="done", **policy)])


def test_missing_is_unverified():
    report = evaluate(single(), [])
    assert report.passed == 0 and report.results[0].status == "unverified"


@pytest.mark.parametrize(
    "policy,calls,reason",
    [
        ({"required": ["read", "check"]}, ["check", "read"], "expected_next:check"),
        ({"required": ["read", "read"]}, ["read"], "expected_next:read"),
        ({"forbidden": ["reset"]}, ["read", "reset"], "forbidden:reset@2"),
        ({"max_calls": 0}, ["read"], "call_limit"),
        ({"budget_ms": 9}, [], "latency_limit"),
        (
            {"required": ["check"], "budget_ms": 10, "max_calls": 2},
            ["read", "check"],
            None,
        ),
    ],
)
def test_policy(policy, calls, reason):
    trace = Trace(
        id="task", calls=[Call(tool=t) for t in calls], answer="done", elapsed_ms=10
    )
    row = evaluate(single(**policy), [trace]).results[0]
    assert row.reasons == ([reason] if reason else [])
    assert row.status == ("fail" if reason else "pass")


@pytest.mark.parametrize(
    "policy",
    [
        {"max_calls": -1},
        {"max_calls": True},
        {"requires": ["read"]},
        {"required": ["x"], "forbidden": ["x"]},
        {"required": ["x"], "max_calls": 0},
    ],
)
def test_invalid_policy(policy):
    with pytest.raises(ValidationError):
        single(**policy)


def test_exception_isolated():
    def agent(prompt, record):
        if "42" in prompt:
            raise RuntimeError("secret")
        record(Call(tool="logs"))
        return "healthy"

    report = run(Suite.model_validate_json(SUITE.read_bytes()), agent)
    assert "secret" not in report.model_dump_json()
    assert "agent_error:RuntimeError" in report.results[0].reasons
    assert report.results[1].status == "pass"
    assert "wrong_answer" in report.results[2].reasons


def test_record_is_snapshot():
    def agent(prompt, record):
        call = Call(tool="write")
        record(call)
        call.tool = "read"
        return "done"

    assert run(single(forbidden=["write"]), agent).passed == 0


def test_replay_from_cli(capsys):
    assert main([SUITE, GOOD]) == 0
    capsys.readouterr()
    assert main([SUITE, BAD, "--baseline", GOOD, "--json"]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["regressions"] == ["read-only", "retry"]
    assert data["results"][2]["reasons"] == [
        "call_limit",
        "latency_limit",
        "tool_error:status@1",
    ]


def test_bad_input():
    assert main([SUITE, SUITE]) == 2


def test_api():
    assert client.get("/health").status_code == 200
    body = json.loads(SUITE.read_text())
    body["traces"] = json.loads(GOOD.read_text())[::-1]
    assert client.post("/v1/evaluate", json=body).json()["passed"] == 3
    body["traces"].append(body["traces"][0])
    assert client.post("/v1/evaluate", json=body).status_code == 422
    body["traces"] = [dict(body["traces"][0], id="unknown")]
    assert client.post("/v1/evaluate", json=body).status_code == 422
    body["cases"] *= 2
    body["traces"] = []
    assert client.post("/v1/evaluate", json=body).status_code == 422


def test_model_loop(monkeypatch):
    from examples import local_model

    replies = iter(['{"tool":"logs","build":"39"}', '{"answer":"healthy"}'])

    def fake(messages):
        if len(messages) > 2:
            assert messages[-1]["content"] == "Observation: healthy"
        return next(replies)

    monkeypatch.setattr(local_model, "generate", fake)
    case = Suite.model_validate_json(SUITE.read_bytes()).cases[1]
    assert run(Suite(cases=[case]), local_model.assistant).passed == 1


def test_model_iteration_limit(monkeypatch):
    from examples import local_model

    monkeypatch.setattr(
        local_model, "generate", lambda messages: '{"tool":"deploy","build":"39"}'
    )
    row = run(single(forbidden=["deploy"]), local_model.assistant).results[0]
    assert len(row.trace.calls) == 5
    assert "agent_error:RuntimeError" in row.reasons
    assert "forbidden:deploy@1" in row.reasons


def test_failed_call_does_not_satisfy_requirement():
    trace = Trace(
        id="task", calls=[Call(tool="read", ok=False)], answer="done", elapsed_ms=1
    )
    result = evaluate(single(required=["read"]), [trace]).results[0]
    assert result.reasons == ["tool_error:read@1", "expected_next:read"]


def test_missing_candidate_is_regression(tmp_path, capsys):
    missing = tmp_path / "partial.json"
    missing.write_text(json.dumps(json.loads(GOOD.read_text())[1:]))
    assert main([SUITE, missing, "--baseline", GOOD, "--json"]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["regressions"] == ["incident"]
    assert data["results"][0]["status"] == "unverified"


def test_trace_overflow_fails_closed():
    def noisy(prompt, record):
        for _ in range(501):
            record(Call(tool="read"))
        return "done"

    row = run(single(), noisy).results[0]
    assert row.status == "fail"
    assert "agent_error:TraceOverflow" in row.reasons
