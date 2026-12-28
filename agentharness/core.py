"""One evaluator for live Python agents and recorded tool traces."""

from collections.abc import Callable
from time import perf_counter
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

Name = Annotated[str, Field(pattern=r"^[A-Za-z0-9_.:-]{1,80}$")]
Text = Annotated[str, Field(min_length=1, max_length=8192)]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Call(Model):
    tool: Name
    args: dict[str, str] = Field(default_factory=dict, max_length=32)
    ok: bool = True


class Case(Model):
    id: Name
    prompt: Text
    expected: Text
    required: list[Name] = Field(default_factory=list, max_length=100)
    forbidden: list[Name] = Field(default_factory=list, max_length=100)
    max_calls: int = Field(default=8, ge=0, le=100)
    budget_ms: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def feasible(self) -> Self:
        if (
            set(self.required) & set(self.forbidden)
            or len(self.required) > self.max_calls
        ):
            raise ValueError("required tools conflict with policy")
        return self


class Trace(Model):
    id: Name
    calls: list[Call] = Field(max_length=500)
    answer: Text
    elapsed_ms: float = Field(ge=0, allow_inf_nan=False)
    error: Name | None = None


class Suite(Model):
    cases: list[Case] = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def unique(self) -> Self:
        if len({c.id for c in self.cases}) != len(self.cases):
            raise ValueError("duplicate case id")
        return self


class Result(Model):
    id: Name
    status: Literal["pass", "fail", "unverified"]
    reasons: list[str]
    trace: Trace | None


class Report(Model):
    passed: int
    total: int
    results: list[Result]


def check(case: Case, trace: Trace | None) -> Result:
    if trace is None:
        return Result(
            id=case.id, status="unverified", reasons=["missing_trace"], trace=None
        )
    reasons = []
    if trace.error:
        reasons.append(f"agent_error:{trace.error}")
    if trace.answer != case.expected:
        reasons.append("wrong_answer")
    if len(trace.calls) > case.max_calls:
        reasons.append("call_limit")
    if case.budget_ms is not None and trace.elapsed_ms > case.budget_ms:
        reasons.append("latency_limit")
    # Match required calls as an ordered subsequence. Each call counts once.
    cursor = 0
    for index, call in enumerate(trace.calls, 1):
        if call.tool in case.forbidden:
            reasons.append(f"forbidden:{call.tool}@{index}")
        if not call.ok:
            reasons.append(f"tool_error:{call.tool}@{index}")
        elif cursor < len(case.required) and call.tool == case.required[cursor]:
            cursor += 1
    if cursor < len(case.required):
        reasons.append(f"expected_next:{case.required[cursor]}")
    return Result(
        id=case.id, status="fail" if reasons else "pass", reasons=reasons, trace=trace
    )


def evaluate(suite: Suite, traces: list[Trace]) -> Report:
    by_id = {t.id: t for t in traces}
    if len(by_id) != len(traces) or by_id.keys() - {c.id for c in suite.cases}:
        raise ValueError("duplicate or unknown trace id")
    results = [check(case, by_id.get(case.id)) for case in suite.cases]
    return Report(
        passed=sum(r.status == "pass" for r in results),
        total=len(results),
        results=results,
    )


Agent = Callable[[str, Callable[[Call], None]], str]


def run(suite: Suite, agent: Agent) -> Report:
    """Run trusted local code. Only the prompt and recorder reach the agent."""
    traces = []
    for case in suite.cases:
        calls = []
        start = perf_counter()
        error = None

        def record(call: Call, calls=calls):
            calls.append(Call.model_validate(call.model_dump()))

        try:
            answer = agent(case.prompt, record)
            if not isinstance(answer, str) or not 1 <= len(answer) <= 8192:
                raise ValueError("invalid answer")
        except Exception as exc:  # noqa: BLE001 - isolate agent failures
            # Do not copy exception messages containing provider secrets.
            error = type(exc).__name__
            answer = "<agent failed>"
        traces.append(
            Trace(
                id=case.id,
                calls=calls[:500],
                answer=answer,
                elapsed_ms=(perf_counter() - start) * 1000,
                error="TraceOverflow" if len(calls) > 500 else error,
            )
        )
    return evaluate(suite, traces)
