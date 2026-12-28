"""HTTP clients submit data only. No imports or agent execution over HTTP."""

from fastapi import FastAPI, HTTPException
from pydantic import Field

from .core import Report, Suite, Trace, evaluate

app = FastAPI(title="AgentHarness", version="0.1.0")


class Replay(Suite):
    traces: list[Trace] = Field(max_length=500)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/v1/evaluate")
def replay(request: Replay) -> Report:
    try:
        return evaluate(request, request.traces)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
