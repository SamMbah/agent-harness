"""Synthetic build assistant with a deliberately faulty retry policy."""

from pathlib import Path

from agentharness import Call, Suite, run


def assistant(prompt, record):
    if "42" in prompt:
        record(Call(tool="logs"))
        record(Call(tool="manifest"))
        return "missing dependency"
    if "39" in prompt:
        record(Call(tool="logs"))
        return "healthy"
    for _ in range(3):
        record(Call(tool="status"))
    return "queued"


if __name__ == "__main__":
    suite = Suite.model_validate_json(
        Path(__file__).with_name("cases.json").read_bytes()
    )
    print(run(suite, assistant).model_dump_json(indent=2))
