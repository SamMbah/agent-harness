"""Replay a JSON fixture, optionally comparing against a prior trace set."""

import argparse
import sys
from pathlib import Path

from pydantic import TypeAdapter

from .core import Suite, Trace, evaluate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("traces", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        suite = Suite.model_validate_json(args.suite.read_bytes())

        def replay(path):
            return evaluate(
                suite, TypeAdapter(list[Trace]).validate_json(path.read_bytes())
            )

        report = replay(args.traces)
        regressions = []
        if args.baseline:
            before = replay(args.baseline)
            regressions = [
                new.id
                for old, new in zip(before.results, report.results, strict=True)
                if old.status == "pass" and new.status != "pass"
            ]
    except (ValueError, OSError) as exc:
        print(f"Invalid input: {exc}", file=sys.stderr)
        return 2
    if args.json:
        import json

        print(json.dumps({**report.model_dump(), "regressions": regressions}, indent=2))
    else:
        for row in report.results:
            print(row.status.upper(), row.id, *row.reasons)
        print(f"{report.passed}/{report.total} passed")
        if regressions:
            print("Regressions:", ", ".join(regressions))
    return int(report.passed != report.total)


if __name__ == "__main__":
    sys.exit(main())
