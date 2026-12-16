#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write tests/durations.json from the durations logs of a CI run.

Usage:
    python tools/ci/test-durations.py LOG... [--output tests/durations.json] [--slowest 30]

Each LOG is a ``--durations-log`` file of a test shard (tests/_shard.py),
``<node id><TAB><outcome><TAB><seconds><TAB><reason>`` per line, as the ``test-durations-*``
artifacts of ci.yml hold them: ``gh run download RUN -p 'test-durations-*'``.
A test takes its longest time over the logs, the legs' slowest. A test of
--threshold seconds or more is written by its node id; the others of its file
as one entry, the file's path, with their mean, so the file stays small. The
slowest tests and the failed ones are printed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def read(paths: list[Path]) -> tuple[dict[str, float], list[str]]:
    """The longest time of each node id over the logs *paths*, and the
    failed tests with their reasons. A test that failed and then passed when
    run once more (tests/_run.py) is listed as such."""
    times: dict[str, float] = {}
    failed = []
    for path in paths:
        last: dict[str, tuple[str, str]] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            test, outcome, seconds, *reason = line.split("\t")
            times[test] = max(times.get(test, 0.0), float(seconds))
            if outcome == "failed":
                last[test] = ("failed", " ".join(reason))
            elif test in last:
                last[test] = ("passed when run again", last[test][1])
        failed += [
            f"{test}  ({path.parent.name}, {outcome}) {reason}"
            for test, (outcome, reason) in last.items()
        ]
    return times, failed


def compact(times: dict[str, float], threshold: float) -> dict[str, float]:
    """The slow tests by node id, and each file's other tests by its mean."""
    out = {test: round(s, 2) for test, s in times.items() if s >= threshold}
    rest: dict[str, list[float]] = {}
    for test, seconds in times.items():
        if seconds < threshold:
            rest.setdefault(test.split("::", 1)[0], []).append(seconds)
    out |= {path: round(sum(s) / len(s), 3) for path, s in rest.items()}
    return dict(sorted(out.items()))


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("tests/durations.json"))
    parser.add_argument("--threshold", type=float, default=1.0)
    parser.add_argument("--slowest", type=int, default=30)
    args = parser.parse_args(argv)
    times, failed = read(args.logs)
    args.output.write_text(json.dumps(compact(times, args.threshold), indent=0) + "\n")
    total = sum(times.values())
    print(f"{len(times)} tests, {total:.0f} s in all (the slowest leg's time of each)")
    for test, seconds in sorted(times.items(), key=lambda item: -item[1])[: args.slowest]:
        print(f"{seconds:9.2f} s  {test}")
    print(f"{len(failed)} failed")
    for line in sorted(failed):
        print(f"  {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
