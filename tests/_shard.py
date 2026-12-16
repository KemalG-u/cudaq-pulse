# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``--shard I/N``: run part I of N of the selected tests; ``--durations-log``.

The push to main and a manual run split levels 0 to 2 of each CI leg into N
jobs (``.github/workflows/ci.yml``). Each job collects the whole suite,
applies ``--level``, ``-m`` and ``-k`` as usual, then keeps the tests of its
part. The parts are disjoint and together hold every selected test once:
``split`` sorts the tests by their recorded time, longest first, with the
node id breaking ties, and gives each to the part with the least time so far.
The same tests give the same parts in every process, so pytest-xdist's
workers agree.

The times are the seconds ``durations.json`` records: per node id for the
tests of a second or more (setup, call and teardown), and per test file for
the mean of its other tests. A test it does not name weighs its file's
time, else the median of the files', else 1; with nothing recorded the parts
are equal in count, the cases of each file spread over all of them.

``--durations-log PATH`` appends one line per test as it ends, ``<node
id><TAB><outcome><TAB><seconds><TAB><reason>``, the reason the phase and the
first error line of a failure, and prints a failed test's name and reason as it
fails, so a job cut off by its time limit still says what failed and where
the time went. Under ``--last-failed`` every test that failed last time
runs, whatever its part. ``python tools/ci/test-durations.py`` turns the logs of a CI
run into ``durations.json``.
"""

from __future__ import annotations

import heapq
import json
import statistics
from collections.abc import Sequence
from pathlib import Path

import pytest

DURATIONS = Path(__file__).with_name("durations.json")


def parse(text: str) -> tuple[int, int]:
    """``"I/N"`` as ``(I, N)``, 1 <= I <= N."""
    index, sep, count = text.partition("/")
    try:
        i, n = int(index), int(count)
    except ValueError:
        i = n = 0
    if not sep or not 1 <= i <= n:
        raise pytest.UsageError(f"--shard takes I/N with 1 <= I <= N, not {text!r}")
    return i, n


def load(path: Path = DURATIONS) -> dict[str, float]:
    """The recorded seconds per node id or test file; nothing when the file is missing."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except ValueError as error:
        raise pytest.UsageError(f"{path} is not JSON: {error}") from error
    if not isinstance(data, dict) or not all(
        isinstance(v, int | float) and v >= 0 for v in data.values()
    ):
        raise pytest.UsageError(f"{path} must map node ids and test files to seconds")
    return {str(k): float(v) for k, v in data.items()}


def weights(ids: Sequence[str], recorded: dict[str, float]) -> list[float]:
    """The weight of each node id in *ids*: its own recorded time, else its
    file's (a key without ``::``, the mean of the file's tests that have no
    time of their own), else the median of the files', else 1."""
    files = [seconds for key, seconds in recorded.items() if "::" not in key]
    default = statistics.median(files or recorded.values()) if recorded else 1.0
    return [recorded.get(test, recorded.get(test.split("::", 1)[0], default)) for test in ids]


def split(ids: Sequence[str], count: int, recorded: dict[str, float]) -> list[int]:
    """The part, 0 to *count* - 1, of each node id in *ids*."""
    weight = weights(ids, recorded)
    order = sorted(range(len(ids)), key=lambda i: (-weight[i], ids[i], i))
    # (time so far, tests so far, part): the least loaded part takes the next.
    heap = [(0.0, 0, part) for part in range(count)]
    parts = [0] * len(ids)
    for i in order:
        load_, tests, part = heapq.heappop(heap)
        parts[i] = part
        heapq.heappush(heap, (load_ + weight[i], tests + 1, part))
    return parts


def _reason(report: pytest.TestReport) -> str:
    """The first error line of a failure's report, else its last line, cut short."""
    lines = [line.strip() for line in report.longreprtext.splitlines() if line.strip()]
    errors = [line for line in lines if line.startswith("E ")]
    text = (errors[0] if errors else lines[-1] if lines else "").replace("\t", " ")
    return text if len(text) <= 300 else text[:297] + "..."


class ShardPlugin:
    def __init__(self, config: pytest.Config):
        self.config = config
        option = config.getoption("--shard")
        self.shard = parse(option) if option else None
        self.log_path = config.getoption("--durations-log")
        # Under pytest-xdist the controller writes the log; workers send it
        # their reports.
        self.log = None
        if self.log_path and not hasattr(config, "workerinput"):
            self.log = open(self.log_path, "a", encoding="utf-8", buffering=1)
        self._seconds: dict[str, float] = {}
        self._failed: dict[str, str] = {}
        self._skipped: set[str] = set()

    # After --level, -m and -k have deselected.
    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, config: pytest.Config, items: list[pytest.Item]):
        # --last-failed collects only the failed tests: split again, they
        # would fall into other parts and never run (tests/_run.py's second
        # run keeps --shard). The cache holds this job's failures, so run them all.
        if not self.shard or config.getoption("lf", False):
            return
        index, count = self.shard
        parts = split([item.nodeid for item in items], count, load())
        kept = [item for item, part in zip(items, parts, strict=True) if part == index - 1]
        dropped = [item for item, part in zip(items, parts, strict=True) if part != index - 1]
        if dropped:
            config.hook.pytest_deselected(items=dropped)
            items[:] = kept

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if self.log is None:
            return
        test = report.nodeid
        self._seconds[test] = self._seconds.get(test, 0.0) + report.duration
        if report.failed and test not in self._failed:
            self._failed[test] = reason = f"{report.when}: {_reason(report)}"
            reporter = self.config.pluginmanager.get_plugin("terminalreporter")
            if reporter is not None:
                reporter.write_line(f"FAILED {test} ({reason})")
                reporter.flush()
        if report.skipped:
            self._skipped.add(test)
        if report.when == "teardown":
            outcome = (
                "failed"
                if test in self._failed
                else "skipped"
                if test in self._skipped
                else "passed"
            )
            reason = self._failed.get(test, "")
            self.log.write(f"{test}\t{outcome}\t{self._seconds.pop(test):.3f}\t{reason}\n")

    def pytest_unconfigure(self) -> None:
        if self.log is not None:
            self.log.close()


def add_options(parser: pytest.Parser) -> None:
    group = parser.getgroup("shard", "test shards")
    group.addoption(
        "--shard",
        metavar="I/N",
        default=None,
        help="run part I of N of the selected tests, balanced by tests/durations.json",
    )
    group.addoption(
        "--durations-log",
        metavar="PATH",
        default=None,
        help="append each test's node id, outcome and seconds to PATH as it ends",
    )


def register(config: pytest.Config) -> None:
    config.pluginmanager.register(ShardPlugin(config), "cudaq-pulse-shard")
