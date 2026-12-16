# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``@pytest.mark.quarantine``: a brittle test that runs and is reported but
never fails the run. tests/conftest.py applies it; tests/_run.py runs a
failed test once more before a failure counts."""

from __future__ import annotations

import os
from typing import Any

import pytest

REASON = "quarantined: brittle, reported only"


def mark(items: list[pytest.Item]) -> None:
    """Let every quarantined test of *items* fail without failing the run."""
    quarantined = pytest.mark.xfail(reason=REASON, strict=False)
    for item in items:
        if item.get_closest_marker("quarantine"):
            item.add_marker(quarantined)


def pytest_terminal_summary(terminalreporter: Any) -> None:
    """List the quarantined tests that failed, also in a CI job's summary."""
    failed = [
        report.nodeid
        for report in terminalreporter.stats.get("xfailed", [])
        if getattr(report, "wasxfail", "") == REASON
    ]
    if not failed:
        return
    terminalreporter.write_sep("=", f"{len(failed)} quarantined test(s) failed, not counted")
    for nodeid in failed:
        terminalreporter.write_line(nodeid)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as out:
            out.write("### Quarantined tests that failed (not counted)\n\n")
            out.writelines(f"- `{nodeid}`\n" for nodeid in failed)
