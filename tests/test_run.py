# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""tests/_run.py runs a failed test once more; a quarantined test never
fails the run (tests/_quarantine.py)."""

import os
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_RUN = _ROOT / "tests" / "_run.py"

_CONFTEST = """
from tests._quarantine import mark, pytest_terminal_summary


def pytest_configure(config):
    config.addinivalue_line("markers", "quarantine: brittle")


def pytest_collection_modifyitems(items):
    mark(items)
"""


def _run(tmp_path: Path, source: str) -> subprocess.CompletedProcess[str]:
    (tmp_path / "conftest.py").write_text(_CONFTEST)
    (tmp_path / "test_case.py").write_text(source)
    (tmp_path / "pytest.ini").write_text("[pytest]\naddopts = -ra --strict-markers\n")
    summary = tmp_path / "summary.md"
    env = {**os.environ, "PYTHONPATH": str(_ROOT), "GITHUB_STEP_SUMMARY": str(summary)}
    env.pop("PYTEST_ADDOPTS", None)
    return subprocess.run(
        [sys.executable, str(_RUN), "-q"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_a_test_that_fails_once_passes_on_its_second_run(tmp_path):
    run = _run(
        tmp_path,
        "from pathlib import Path\n"
        "def test_once():\n"
        "    seen = Path(__file__).with_name('seen')\n"
        "    first = not seen.exists()\n"
        "    seen.touch()\n"
        "    assert not first\n"
        "def test_fine():\n"
        "    pass\n",
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "running the failed tests once more" in run.stdout
    assert run.stdout.rstrip().splitlines()[-1].startswith("1 passed")


def test_a_test_that_fails_twice_fails_the_run(tmp_path):
    run = _run(tmp_path, "def test_always():\n    assert False\n")
    assert run.returncode == 1, run.stdout + run.stderr
    assert run.stdout.count("1 failed") == 2


def test_a_collection_error_is_not_run_again(tmp_path):
    run = _run(tmp_path, "import no_such_module_here\n")
    assert run.returncode == 2, run.stdout + run.stderr
    assert "running the failed tests once more" not in run.stdout


def test_a_quarantined_failure_is_reported_and_does_not_count(tmp_path):
    run = _run(
        tmp_path,
        "import pytest\n@pytest.mark.quarantine\ndef test_brittle():\n    assert False\n",
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "1 quarantined test(s) failed, not counted" in run.stdout
    assert "test_case.py::test_brittle" in (tmp_path / "summary.md").read_text()
