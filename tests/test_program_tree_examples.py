# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The native walk-tree reader agrees on every scheduled shipped example."""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from cudaq_pulse.backends._walk_native import read

from tests import test_program_tree as program_tree

_ROOT = Path(__file__).resolve().parent.parent


class ExampleRecorder(program_tree.Recorder):
    """Record tree comparisons and identify the example that made each one."""

    def __init__(self, out: str) -> None:
        super().__init__(out)
        self.example = "unknown example"
        from cudaq_pulse import compiler

        made = compiler.ScheduledKernel.__init__

        def recording(kernel, *args, **kwargs):
            made(kernel, *args, **kwargs)
            if any(line.role == "coupling" for line in kernel.lines):
                self.coupled += 1
                return
            self.check(kernel._module)

        compiler.ScheduledKernel.__init__ = recording

    def pytest_runtest_setup(self, item) -> None:
        self.example = item.nodeid

    def check(self, module: Any) -> None:
        self.modules += 1
        try:
            tree = read(module).tree()
        except Exception as error:
            self.differ.append(
                f"{self.example}: read(module).tree() failed: "
                f"{type(error).__name__}: {str(error)[:2000]}"
            )
            return
        lines, nodes, definitions = tree
        text = repr((lines, nodes))
        if text not in self.trees:
            self.trees.add(text)

            def note_kinds(nodes: list[Any]) -> None:
                for node in nodes:
                    self.kinds[node[0]] = self.kinds.get(node[0], 0) + 1
                    if node[0] == "for":
                        note_kinds(node[2])
                    elif node[0] == "if":
                        note_kinds(node[1])
                        note_kinds(node[2])

            note_kinds(nodes)

        site_lines, sites = module.site_tree()
        expected_lines = [line[::2] if line[0] == "move" else line for line in lines]
        if expected_lines != site_lines:
            self.differ.append(
                f"{self.example}: tree line table differs from site_tree(); "
                f"tree={expected_lines!r}, site_tree={site_lines!r}"
            )
        actual_sites = program_tree.as_sites(nodes)
        if actual_sites != sites:
            self.differ.append(
                f"{self.example}: tree operations differ from site_tree(); "
                f"tree={actual_sites!r}, site_tree={sites!r}"
            )
        actual_events = program_tree.as_event_tree(tree)
        expected_events = module.event_tree(-1)
        if actual_events != expected_events:
            self.differ.append(
                f"{self.example}: flattened tree differs from event_tree(-1); "
                f"tree={actual_events!r}, event_tree={expected_events!r}"
            )

    def pytest_sessionfinish(self, session, exitstatus) -> None:
        Path(self.out).write_text(
            json.dumps(
                {
                    "modules": self.modules,
                    "programs": len(self.trees),
                    "kinds": self.kinds,
                    "differ": self.differ[:20],
                    "differing": len(self.differ),
                }
            )
        )


@pytest.mark.level3
def test_every_shipped_example_has_agreeing_program_trees(tmp_path):
    """Check every example in a child pytest process with the Recorder active."""
    out = tmp_path / "found.json"
    code = (
        "import sys, pytest; "
        "from tests.test_program_tree_examples import ExampleRecorder; "
        "pytest.main(sys.argv[2:], plugins=[ExampleRecorder(sys.argv[1])])"
    )
    options = [
        "-q",
        "-p",
        "no:cacheprovider",
        "--level",
        "3",
        "-m",
        "not gpu",
        "tests/test_examples.py::test_example_runs",
    ]
    run = subprocess.run(
        [sys.executable, "-c", code, str(out), *options],
        cwd=_ROOT,
        # The options are the ones written here: the CI run's PYTEST_ADDOPTS would
        # start worker processes (-n), which load no Recorder.
        env={
            **{k: v for k, v in os.environ.items() if k != "PYTEST_ADDOPTS"},
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        capture_output=True,
        text=True,
        timeout=3000,
        check=False,
    )
    assert run.returncode == 0, (
        f"example pytest process exited {run.returncode}\n"
        f"stdout:\n{run.stdout[-5000:]}\nstderr:\n{run.stderr[-5000:]}"
    )
    found = json.loads(out.read_text())
    assert found["differing"] == 0, "\n".join(found["differ"])
    assert found["programs"] > 0, found
