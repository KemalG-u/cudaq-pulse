# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The programs of the neutral-atom examples, saved as text and loaded again
with ``pulse.load``, are the programs they were: the same schedule, export
and simulated state. Their global laser is a broadcast drive line."""

from __future__ import annotations

import contextlib
import io
import math
import runpy
from pathlib import Path

import cudaq_pulse as pulse
import numpy as np
import pytest

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "neutral_atom"

pytestmark = [
    pytest.mark.level0,
    pytest.mark.skipif(not _EXAMPLES.is_dir(), reason="needs the source tree's examples/"),
]


def _run(name: str) -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(_EXAMPLES / name), run_name=name.removesuffix(".py"))


def _saved_and_loaded(program, system):
    return pulse.load(
        program.mlir(), entry="main", qudits=[system.qudits[k] for k in program.qudits]
    )


def _same_state(program, restored):
    assert np.allclose(
        pulse.simulate(restored).density_matrix,
        pulse.simulate(program).density_matrix,
        atol=1e-12,
    )


def test_the_control_electronics_programs_load_as_they_were_compiled():
    example = _run("control_electronics.py")
    system = example["system"]
    for name in ("park_and_drive", "spots_then_laser"):
        program = example[name].lower(*system.qudits[0:4])
        restored = _saved_and_loaded(program, system)
        assert restored.qudits == program.qudits
        assert restored.schedule == program.schedule
        assert restored.duration == program.duration
    # A program that moves qudits has no export, loaded as compiled.
    program = example["park_and_drive"].lower(*system.qudits[0:4])
    restored = _saved_and_loaded(program, system)
    with pytest.raises(pulse.UnsupportedError, match="it moves qudits") as compiled:
        program.export_to_controller()
    with pytest.raises(pulse.UnsupportedError, match="it moves qudits") as loaded:
        restored.export_to_controller()
    assert str(loaded.value) == str(compiled.value)
    exported = example["exported"]
    program = example["spots_then_laser"].lower(*system.qudits[0:4])
    restored = _saved_and_loaded(program, system)
    assert restored.export_to_controller() == exported
    lines = {line["line"]: line for line in exported["lines"]}
    assert any(line.get("broadcast") for line in lines.values())
    _same_state(program, restored)


def test_the_blockade_programs_load_as_they_were_compiled():
    example = _run("van_der_waals_blockade.py")
    pulse_ns = example["collective_pi_ns"]
    for distance in (5.0, 20.0):
        system = example["pair"](distance)
        program = example["global_laser"].lower(system.qudits[0:2], pulse_ns * pulse.ns)
        restored = _saved_and_loaded(program, system)
        assert restored.schedule == program.schedule
        assert restored.export_to_controller() == program.export_to_controller()
        _same_state(program, restored)
        assert math.isclose(float(restored.duration), pulse_ns)
