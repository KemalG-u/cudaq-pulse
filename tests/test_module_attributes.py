# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a compiled module says of the systems it plays on and of its own
schedule: ``pulse.control_system``, ``pulse.quantum_system`` and each
function's ``pulse.schedule_state``."""

from __future__ import annotations

import cudaq_pulse as pulse
import pytest
from cudaq_pulse._clocks import clock_period_fs

from tests._handles import Q, ladder_target


@pulse.kernel
def _one_pulse(q):
    drive(get_drive_line(q), square(40, 0.1))


@pulse.kernel
def _two_lines(q, r):
    d = get_drive_line(q)
    e = get_drive_line(r)
    drive(d, square(8, 0.1))
    drive(e, square(8, 0.1))
    sync(d, e)
    drive(d, square(8, 0.1))


def _attribute(text: str, name: str) -> str:
    """The value of module attribute ``pulse.<name>`` in *text*."""
    start = text.index(f"pulse.{name} = ") + len(f"pulse.{name} = ")
    depth = 0
    for end, char in enumerate(text[start:], start):
        depth += {"<": 1, ">": -1}.get(char, 0)
        if char == ">" and depth == 0:
            return text[start : end + 1]
    raise AssertionError(text)


@pytest.mark.parametrize(
    ("clock_ghz", "period"),
    [
        (2.0, "500000"),
        (1.0, "1000000"),
        (2.4, "1250000/3"),
        (1.8, "5000000/9"),
        (0.3, "10000000/3"),
        (12.0, "250000/3"),
        (1 / 3, "3000000"),
        (4.5, "2000000/9"),
        (0.25, "4000000"),
    ],
)
def test_the_clock_period_is_an_exact_fraction_of_femtoseconds(clock_ghz, period):
    qs = ladder_target(2, clock_ghz=clock_ghz)
    text = pulse.compile(_one_pulse, quantum_system=qs).lower(qs.qudits[0]).mlir()
    assert f"clock_period_fs = {period}>" in text
    # The packed builder and the writer of a whole control system agree.
    assert clock_period_fs(clock_ghz) == period
    numerator, _, denominator = period.partition("/")
    assert float(1_000_000 * int(denominator or 1)) / int(numerator) == clock_ghz


def test_a_control_system_of_several_controllers_parses_back_as_it_printed():
    # Mixed clocks (a 1.2 GHz controller of a 2 GHz program counts 3/5 of its
    # cycles per program cycle), skew, peers by index and a reference clock.
    from cudaq_pulse._native._cudaq_pulse_native import MLIRPipeline

    a = pulse.Controller(
        drive_lines=[0],
        readout_lines=[0],
        clock_ghz=1.0,
        feedback_latency_cycles=7,
        peer_latency_cycles={1: 3, 2: 0},
        clock_skew_cycles=2,
    )
    b = pulse.Controller(drive_lines=[1], readout_lines=[1], peer_latency_cycles=5)
    c = pulse.Controller(
        drive_lines=[2],
        readout_lines=[2],
        clock_ghz=1.2,
        feedback_latency_cycles=9,
        peer_latency_cycles={0: 4},
    )
    for reference in (None, 0.2):
        machine = pulse.ControlSystem(controllers=[a, b, c], reference_clock_ghz=reference)
        text = pulse.compile(_two_lines, control_system=machine).lower(Q[0], Q[1]).mlir()
        # Its text is checked in test/Python/module_attributes_systems.py.
        system = _attribute(text, "control_system")
        again = MLIRPipeline().parse_to_module(text).print()
        assert _attribute(again, "control_system") == system
