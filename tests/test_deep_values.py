# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A value computed through very many operations compiles: the walks that
follow what a value is computed from, or what it reaches, keep what is
still to follow on a stack of their own. Each of these ended the process
(a segmentation fault) at about a hundred thousand operations."""

from __future__ import annotations

import cudaq_pulse as pulse
from cudaq_pulse import ControlSystem
from cudaq_pulse.quantum_systems import PhysicalQudit

_DEEP = 100_000


@pulse.classical(max_latency_ns=60)
def _first(bits: pulse.Bits) -> float:
    return 0.5


@pulse.classical(max_latency_ns=60)
def _second(x: float) -> float:
    return x


def test_a_calls_argument_is_computed_through_any_number_of_operations():
    # On several controllers the scheduler finds which of them sends a
    # call's arguments, and the controller check what the argument computes.
    source = (
        "def k(qs):\n"
        "    d = [get_drive_line(qs[i]) for i in range(4)]\n"
        "    r = [get_readout_line(qs[i]) for i in range(4)]\n"
        "    v = _first.submit([readout(r[0], square(32, 0.05))]).result()\n"
        + "    v = v * 0.99999\n"
        * _DEEP
        + "    w = _second.submit(v).result()\n"
        "    shift_phase(d[3].tone, w)\n"
        "    drive(d[3], square(40, 0.1))\n"
    )
    scope = {"_first": _first, "_second": _second}
    exec(source, scope)  # noqa: S102
    controllers = [
        pulse.Controller(clock_ghz=2.0, drive_lines=lines, readout_lines=lines)
        for lines in ([0, 1], [2, 3])
    ]
    system = pulse.quantum_system(
        name="deep_values",
        qudits={i: PhysicalQudit(i, 4.5e9 + 1.0e5 * i, 37.7, 9.2) for i in range(4)},
        control_system=ControlSystem(controllers=controllers, reference_clock_ghz=2.0),
        clock_ghz=2.0,
    )
    lowered = pulse.compile(pulse.kernel(scope["k"]), quantum_system=system).lower(
        system.qudits[0:4]
    )
    assert list(pulse.controller.check(lowered)) == []
    kinds = [event.kind for event in lowered.schedule]
    assert kinds.count("drive") == 1
