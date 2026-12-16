# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU integration tests: quantum-algorithm building blocks.

Single-qubit rotations and gate-sequence identities run on the GPU. The
multi-qubit entangling schedules are checked as compile and lowering
structure tests, not as fidelity assertions.
"""

import math

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.quantum_systems import MicrowaveDrive, PhysicalQudit

from tests._handles import Q
from tests.runtime._lowering import evolve, on

gpu = pytest.mark.gpu


def _unitary_qudit(index, frequency_hz):
    return PhysicalQudit(
        index=index,
        frequency_hz=frequency_hz,
        anharmonicity_hz=-200.0e6,
        t1_us=0.0,
        t2_star_us=0.0,
        drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
    )


def _single_qudit_target():
    return pulse.quantum_system(name="algo-1q", qudits={0: _unitary_qudit(0, 5.0e9)})


def _evolve_1q(kernel):
    return evolve(
        on(_single_qudit_target(), kernel, Q[0]),
        t_start=0.0,
        t_end=40.0,
        step_count=400,
        integrator="rk4",
    ).final_state


@gpu
def test_single_qudit_x_rotation():
    """An X(pi) rotation flips |0> -> |1>."""

    @pulse.kernel
    def x_pi(q0):
        d0 = get_drive_line(q0)
        drive(d0, square(40, math.pi / 20.0))

    assert abs(_evolve_1q(x_pi)[1]) ** 2 > 0.99


@gpu
def test_single_qudit_y_rotation():
    """A Y(pi) rotation (phase pi/2) flips |0> -> |1>."""

    @pulse.kernel
    def y_pi(q0):
        d0 = get_drive_line(q0)
        shift_phase(d0.tone, math.pi / 2)
        drive(d0, square(40, math.pi / 20.0))

    assert abs(_evolve_1q(y_pi)[1]) ** 2 > 0.99


@gpu
def test_bloch_half_rotation():
    """An X(pi/2) rotation produces an equal superposition."""

    @pulse.kernel
    def x90(q0):
        d0 = get_drive_line(q0)
        drive(d0, square(40, math.pi / 40.0))

    assert abs(_evolve_1q(x90)[1]) ** 2 == pytest.approx(0.5, abs=0.05)


@gpu
def test_gate_sequence_identity():
    """Two X(pi) rotations compose to the identity, returning to |0>."""

    @pulse.kernel
    def xx(q0):
        d0 = get_drive_line(q0)
        drive(d0, square(40, math.pi / 20.0))
        drive(d0, square(40, math.pi / 20.0))

    assert abs(_evolve_1q(xx)[0]) ** 2 > 0.95
