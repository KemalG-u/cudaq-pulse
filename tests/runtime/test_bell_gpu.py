# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU integration test: 2-qubit Bell state from XX coupling."""

import math

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.quantum_systems import Coupling, PhysicalQudit

from tests._handles import Q
from tests.runtime._lowering import evolve, on

gpu = pytest.mark.gpu


@gpu
def test_bell_gpu_execution():
    """Resonant exchange takes |10> to (|10> - i|01>) / sqrt(2) in pi / (4 g)."""

    qudits = {
        index: PhysicalQudit(
            index=index,
            frequency_hz=5.0e9,
            anharmonicity_hz=-200.0e6,
            t1_us=0.0,
            t2_star_us=0.0,
        )
        for index in range(2)
    }
    target = pulse.quantum_system(
        name="xx-bell-test",
        qudits=qudits,
        couplings=[Coupling((0, 1), strength_hz=5.0e6)],
    )

    @pulse.kernel
    def bell_xx(q0, q1):
        d0 = get_drive_line(q0)
        d1 = get_drive_line(q1)
        wait(d0, 50)
        wait(d1, 50)
        sync(d0, d1)

    ir = (bell_xx, Q[0], Q[1])
    # Qudit 0 is the least significant digit: index 1 is q0 excited.
    result = evolve(
        on(target, *ir),
        t_start=0.0,
        t_end=25.0,
        step_count=250,
        integrator="rk4",
        initial_state=[0.0, 1.0, 0.0, 0.0],
    )

    state = result.final_state
    expected = np.array([0.0, 1.0, -1.0j, 0.0]) / math.sqrt(2.0)
    fidelity = abs(np.vdot(expected, state)) ** 2
    assert state.shape == (4,)
    assert fidelity > 0.999
