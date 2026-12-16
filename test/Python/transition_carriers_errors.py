# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# A drive on the (2, 3) tone of a carrier qudit simulated with 3 levels: the
# error gives the reason alone, without the operation it stopped at.
# Replaces, from tests/physics/test_transition_carriers.py (its check of
# the message):
#   test_a_tone_above_the_simulated_levels_is_an_invalid_value

import math

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import Drive, PhysicalQudit, TransmonModel

SCALE = math.pi / 50


def _system(levels=3, alpha=None, frequency=None, t1_us=0.0, t2_star_us=0.0, **qudit):
    return pulse.quantum_system(
        name="carriers",
        clock_ghz=1.0,
        qudits={
            0: PhysicalQudit(
                0,
                frequency,
                t1_us,
                t2_star_us,
                anharmonicity_hz=alpha,
                drive=Drive(amplitude_scale_rad_per_ns=SCALE),
                **qudit,
            )
        },
        model=TransmonModel(levels={0: levels}),
    )


@pulse.kernel
def top(q):
    d = get_drive_line(q)
    drive(d, square(25, 1.0), tone=d.tones[(2, 3)])


qs = _system(levels=4)
lowered = pulse.compile(top, quantum_system=qs).lower(qs.qudits[0])
try:
    pulse.simulate(lowered, levels=3)
except pulse.InvalidValueError as error:
    print("// CASE: above_the_levels")
    print(str(error))

# CHECK-LABEL: // CASE: above_the_levels{{$}}
# CHECK-NOT:   pulse.drive
