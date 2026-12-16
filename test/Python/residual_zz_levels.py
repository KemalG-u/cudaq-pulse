# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck %s

# The lowering reads a residual ZZ entry's levels from the quantum system:
# the simulation target's attributes end with the static terms, the one
# without levels and the one with levels = [2, 1]. Replaces
# test_the_lowering_reads_the_levels_from_the_static_term
# (tests/test_residual_zz_levels.py).

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import MicrowaveDrive, PhysicalQudit, ResidualZZ
from cudaq_pulse.runtime._attributes import _target_attributes

system = pulse.quantum_system(
    name="pair",
    qudits={
        q: PhysicalQudit(
            q,
            5.0e9 + 0.3e9 * q,
            0.0,
            0.0,
            anharmonicity_hz=-200.0e6,
            drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
        )
        for q in range(2)
    },
    residual_zz=[ResidualZZ((1, 0), -4.5e4), ResidualZZ((1, 0), 1.0e6, levels=(2, 1))],
)

print("// CASE: target attributes")
print(
    _target_attributes(
        system._description, (0, 1), integrator="rk4", levels="level_counts = [3, 3]"
    )
)
print("// END")

# CHECK-LABEL: // CASE: target attributes
# CHECK:       static_terms = [#pulse.static_term<zz, qudits = [1, 0], rate_hz = -4.50000000000000000e+04>, #pulse.static_term<zz, qudits = [1, 0], levels = [2, 1], rate_hz = 1.00000000000000000e+06>]>{{$}}
# CHECK-NEXT:  // END
