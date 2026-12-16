# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Ten rounds of a pump on the coupling line of a pumped pair, kept and
# written out, each simulated first as the test did. Replaces, from
# tests/runtime/test_pumped_operator_couplings.py (its IR checks):
#   test_a_kept_loop_of_pumps_is_the_reference_and_its_rounds_written_out

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.quantum_systems import Coupling, OscillatorModel, PhysicalQudit

_DS, _DB = 6, 3
_FS, _FB = 5.0e9, 8.0e9


def two_photon(a, b):
    return a @ a @ b.conj().T


def pump(amplitude):
    return 2.0e6 * amplitude


def _system(operator=two_photon, control=pump, fb=_FB):
    return pulse.quantum_system(
        name="pumped_pair",
        qudits={
            0: PhysicalQudit(0, _FS, 0.0, 0.0, anharmonicity_hz=None),
            1: PhysicalQudit(1, fb, 0.0, 0.0, anharmonicity_hz=None),
        },
        couplings=[Coupling((0, 1), 0.0, operator=operator, control=control)],
        model=OscillatorModel(levels={0: _DS, 1: _DB}),
    )


@pulse.kernel
def rounds_of_pumps(s, b, step: float, detuning: float, rounds: int):
    get_drive_line(s)
    get_drive_line(b)
    p = get_coupling_line(s, b)
    shift_frequency(p.tone, detuning)
    for _ in range(rounds):
        drive(p, square(40, 1.0), tone=p.tone)
        shift_phase(p.tone, step)


def _fock(s, b):
    psi = np.zeros(_DS * _DB, complex)
    psi[s + _DS * b] = 1.0
    return psi


def _simulated(kernel, qs, *args, psi0, **options):
    s, b = qs.qudits[0], qs.qudits[1]
    lowered = pulse.compile(kernel, quantum_system=qs, **options).lower(s, b, *args)
    pulse.simulate(lowered, initial_state=np.outer(psi0, psi0.conj()))
    return lowered


for detuning_hz in (0.0, 1.5e6):
    qs, rounds, step = _system(), 10, 0.25
    psi0 = _fock(2, 0)
    for form, threshold in (("kept", 0), ("written_out", 1000)):
        lowered = _simulated(
            rounds_of_pumps, qs, step, detuning_hz, rounds, psi0=psi0, unroll_threshold=threshold
        )
        print(f"// CASE: {form}_{detuning_hz}")
        print(lowered.mlir())

# CHECK-LABEL: // CASE: kept_0.0{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written_out_0.0{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept_1500000.0{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written_out_1500000.0{{$}}
# CHECK-NOT:   scf.for
