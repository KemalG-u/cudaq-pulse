# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# The calibration of the Y gate on a qudit calibrated for X (a DRAG pulse)
# and readout: X at ninety degrees. Replaces, from
# tests/test_gate_calibrations.py:
#   test_a_y_pulse_plays_x_at_ninety_degrees

import os

import cudaq_pulse as pulse
from cudaq_pulse.gates import CZ, READOUT, X
from cudaq_pulse.quantum_systems import Coupling, DragPulse, FluxCZ, PhysicalQudit, ReadoutPulse

os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")

_X = DragPulse(duration_ns=40.0, sigma_ns=10.0)
_READOUT = ReadoutPulse(duration_ns=300.0, sigma_ns=10.0, integration_ns=400.0)


def _qudit(index=0, **fields):
    fields.setdefault("calibrations", {X: _X, READOUT: _READOUT})
    return PhysicalQudit(index, 5.0e9 + 1e8 * index, 50.0, 30.0, anharmonicity_hz=-2.0e8, **fields)


def _device(**fields):
    qudits = {0: _qudit(0, **fields), 1: _qudit(1)}
    cz = FluxCZ(duration_ns=60.0, buffer_ns=10.0, interaction_frequency_hz=4.4e9)
    couplings = [Coupling((0, 1), 5.0e6, calibrations={CZ: cz})]
    return pulse.quantum_system(name="gates", qudits=qudits, couplings=couplings)


@pulse.kernel
def y(q):
    d = get_drive_line(q)
    drive(d, d.get_calibration(pulse.gates.Y))


print("// CASE: y")
print(y.lower(_device().qudits[0]).mlir())
# CHECK-LABEL: // CASE: y{{$}}
# CHECK-DAG:   pulse.drag
# CHECK-DAG:   pulse.square
# CHECK-DAG:   pulse.mul
