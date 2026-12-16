# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck %s

# The statement `expectation(qudit, operator)` is an op of the simulation
# dialect that takes and gives back the lines: it has no duration, stands at
# the latest time its qudit's lines come free, and a printed one that names
# its qudits loads back with them. Replaces
# test_the_statement_is_an_op_that_takes_and_gives_back_the_lines,
# test_the_statement_stands_at_the_latest_of_its_lines and
# test_a_statement_that_names_its_qudits_loads_back
# (tests/test_expectation.py).

import cudaq_pulse as pulse
from cudaq_pulse.ops import (
    drive,
    expectation,
    get_drive_line,
    get_readout_line,
    readout,
    square,
)
from cudaq_pulse.quantum_systems import MicrowaveDrive, PhysicalQudit


def _system(anharmonicity_hz):
    return pulse.quantum_system(
        name="expectation",
        qudits={
            0: PhysicalQudit(
                0,
                4.0e9,
                0.0,
                0.0,
                anharmonicity_hz=anharmonicity_hz,
                drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
            )
        },
    )


OSCILLATOR = _system(0.0)
QUBIT = _system(-2.0e8)


def number(a):
    return a.conj().T @ a


# After a drive of 40 cycles: the statement takes the drive line, has the
# operator's number and name, no duration, and starts at 40.
@pulse.kernel
def after_a_drive(q):
    d = get_drive_line(q)
    get_readout_line(q)
    drive(d, square(40, 0.1))
    n = expectation(q, number)
    drive(d, square(20, 0.1))
    return n


print("// CASE: an op that takes and gives back the lines")
print(pulse.compile(after_a_drive).lower(QUBIT.qudits[0]).mlir())

# CHECK-LABEL: // CASE: an op that takes and gives back the lines
# CHECK:       simulation.expectation
# CHECK-SAME:  duration_cycles = 0
# CHECK-SAME:  start_cycles = 40
# CHECK-SAME:  number = 0
# CHECK-SAME:  operator_name = "number__0"


# The drive line comes free at 40, the readout line at 64: the statement
# stands at 64.
@pulse.kernel
def after_a_readout(q):
    d, r = get_drive_line(q), get_readout_line(q)
    drive(d, square(40, 0.1))
    readout(r, square(64, 0.05))
    n = expectation(q, number)
    drive(d, square(20, 0.1))
    return n


print("// CASE: at the latest of its lines")
print(pulse.compile(after_a_readout, schedule="asap").lower(QUBIT.qudits[0]).mlir())

# CHECK-LABEL: // CASE: at the latest of its lines
# CHECK:       simulation.expectation
# CHECK-SAME:  start_cycles = 64

# A printed statement that names its qudits (simulation.qudits) loads back
# with them: load keeps the statement's own attributes.
TAKEN = """
module {
  func.func @taken(%q: !pulse.qudit) attributes {
      pulse.schedule_state = #pulse.schedule_state<timed>} {
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %n = arith.constant 40 : i64
    %amp = arith.constant 0.05 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %d2 = simulation.expectation %d1 <{duration_cycles = 0 : i64, start_cycles = 40 : i64}>
        {number = 0 : i64, operator_name = "number__0", simulation.qudits = array<i64: 0>}
        : !pulse.drive_line -> !pulse.drive_line
    return
  }
}
"""

print("// CASE: names its qudits, loaded back")
print(pulse.load(TAKEN, entry="taken", qudits=[OSCILLATOR.qudits[0]]).mlir())
print("// END")

# CHECK-LABEL: // CASE: names its qudits, loaded back
# CHECK:       simulation.expectation
# CHECK-SAME:  simulation.qudits = array<i64: 0>
# CHECK-LABEL: // END
