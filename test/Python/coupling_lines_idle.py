# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Idle replacement beside a coupling line: a coupling pulse in a rolled loop,
# and a wait on a coupling line that drives nothing. Replaces, from
# tests/test_coupling_lines_idle.py (their IR checks):
#   test_a_coupling_pulse_in_a_rolled_loop_cuts_the_window_of_every_round
#   test_a_coupling_line_with_no_pulse_leaves_the_gaps_as_they_are

import cudaq_pulse as pulse
from cudaq_pulse.ops import (
    drive,
    get_coupling_line,
    get_drive_line,
    square,
    sync,
    wait,
)
from cudaq_pulse.quantum_systems import Coupling, PhysicalQudit
from cudaq_pulse.quantum_systems.tuning import ExchangeControl, FluxTuning

_TUNING = FluxTuning(ec_hz=1.65e8, ej_max_hz=2.6e10, asymmetry=0.47, idle_flux=0.0)
_EXCHANGE = ExchangeControl(
    unit="flux_quantum", amplitudes=(-0.4, 0.0, 0.4), exchange_hz=(9.0e6, 4.0e6, 9.0e6)
)
QS = pulse.quantum_system(
    name="tuned",
    qudits={
        i: PhysicalQudit(i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-3.0e8, tuning=_TUNING)
        for i in range(2)
    },
    couplings=[Coupling((0, 1), 4.0e6, control=_EXCHANGE)],
)
A, D = QS.qudits[0], QS.qudits[1]


@pulse.kernel
def echo(qudit, window):
    line = get_drive_line(qudit)
    lead = (window - 40) // 2
    wait(line, lead)
    drive(line, square(40, 0.1))
    wait(line, window - 40 - lead)


def _idled(kernel, schedule="asap"):
    compiled = pulse.compile(kernel, quantum_system=QS, schedule=schedule)
    rule = pulse.IdleReplacement(echo, threshold=100 * pulse.ns)
    return compiled.replace_idle(rule).lower(A, D)


@pulse.kernel
def rounds(a, d):
    ca = get_coupling_line(a)
    da, dd = get_drive_line(a), get_drive_line(d)
    for _ in range(5):
        drive(da, square(40, 0.1))
        drive(ca, square(200, 0.1))
        drive(dd, square(900, 0.1))
        sync(da, dd, ca)


@pulse.kernel
def waits(a, d, with_line):
    da, dd = get_drive_line(a), get_drive_line(d)
    if with_line:
        wait(get_coupling_line(a), 300)
    for _ in range(4):
        drive(da, square(40, 0.1))
        drive(dd, square(900, 0.1))
        sync(da, dd)
    drive(da, square(40, 0.1))


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


case("rounds", _idled(rounds).mlir())
for with_line in (True, False):
    lowered = pulse.compile(waits, quantum_system=QS, schedule="asap").lower(A, D, with_line)
    case(f"waits_with_line_{with_line}", lowered.mlir())

# CHECK-LABEL: // CASE: rounds{{$}}
# CHECK:       scf.for

# CHECK-LABEL: // CASE: waits_with_line_True{{$}}
# CHECK:       pulse.coupling_lines
# CHECK-LABEL: // CASE: waits_with_line_False{{$}}
# CHECK-NOT:   pulse.coupling_lines
