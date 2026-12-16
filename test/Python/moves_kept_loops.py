# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Moves on a move line (a test line: 1 us per um of the longest distance),
# alone and in kept loops. Replaces the text checks of, from
# tests/test_moves.py:
#   test_a_move_carries_qudits_on_its_line_for_the_lines_shortest_duration
#   test_a_loop_whose_rounds_end_where_they_begin_stays_one_loop_with_its_shifts
#   test_a_move_line_first_taken_in_a_loop_is_taken_before_it_and_the_loop_kept
#   test_a_kept_loop_drives_a_qudit_in_transit_on_a_line_that_reaches_it

import math
import os

import cudaq_pulse as pulse
from cudaq_pulse import _sites
from cudaq_pulse.controller import ControllerLimitError, DriveLine, MoveLine
from cudaq_pulse.quantum_systems import PhysicalQudit

os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")

# Sixteen sites at y = 0 and sixteen at y = 40 um, 6 um apart; qudits 0..3
# start at sites 0..3 (as the tests' fixture sets them).
POSITIONS = [(6.0 * i, 0.0) for i in range(16)] + [(6.0 * i, 40.0) for i in range(16)]
START = {q: q for q in range(4)}
_sites.system_sites = lambda system: (POSITIONS, START)


class SlowLine(MoveLine):
    """1 us per um of the longest distance a move carries a qudit; a move of
    qudits that would cross along x is not one it makes."""

    def __init__(self, *, name=None, ns_per_um=1000.0):
        super().__init__(name=name)
        self.ns_per_um = ns_per_um
        self.asked = []

    def shortest_ns(self, positions, at, moving):
        self.asked.append((dict(at), dict(moving)))
        qudits = sorted(moving)
        for i, a in enumerate(qudits):
            for b in qudits[i + 1 :]:
                before = positions[at[a]][0] - positions[at[b]][0]
                after = positions[moving[a]][0] - positions[moving[b]][0]
                if before * after < 0:
                    raise ControllerLimitError([f"qudits {a} and {b} would cross along x"])
        return self.ns_per_um * max(
            math.dist(positions[at[q]], positions[s]) for q, s in moving.items()
        )


QS = pulse.quantum_system(
    name="movable",
    qudits={
        i: PhysicalQudit(i, 5.0e9 + 1.0e7 * i, 50.0, 30.0, anharmonicity_hz=-2.5e8)
        for i in range(4)
    },
    clock_ghz=1.0,
)
LINE = SlowLine(name="mover")
BOX = pulse.Controller(
    clock_ghz=1.0,
    drive_lines=[DriveLine(i) for i in range(4)],
    readout_lines=list(range(4)),
    move_lines=[LINE],
)
REACHING = pulse.Controller(
    clock_ghz=1.0,
    drive_lines=[DriveLine(0, reaches_moving=True), DriveLine(1), DriveLine(2), DriveLine(3)],
    readout_lines=list(range(4)),
    move_lines=[LINE],
)


def lowered(kernel, box=BOX, **options):
    q = QS.qudits
    return pulse.compile(kernel, quantum_system=QS, control_system=box, **options).lower(
        q[0], q[1], q[2], q[3]
    )


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


@pulse.kernel
def there_and_back(a, b, c, d):
    mover = get_move_line()
    move(mover, a, b, to=(16, 17))
    move(mover, [a, b], to=(0, 1), duration=50 * pulse.us)


text = lowered(there_and_back).mlir()
case("there_and_back", text)
case("there_and_back_count", text)
# CHECK-LABEL: // CASE: there_and_back{{$}}
# CHECK-DAG:   pulse.get_move_line {line = 0 : i64} : !pulse.move_line
# CHECK-DAG:   from_sites = array<i64: 0, 1>, to_sites = array<i64: 16, 17>
# CHECK-LABEL: // CASE: there_and_back_count{{$}}
# CHECK-COUNT-2: pulse.move{{ }}
# CHECK-NOT:     pulse.move{{ }}


@pulse.kernel
def kept_cycle(a, b, c, d):
    mover = get_move_line()
    raman = get_drive_line(a)
    for _ in range(1000):
        move(mover, a, b, to=(16, 17))
        sync(mover, raman)
        drive(raman, square(200, 0.1))
        sync(raman, mover)
        move(mover, a, b, to=(0, 1))
        sync(mover, raman)


case("kept_cycle", lowered(kept_cycle).mlir())
# CHECK-LABEL: // CASE: kept_cycle{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for


def out_and_back(a, b):
    """A helper that takes the move line itself, as a gate's kernel would."""
    mover = get_move_line()
    move(mover, a, b, to=(16, 17))
    move(mover, a, b, to=(0, 1))


@pulse.kernel
def line_taken_in_the_loop(a, b, c, d):
    for _ in range(1000):
        out_and_back(a, b)


text = lowered(line_taken_in_the_loop).mlir()
case("taken_in_the_loop", text)
case("taken_in_the_loop_order", text)
# CHECK-LABEL: // CASE: taken_in_the_loop{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# The move line is taken before the loop.
# CHECK-LABEL: // CASE: taken_in_the_loop_order{{$}}
# CHECK-NOT:   scf.for
# CHECK:       pulse.get_move_line
# CHECK:       scf.for


@pulse.kernel
def kept_cycle_reaching(a, b, c, d):
    mover = get_move_line()
    raman = get_drive_line(a)
    for _ in range(1000):
        move(mover, a, b, to=(16, 17))
        drive(raman, square(200, 0.1))
        move(mover, a, b, to=(0, 1))


for policy in ("asap", "alap", "rcp", "alap_rcp"):
    case(f"reaching_{policy}", lowered(kept_cycle_reaching, box=REACHING, schedule=policy).mlir())
# CHECK-LABEL: // CASE: reaching_asap{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: reaching_alap{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: reaching_rcp{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: reaching_alap_rcp{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
