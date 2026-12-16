# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Kernels that state the period of their loop with pulse.round_period: the
# loop of the scheduled module carries it. Replaces, from
# tests/test_round_period.py, the module checks of:
#   test_a_kernel_states_the_period_of_its_loop
#   test_in_a_kernel_with_its_own_schedule_it_leaves_the_kernels_before_it_alone
#   test_a_period_longer_than_the_loop_needs_holds_in_every_round

import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.ops import drive, get_drive_line, square, sync, wait
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q, ladder_target  # noqa: E402

# As the suite does, the process quantum system is the ladder of 8192 qudits.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
system = pulse.quantum_system("transmon_surface17")


@pulse.kernel(unroll_threshold=0)
def rounds(a, b):
    da, db = get_drive_line(a), get_drive_line(b)
    for _ in range(3):
        drive(da, square(40, 0.25))
        pulse.round_period(72)
        drive(db, square(16, 0.1))
    drive(da, square(40, 0.25))
    drive(db, square(16, 0.1))


@pulse.kernel(schedule="alap")
def _late(a, b):
    drive(get_drive_line(a), square(80, 0.25))
    drive(get_drive_line(b), square(16, 0.1))


@pulse.kernel(schedule="asap")
def _first(a, b):
    _late(a, b)


def _after_blocks(stated):
    @pulse.kernel(schedule="asap", unroll_threshold=0)
    def periodic(a):
        d = get_drive_line(a)
        for _ in range(3):
            drive(d, square(40, 0.25))
            if stated:
                pulse.round_period(72)

    @pulse.kernel(unroll_threshold=0)
    def top(a, b):
        _first(a, b)
        periodic(a)

    return top


def _held_open(period, rounds):
    @pulse.kernel(unroll_threshold=0)
    def k(a, c):
        da, dc = get_drive_line(a), get_drive_line(c)
        drive(da, square(24, 0.2))
        for _ in range(rounds):
            pulse.round_period(period)
            wait(dc, 20)
            sync(dc, da)
            wait(dc, 12)
            drive(da, square(40, 0.2))
            wait(da, 12)

    return k


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# A kernel states the period of its loop.
for policy in POLICIES:
    program = pulse.compile(rounds, quantum_system=system, schedule=policy).lower(
        system.qudits[0], system.qudits[1]
    )
    case(f"stated_{policy}", program.mlir())

# CHECK-LABEL: // CASE: stated_asap{{$}}
# CHECK:       } {pulse.period_cycles = 72 : i64}
# CHECK-LABEL: // CASE: stated_alap{{$}}
# CHECK:       } {pulse.period_cycles = 72 : i64}
# CHECK-LABEL: // CASE: stated_rcp{{$}}
# CHECK:       } {pulse.period_cycles = 72 : i64}
# CHECK-LABEL: // CASE: stated_alap_rcp{{$}}
# CHECK:       } {pulse.period_cycles = 72 : i64}

# In a kernel with its own schedule, after a kernel with its own.
for policy in ("asap", "alap"):
    compiled = pulse.compile(_after_blocks(True), quantum_system=system, schedule=policy)
    case(f"own_schedule_{policy}", compiled.lower(system.qudits[0], system.qudits[1]).mlir())

# CHECK-LABEL: // CASE: own_schedule_asap{{$}}
# CHECK:       } {pulse.period_cycles = 72 : i64}
# CHECK-LABEL: // CASE: own_schedule_alap{{$}}
# CHECK:       } {pulse.period_cycles = 72 : i64}

# A period longer than the loop needs: the module holds one line with an
# scf.for, and it runs the stated rounds. The lines that hold one, then "end".
for policy in POLICIES:
    for count in (6, 1000):
        program = pulse.compile(_held_open(104, count), schedule=policy).lower(Q[0], Q[1])
        loops = [line for line in program.mlir().splitlines() if "scf.for" in line]
        case(f"held_{policy}_{count}", "\n".join([*loops, "end"]))

# CHECK-LABEL: // CASE: held_asap_6{{$}}
# CHECK-NEXT:  %c0 to %c6 step %c1
# CHECK-NEXT:  {{^}}end{{$}}
# CHECK-LABEL: // CASE: held_asap_1000{{$}}
# CHECK-NEXT:  %c0 to %c1000 step %c1
# CHECK-NEXT:  {{^}}end{{$}}
# CHECK-LABEL: // CASE: held_alap_6{{$}}
# CHECK-NEXT:  %c0 to %c6 step %c1
# CHECK-NEXT:  {{^}}end{{$}}
# CHECK-LABEL: // CASE: held_alap_1000{{$}}
# CHECK-NEXT:  %c0 to %c1000 step %c1
# CHECK-NEXT:  {{^}}end{{$}}
# CHECK-LABEL: // CASE: held_rcp_6{{$}}
# CHECK-NEXT:  %c0 to %c6 step %c1
# CHECK-NEXT:  {{^}}end{{$}}
# CHECK-LABEL: // CASE: held_rcp_1000{{$}}
# CHECK-NEXT:  %c0 to %c1000 step %c1
# CHECK-NEXT:  {{^}}end{{$}}
# CHECK-LABEL: // CASE: held_alap_rcp_6{{$}}
# CHECK-NEXT:  %c0 to %c6 step %c1
# CHECK-NEXT:  {{^}}end{{$}}
# CHECK-LABEL: // CASE: held_alap_rcp_1000{{$}}
# CHECK-NEXT:  %c0 to %c1000 step %c1
# CHECK-NEXT:  {{^}}end{{$}}
