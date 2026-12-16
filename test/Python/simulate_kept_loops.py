# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Kernels the simulator runs with their loops kept as loops. Replaces the IR
# checks of, from tests/runtime/test_simulate.py:
#   test_resets_in_a_retained_loop
#   test_a_retained_loop_simulates_like_its_unrolling
#   test_the_default_end_of_a_loop_kept_as_a_loop_is_that_of_its_events

import math
import sys
from pathlib import Path

import cudaq_pulse as pulse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q  # noqa: E402

_PI = math.pi / 20.0
_HALF_PI = math.pi / 40.0


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# test_resets_in_a_retained_loop
@pulse.kernel
def repeated_reset(q0):
    d0 = get_drive_line(q0)
    r0 = get_readout_line(q0)
    drive(d0, square(40, _HALF_PI))
    for _ in range(3):
        sync(d0, r0)
        bit = readout(r0, square(200, 0.05))
        if bit:
            drive(d0, square(40, _PI))


case("resets", repeated_reset.lower(Q[0]).mlir())


# test_a_retained_loop_simulates_like_its_unrolling
@pulse.kernel
def rolled(q0):
    d0 = get_drive_line(q0)
    for _ in range(4):
        drive(d0, square(40, 0.02))
        shift_phase(d0.tone, 0.7)


case("rolled", rolled.lower(Q[0]).mlir())


# test_the_default_end_of_a_loop_kept_as_a_loop_is_that_of_its_events
@pulse.kernel
def rounds(q0, q1):
    d = get_drive_line(q0)
    e = get_drive_line(q1)
    drive(d, square(8, 0.1))
    for _ in range(4):
        drive(d, square(8, 0.05))
        wait(d, 6)
    drive(d, square(4, 0.2))
    # The other line's loop ends after the first line's last pulse.
    for _ in range(5):
        wait(e, 10)
        drive(e, square(8, 0.05))


for schedule in ("asap", "alap"):
    lowered = pulse.compile(rounds, schedule=schedule, unroll_threshold=0).lower(Q[0], Q[1])
    case(f"end_{schedule}", lowered.mlir())

# CHECK-LABEL: // CASE: resets{{$}}
# CHECK:       scf.for

# CHECK-LABEL: // CASE: rolled{{$}}
# CHECK:       scf.for

# CHECK-LABEL: // CASE: end_asap{{$}}
# CHECK:       scf.for

# CHECK-LABEL: // CASE: end_alap{{$}}
# CHECK:       scf.for
