# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# The programs the scaling tests of tests/test_perf_guard.py time: kept
# loops, coupling rounds written out, and calls loaded on delayed lines.
# Replaces the IR checks of, from tests/test_perf_guard.py:
#   test_the_segments_of_a_rolled_loop_that_opens_none_are_found_in_constant_time
#   test_a_pumped_round_deep_in_kept_loops_is_checked_in_flat_time
#   test_a_function_that_holds_a_coupling_line_loads_in_linear_time
#   test_many_calls_load_on_delayed_lines_as_on_undelayed_ones

import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse import Controller, ControlSystem
from cudaq_pulse.controller import DriveLine, ReadoutLine
from cudaq_pulse.ops import shift_phase

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q  # noqa: E402
from tests.test_load_coupling_lines import as_written, control_system, quantum_system  # noqa: E402
from tests.test_perf_guard import (  # noqa: E402
    _SYNCED_PUMPED_ROUND,
    ROLLED_TRIPS,
    _calls_on_two_lines,
    _inside,
    _outer_rounds,
)


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# test_the_segments_of_a_rolled_loop_that_opens_none_are_found_in_constant_time
@pulse.classical(max_latency_ns=20, latency_mode="blocking", link=0)
def hold(x: float) -> float:
    return x


def inside(n: int):
    @pulse.kernel
    def kernel(q):
        line = get_drive_line(q)
        for _ in range(3):
            for _ in range(n):
                drive(line, square(8, 0.1))
                wait(line, 16)
            drive(line, square(8, hold.submit(0.1).result()))

    return kernel


for n in ROLLED_TRIPS:
    lowered = pulse.compile(inside(n), schedule="asap", unroll_threshold=0).lower(Q[0])
    case(f"segments_{n}", lowered.mlir())

# test_a_pumped_round_deep_in_kept_loops_is_checked_in_flat_time
for depth in (8, 12):
    program = _outer_rounds(_inside((2,) * (depth - 1), _SYNCED_PUMPED_ROUND), "asap", waited=False)
    for rounds in (1_000, 1_000_000):
        text = program(rounds)()
        case(f"pumped_{depth}_{rounds}_loops", text)
        case(f"pumped_{depth}_{rounds}_placed", text)


# test_a_function_that_holds_a_coupling_line_loads_in_linear_time
@pulse.kernel
def rounds(a, b, n: int):
    da = get_drive_line(a)
    c = get_coupling_line(a, b)
    t = c.tone
    for _ in range(n):
        drive(da, square(16, 0.5))
        sync(da, c)
        shift_phase(da.tone, 0.1)
        drive(c, square(16, 0.4), tone=t)
        drive(c, square(16, 0.2))
        sync(da, c)


for n in (250, 2000):
    undelayed = control_system()
    system = quantum_system(undelayed)
    text, qudits = as_written(
        pulse.compile(
            rounds, quantum_system=system, control_system=undelayed, unroll_threshold=10**9
        ).lower(*system.qudits, n)
    )
    case(f"coupling_{n}_loops", text)
    case(f"coupling_{n}_baseband", text)

# test_many_calls_load_on_delayed_lines_as_on_undelayed_ones
box = Controller(
    drive_lines=[DriveLine(0, delay_ns=3.5), 1, 2, 3],
    readout_lines=[0, 1, 2, ReadoutLine(3, delay_ns=0.0)],
)
loaded = pulse.load(
    _calls_on_two_lines(3200),
    entry="main",
    qudits=[Q[0], Q[1]],
    schedule="asap",
    control_system=ControlSystem(controllers=[box]),
)
case("delayed_calls", loaded.mlir())

# CHECK-LABEL: // CASE: segments_100{{$}}
# CHECK-COUNT-2: scf.for

# CHECK-LABEL: // CASE: segments_10000000{{$}}
# CHECK-COUNT-2: scf.for

# CHECK-LABEL: // CASE: pumped_8_1000_loops{{$}}
# CHECK-COUNT-8: scf.for
# CHECK-NOT:   scf.for

# CHECK-LABEL: // CASE: pumped_8_1000_placed{{$}}
# CHECK-NOT:   pulse.unplaced

# CHECK-LABEL: // CASE: pumped_8_1000000_loops{{$}}
# CHECK-COUNT-8: scf.for
# CHECK-NOT:   scf.for

# CHECK-LABEL: // CASE: pumped_8_1000000_placed{{$}}
# CHECK-NOT:   pulse.unplaced

# CHECK-LABEL: // CASE: pumped_12_1000_loops{{$}}
# CHECK-COUNT-12: scf.for
# CHECK-NOT:   scf.for

# CHECK-LABEL: // CASE: pumped_12_1000_placed{{$}}
# CHECK-NOT:   pulse.unplaced

# CHECK-LABEL: // CASE: pumped_12_1000000_loops{{$}}
# CHECK-COUNT-12: scf.for
# CHECK-NOT:   scf.for

# CHECK-LABEL: // CASE: pumped_12_1000000_placed{{$}}
# CHECK-NOT:   pulse.unplaced

# CHECK-LABEL: // CASE: coupling_250_loops{{$}}
# CHECK-NOT:   scf.for

# CHECK-LABEL: // CASE: coupling_250_baseband{{$}}
# CHECK-COUNT-250: pulse.drive_baseband
# CHECK-NOT:   pulse.drive_baseband

# CHECK-LABEL: // CASE: coupling_2000_loops{{$}}
# CHECK-NOT:   scf.for

# CHECK-LABEL: // CASE: coupling_2000_baseband{{$}}
# CHECK-COUNT-2000: pulse.drive_baseband
# CHECK-NOT:   pulse.drive_baseband

# CHECK-LABEL: // CASE: delayed_calls{{$}}
# CHECK-NOT:   pulse.call
