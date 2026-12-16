# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Times given in units: a rolled loop of waits a parameter long, and an
# answer in nanoseconds converted to cycles. Replaces the IR checks of, from
# tests/test_units.py:
#   test_loops_and_parameters_take_times
#   test_an_answer_in_nanoseconds_converts_with_one_multiply

import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse import ControlSystem
from cudaq_pulse.classical import Link

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q  # noqa: E402

ns = pulse.ns


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# test_loops_and_parameters_take_times
@pulse.kernel(unroll_threshold=0)
def rolled(q, step):
    d = get_drive_line(q)
    for _ in range(40):
        drive(d, square(8, 0.1))
        wait(d, step)


case("rolled", rolled.lower(Q[0], 10 * ns).generic.mlir())


# test_an_answer_in_nanoseconds_converts_with_one_multiply
@pulse.classical(max_latency_ns=60, link="controller")
def wait_length(x: float) -> float:
    return x


@pulse.kernel
def answer_in_nanoseconds(q):
    d = get_drive_line(q)
    drive(d, square(8, 0.1))
    f = wait_length.submit(1.0)
    wait(d, f.result() * pulse.ns, bounds=(0, 4 * pulse.us))
    drive(d, square(8, 0.1))


machine = ControlSystem(links={"controller": Link(fixed_ns=10)})
text = pulse.compile(answer_in_nanoseconds, control_system=machine).lower(Q[0]).mlir()
for name in ("multiply", "constant", "max_cycles"):
    case(f"nanoseconds_{name}", text)

# CHECK-LABEL: // CASE: rolled{{$}}
# CHECK:       scf.for

# CHECK-LABEL: // CASE: nanoseconds_multiply{{$}}
# CHECK:       classical.wait
# CHECK:       arith.mulf
# CHECK-NOT:   arith.mulf

# CHECK-LABEL: // CASE: nanoseconds_constant{{$}}
# CHECK:       arith.constant 2.000000e+00 : f64

# CHECK-LABEL: // CASE: nanoseconds_max_cycles{{$}}
# CHECK:       classical.wait
# CHECK:       pulse.max_cycles = 8000
