# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Loops traced with every loop that can stay rolled kept rolled: the kinds
# of the traced ops, one a line. Replaces, from
# tests/kernel/test_host_helpers.py:
#   test_the_helper_of_the_user_guide_keeps_the_loop_rolled
#   test_a_loop_without_a_python_helper_is_never_checked

import math
import random
import sys
from pathlib import Path

import numpy as np
from cudaq_pulse.kernel import _host_helpers
from cudaq_pulse.kernel.bytecode_bridge import compile_kernel_bytecode
from cudaq_pulse.ops import drive, get_drive_line, square

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q  # noqa: E402


class _Counter:
    def __init__(self):
        self.n = 0

    def bump(self):
        self.n += 1
        return self.n / 4


COUNTER = _Counter()
LEVELS = {"low": 0.1, "high": 0.3}


def _amplitude(name, scale=1.0):
    return LEVELS[name] * scale * math.cos(0.0)


def case(name, ir):
    print(f"// CASE: {name}")
    for op in ir.ops:
        print(op.kind)


# test_the_helper_of_the_user_guide_keeps_the_loop_rolled
def user_guide(q0):
    d0 = get_drive_line(q0)
    for _ in range(1000):
        drive(d0, square(16, _amplitude("low")))


case("user_guide", compile_kernel_bytecode(user_guide, unroll_threshold=0)(Q[0]))
# CHECK-LABEL: // CASE: user_guide{{$}}
# CHECK:       {{^}}pulse.drive{{$}}
# CHECK-NOT:   {{^}}pulse.drive{{$}}


# test_a_loop_without_a_python_helper_is_never_checked: no helper of these
# loops is asked whether it changes nothing.
def never(fn, args, kwargs):
    raise AssertionError(f"checked {fn!r}")


_host_helpers.changes_nothing = never


def without_a_helper():
    values = iter(range(64))

    def pulse_helper(line, amplitude):
        drive(line, square(16, amplitude))

    def loop_test(q0):
        d0 = get_drive_line(q0)
        made = []
        for _ in range(3):
            made.append(len(made))
            pulse_helper(d0, 0.25)
            drive(d0, square(16, math.cos(0.0) * float(np.sqrt(0.25)) * abs(-0.5)))
        for _ in range(3):
            drive(d0, square(16, (next(values) + 1) / 4))
        for _ in range(3):
            drive(d0, square(16, COUNTER.bump() * 0 + 0.5))
        for _ in range(3):
            drive(d0, square(16, random.random()))

    return loop_test


case("without_a_helper", compile_kernel_bytecode(without_a_helper(), unroll_threshold=0)(Q[0]))
# CHECK-LABEL: // CASE: without_a_helper{{$}}
# CHECK-COUNT-5: {{^}}pulse.drive{{$}}
