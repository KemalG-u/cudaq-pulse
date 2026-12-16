# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# for loops over Python iterables inside a range loop: the compiled module
# (as the pytest's _text gives it) or the traced op kinds, one a line.
# Replaces, from tests/kernel/test_iteration.py:
#   test_nested_inside_a_retained_range_loop
#   test_an_inner_loop_reusing_an_earlier_loops_variable_stays_rolled
#   test_an_inner_loop_rebinding_a_qudits_name_to_lines_stays_rolled
#   test_a_body_reading_a_name_before_rebinding_it_is_unrolled
#   test_range_loops_are_still_retained

import sys
from pathlib import Path

import cudaq_pulse as pulse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q  # noqa: E402
from tests._ir import python_ir  # noqa: E402
from tests.kernel.test_iteration import AMPS, DURS, _text  # noqa: E402


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


def kinds(kernel, *args):
    return "\n".join(op.kind for op in python_ir(kernel, *args).ops)


@pulse.kernel
def nested(q):
    d = get_drive_line(q)
    for _ in range(64):
        for a in AMPS:
            drive(d, square(16, a))


case("nested", _text(nested))

# CHECK-LABEL: // CASE: nested{{$}}
# CHECK:       scf.for


@pulse.kernel
def reused(q):
    d = get_drive_line(q)
    for i in range(3):
        drive(d, square(DURS[i], 0.1))
    for _ in range(64):
        for i in range(2):
            drive(d, square(DURS[i], 0.2))


case("reused_variable", _text(reused))

# CHECK-LABEL: // CASE: reused_variable{{$}}
# CHECK:       scf.for


@pulse.kernel
def reused_name(qs):
    drives = [get_drive_line(q) for q in qs]
    for q in qs:
        drive(get_drive_line(q), square(16, 0.1))
    for _ in range(64):
        for q in drives:
            drive(q, square(16, 0.2))


case("reused_name", _text(reused_name, qudit_count=2))

# CHECK-LABEL: // CASE: reused_name{{$}}
# CHECK:       scf.for


@pulse.kernel
def carries(q):
    d = get_drive_line(q)
    width = 16
    for _ in range(64):
        drive(d, square(width, 0.2))
        width = 32


case("carries_for", kinds(carries, Q[0]))
case("carries_drives", kinds(carries, Q[0]))

# CHECK-LABEL:    // CASE: carries_for{{$}}
# CHECK-NOT:      {{^}}scf.for{{$}}
# CHECK-LABEL:    // CASE: carries_drives{{$}}
# CHECK-COUNT-64: {{^}}pulse.drive{{$}}
# CHECK-NOT:      {{^}}pulse.drive{{$}}


@pulse.kernel
def rolled(q):
    d = get_drive_line(q)
    for _ in range(512):
        drive(d, square(16, 0.1))


case("rolled", kinds(rolled, Q[0]))

# CHECK-LABEL:   // CASE: rolled{{$}}
# CHECK-COUNT-1: {{^}}scf.for{{$}}
# CHECK-NOT:     {{^}}scf.for{{$}}
