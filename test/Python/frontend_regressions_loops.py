# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Kernel-frontend regressions: a user function named like an op is run as
# Python, and two names of one result in a kept loop. Replaces, from
# tests/kernel/test_frontend_regressions.py:
#   test_user_function_named_like_an_op_is_evaluated_as_python
#   test_a_second_name_of_a_result_keeps_its_value_in_a_kept_loop
#   test_two_names_of_a_result_rebound_apart_are_carried_apart

import sys
from pathlib import Path

import cudaq_pulse as pulse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q  # noqa: E402
from tests._ir import python_ir  # noqa: E402


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# test_user_function_named_like_an_op_is_evaluated_as_python: the kinds of
# the traced ops, one a line.
def named_like_an_op():
    def gaussian(duration, amplitude, sigma):
        return pulse.ops.square(duration, amplitude)

    @pulse.kernel
    def k(q0):
        d0 = get_drive_line(q0)
        drive(d0, gaussian(10, 0.2, 3.0))

    return k


kinds = "\n".join(op.kind for op in python_ir(named_like_an_op(), Q[0]).ops)
case("named_like_square", kinds)
case("named_like_no_gaussian", kinds)
# CHECK-LABEL: // CASE: named_like_square{{$}}
# CHECK:       {{^}}pulse.square{{$}}
# CHECK-LABEL: // CASE: named_like_no_gaussian{{$}}
# CHECK-NOT:   {{^}}pulse.gaussian{{$}}


def kept_loop(name, kernel):
    """The module of *kernel* compiled for one qudit, then its kept loop:
    the text from scf.for to the first line that is "    }"."""
    text = pulse.compile(kernel).lower(Q[0]).mlir()
    case(f"{name}_module", text)
    loop = text[text.index("scf.for") :]
    return loop[: loop.index("\n    }")]


# test_a_second_name_of_a_result_keeps_its_value_in_a_kept_loop: every
# round tests the result from before the loop, as Python does, and not the
# result the loop carries for m0.
@pulse.kernel
def k(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m0 = readout(r, square(200, 0.0501))
    sync(d, r)
    a = m0
    for _ in range(3):
        if a:
            drive(d, square(40, 0.11))
        sync(d, r)
        m0 = readout(r, square(200, 0.0509))
        sync(d, r)


loop = kept_loop("second_name", k)
case("second_name_loop", loop)
case("second_name_loop_not", loop)
# CHECK-LABEL: // CASE: second_name_module{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: second_name_loop{{$}}
# CHECK:       pulse.is_set %result :
# CHECK-LABEL: // CASE: second_name_loop_not{{$}}
# CHECK-NOT:   pulse.is_set %arg


# test_two_names_of_a_result_rebound_apart_are_carried_apart: two results
# enter the loop, both as the result before it (the loop's first line).
@pulse.kernel
def k(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m2 = readout(r, square(200, 0.0501))
    sync(d, r)
    m1 = m2
    for _ in range(2):
        drive(d, square(40, 0.11))
        sync(d, r)
        m1 = readout(r, square(200, 0.0502))
        m2 = readout(r, square(200, 0.0503))
        sync(d, r)
    if m1:
        drive(d, square(40, 0.12))
    if m2:
        drive(d, square(40, 0.13))


head = kept_loop("rebound_apart", k).splitlines()[0]
case("rebound_apart_results", head)
case("rebound_apart_types", head)
# CHECK-LABEL: // CASE: rebound_apart_module{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rebound_apart_results{{$}}
# CHECK-COUNT-2: {{= %result[,)]}}
# CHECK-NOT:   {{= %result[,)]}}
# CHECK-LABEL: // CASE: rebound_apart_types{{$}}
# CHECK-COUNT-2: !pulse.measurement
# CHECK-NOT:   !pulse.measurement
