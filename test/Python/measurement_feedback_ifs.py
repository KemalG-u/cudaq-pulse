# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Measurement-conditioned feedback: the traced op kinds (one a line) and the
# compiled module of kernels with a measured if. The kernels and helpers are
# those of the pytest. Replaces, from tests/kernel/test_measurement_feedback.py:
#   test_active_reset_retains_the_conditional
#   test_negation_swaps_the_arms
#   test_compiled_feedback_verifies
#   test_feedback_inside_a_retained_loop
#   test_a_return_after_a_measured_if_else_is_the_statement_after_the_if
#   test_an_op_reads_zeros_of_two_signs_as_one_zero
#   test_an_op_reads_one_zero_while_the_call_returns_the_chosen_sign
#   test_an_if_is_answered_when_nothing_is_kept_for_its_function
#   test_lines_held_in_a_list_cross_a_branch_in_a_loop
#   test_a_loop_that_stops_rolling_inside_an_arm_traces_as_unrolled
#   test_a_call_in_an_arm_that_advances_an_iterator_unrolls_the_loop_around_it

import sys
from pathlib import Path

import cudaq_pulse as pulse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q  # noqa: E402
from tests._ir import python_ir  # noqa: E402
from tests.kernel.ir_corpus import active_reset, feedback_in_loop, negated_feedback  # noqa: E402
from tests.kernel.test_measurement_feedback import (  # noqa: E402
    _ARMS,
    _OP_READS_A_CHOSEN_ZERO,
    _compile,
    _held_kernel,
    _measured,
    _op_kernel,
    _swap_in_loop,
    _swap_in_loop_in_if,
    _swap_list_in_loop_in_if,
)


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


def kinds_case(name, kinds):
    """The op kinds one a line, then an end line."""
    case(name, "\n".join(kinds))
    print(f"// END: {name}")


# Active reset: from the first scf.if to the end, exactly these ops.
kinds = [op.kind for op in python_ir(active_reset, Q[0]).ops]
kinds_case("active_reset", kinds[kinds.index("scf.if") :])

# CHECK-LABEL: // CASE: active_reset{{$}}
# CHECK-NEXT:  {{^}}scf.if{{$}}
# CHECK-NEXT:  {{^}}pulse.drive{{$}}
# CHECK-NEXT:  {{^}}scf.yield{{$}}
# CHECK-NEXT:  {{^}}scf.else{{$}}
# CHECK-NEXT:  {{^}}scf.yield{{$}}
# CHECK-NEXT:  {{^}}scf.if_end{{$}}
# CHECK-NEXT:  {{^}}pulse.wait{{$}}
# CHECK-NEXT:  {{^}}// END: active_reset{{$}}

# Negation swaps the arms: the then arm and the else arm.
kinds = [op.kind for op in python_ir(negated_feedback, Q[0], Q[1]).ops]
then_arm = kinds[kinds.index("scf.if") + 1 : kinds.index("scf.else")]
else_arm = kinds[kinds.index("scf.else") + 1 : kinds.index("scf.if_end")]
kinds_case("negated_then", then_arm)
kinds_case("negated_then_not", then_arm)
kinds_case("negated_else", else_arm)

# CHECK-LABEL: // CASE: negated_then{{$}}
# CHECK:       {{^}}pulse.wait{{$}}
# CHECK-LABEL: // CASE: negated_then_not{{$}}
# CHECK-NOT:   {{^}}pulse.drive{{$}}
# CHECK-LABEL: // CASE: negated_else{{$}}
# CHECK-DAG:   {{^}}pulse.drive{{$}}
# CHECK-DAG:   {{^}}pulse.shift_phase{{$}}

# Compiled feedback holds the test of the measured bit.
for kernel, n in ((active_reset, 1), (negated_feedback, 2), (feedback_in_loop, 1)):
    case(f"is_set_{kernel.__name__}", _compile(kernel, n).mlir())

# CHECK-LABEL: // CASE: is_set_active_reset{{$}}
# CHECK:       pulse.is_set
# CHECK-LABEL: // CASE: is_set_negated_feedback{{$}}
# CHECK:       pulse.is_set
# CHECK-LABEL: // CASE: is_set_feedback_in_loop{{$}}
# CHECK:       pulse.is_set

# Feedback inside a retained loop: one loop and one if, traced and compiled.
kinds = [op.kind for op in python_ir(feedback_in_loop, Q[0]).ops]
kinds_case("in_loop_for", kinds)
kinds_case("in_loop_if", kinds)
case("in_loop_compiled", _compile(feedback_in_loop, schedule="asap").mlir())

# CHECK-LABEL: // CASE: in_loop_for{{$}}
# CHECK-COUNT-1: {{^}}scf.for{{$}}
# CHECK-NOT:     {{^}}scf.for{{$}}
# CHECK-LABEL: // CASE: in_loop_if{{$}}
# CHECK-COUNT-1: {{^}}scf.if{{$}}
# CHECK-NOT:     {{^}}scf.if{{$}}
# CHECK-LABEL: // CASE: in_loop_compiled{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for

# A return after a measured if/else: one if, compiled and traced.
RETURNED = ["m", "m2", "7", "m, m2, 1", "[m2, m]", "(m, (m2, 'a'))"]
for index, returned in enumerate(RETURNED):
    kernel = _measured(_ARMS + f"    return {returned}\n")
    case(f"return_{index}_compiled", _compile(kernel).mlir())
    kinds_case(f"return_{index}_traced", [op.kind for op in python_ir(kernel, Q[0]).ops])

# CHECK-LABEL: // CASE: return_0_compiled{{$}}
# CHECK-COUNT-1: scf.if
# CHECK-NOT:     scf.if
# CHECK-LABEL: // CASE: return_0_traced{{$}}
# CHECK-COUNT-1: {{^}}scf.if{{$}}
# CHECK-NOT:     {{^}}scf.if{{$}}
# CHECK-LABEL: // CASE: return_1_compiled{{$}}
# CHECK-COUNT-1: scf.if
# CHECK-NOT:     scf.if
# CHECK-LABEL: // CASE: return_1_traced{{$}}
# CHECK-COUNT-1: {{^}}scf.if{{$}}
# CHECK-NOT:     {{^}}scf.if{{$}}
# CHECK-LABEL: // CASE: return_2_compiled{{$}}
# CHECK-COUNT-1: scf.if
# CHECK-NOT:     scf.if
# CHECK-LABEL: // CASE: return_2_traced{{$}}
# CHECK-COUNT-1: {{^}}scf.if{{$}}
# CHECK-NOT:     {{^}}scf.if{{$}}
# CHECK-LABEL: // CASE: return_3_compiled{{$}}
# CHECK-COUNT-1: scf.if
# CHECK-NOT:     scf.if
# CHECK-LABEL: // CASE: return_3_traced{{$}}
# CHECK-COUNT-1: {{^}}scf.if{{$}}
# CHECK-NOT:     {{^}}scf.if{{$}}
# CHECK-LABEL: // CASE: return_4_compiled{{$}}
# CHECK-COUNT-1: scf.if
# CHECK-NOT:     scf.if
# CHECK-LABEL: // CASE: return_4_traced{{$}}
# CHECK-COUNT-1: {{^}}scf.if{{$}}
# CHECK-NOT:     {{^}}scf.if{{$}}
# CHECK-LABEL: // CASE: return_5_compiled{{$}}
# CHECK-COUNT-1: scf.if
# CHECK-NOT:     scf.if
# CHECK-LABEL: // CASE: return_5_traced{{$}}
# CHECK-COUNT-1: {{^}}scf.if{{$}}
# CHECK-NOT:     {{^}}scf.if{{$}}

# An op that reads a zero of either sign the measurement chose: no branch,
# no select (by sorted name: after a loop, arithmetic, drive, in a loop).
for index, name in enumerate(sorted(_OP_READS_A_CHOSEN_ZERO)):
    signed = _compile(_op_kernel(_OP_READS_A_CHOSEN_ZERO[name], "-0.0"))
    case(f"zero_{index}", signed.mlir())

# CHECK-LABEL: // CASE: zero_0{{$}}
# CHECK-NOT:   scf.if
# CHECK-NOT:   select
# CHECK-LABEL: // CASE: zero_1{{$}}
# CHECK-NOT:   scf.if
# CHECK-NOT:   select
# CHECK-LABEL: // CASE: zero_2{{$}}
# CHECK-NOT:   scf.if
# CHECK-NOT:   select
# CHECK-LABEL: // CASE: zero_3{{$}}
# CHECK-NOT:   scf.if
# CHECK-NOT:   select

# The op reads one zero while the call returns the chosen sign.
body = _OP_READS_A_CHOSEN_ZERO["drive"].format(zero="-0.0") + "    return v\n"
scope = dict(vars(pulse.ops))
exec(
    compile(
        "def k(q):\n    d = get_drive_line(q)\n    r = get_readout_line(q)\n" + body,
        "<k>",
        "exec",
    ),
    scope,
)
case("zero_returned", _compile(pulse.kernel(scope["k"])).mlir())

# CHECK-LABEL: // CASE: zero_returned{{$}}
# CHECK-NOT:   scf.if


# An if is answered when nothing is kept for its function.
from cudaq_pulse.kernel import _bytecode_normalize as bc  # noqa: E402


class Forgetful(dict):
    def __setitem__(self, key, value):
        pass


kept = bc._POSTDOMS
bc._POSTDOMS = Forgetful()
try:
    case("forgetful", _compile(_measured(_ARMS)).mlir())
finally:
    bc._POSTDOMS = kept

# CHECK-LABEL: // CASE: forgetful{{$}}
# CHECK-COUNT-1: scf.if
# CHECK-NOT:     scf.if

# Lines held in a list cross a branch in a loop: kept as a loop only at 0.
LOOP = (
    "    for _ in range(3):\n"
    "        m = readout(r, square(100, 0.05))\n"
    "        sync(d0, d1, r)\n"
    "        if m:\n"
    "            drive({0}, square(20, 0.1))\n"
    "        else:\n"
    "            drive({1}, square(30, 0.1))\n"
    "    drive({0}, square(8, 0.1))\n"
)
for unroll_threshold in (64, 0):
    held = _held_kernel("    lines = [d0, d1]\n", LOOP.format("lines[0]", "lines[1]"), "loop")
    compiled = _compile(held, 2, schedule="asap", unroll_threshold=unroll_threshold)
    case(f"held_{unroll_threshold}", compiled.mlir())

# CHECK-LABEL: // CASE: held_64{{$}}
# CHECK-NOT:     scf.for
# CHECK-LABEL: // CASE: held_0{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for

# A loop that stops rolling inside an arm is unrolled.
for kernel, n in ((_swap_in_loop, 2), (_swap_in_loop_in_if, 2), (_swap_list_in_loop_in_if, 3)):
    case(f"stops{kernel.__name__}", _compile(kernel, n, schedule="asap").mlir())

# CHECK-LABEL: // CASE: stops_swap_in_loop{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: stops_swap_in_loop_in_if{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: stops_swap_list_in_loop_in_if{{$}}
# CHECK-NOT:   scf.for


# A call in an arm that advances an iterator unrolls the loop around it.
@pulse.kernel
def sweep(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    amps = iter([0.25, 0.5, 0.75])
    for _ in range(3):
        m = readout(r, square(40, 0.05))
        sync(d, r)
        if m:
            drive(d, square(16, next(amps)))


case("sweep", _compile(sweep, schedule="asap", unroll_threshold=0).mlir())

# CHECK-LABEL: // CASE: sweep{{$}}
# CHECK-NOT:   scf.for
