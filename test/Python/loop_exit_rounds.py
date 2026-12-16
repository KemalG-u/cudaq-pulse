# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Loops left at a break, read on the op kinds the frontend traces (the
# Python-object IR), one kind a line; a loop's line also shows its `ub`.
# Replaces, from tests/kernel/test_loop_exit.py:
#   test_a_name_bound_after_the_break_enters_the_op_as_it_entered_the_round
#   test_a_break_on_a_value_known_while_tracing_is_python_as_before
#   test_host_code_before_the_loop_runs_once
#   test_the_round_of_a_reset_last_in_its_round_is_the_reset_s
#   test_a_loop_under_the_unroll_threshold_is_refused_by_name

import cudaq_pulse as pulse
from cudaq_pulse.kernel.bytecode_bridge import compile_kernel_bytecode
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, square, sync

QS = pulse.quantum_system("transmon_surface17")
Q0 = QS.qudits[0]


def python_ir(kernel, *args, unroll_threshold=None):
    if unroll_threshold is None:
        unroll_threshold = kernel.unroll_threshold
    return compile_kernel_bytecode(kernel.__wrapped__, unroll_threshold=unroll_threshold)(*args)


def rolled(budget: int) -> int | None:
    return 0 if budget < 16 else None


def ops_of(ir) -> list:
    """The ops without the loops of no iterations the in-memory program holds
    (kernel/_loop_entries.py): they are not loops of the kernel."""
    kept, skipping = [], 0
    for op in ir.ops:
        if skipping:
            skipping += (op.kind == "scf.for") - (op.kind == "scf.for_end")
        elif op.kind == "scf.for" and op.attrs.get("ub") == 0:
            skipping = 1
        else:
            kept.append(op)
    return kept


def case(name, ir):
    print(f"// CASE: {name}")
    for op in ops_of(ir):
        print(f"{op.kind} ub={op.attrs.get('ub')}" if op.kind == "scf.for" else op.kind)
    print(f"// END: {name}")


# ── A name bound after the break ──


@pulse.kernel
def bound_after_the_break(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    for _ in range(tries):
        m = readout(r, square(64, 0.05))
        sync(d, r)
        if m:
            break
        again = readout(r, square(64, 0.05))  # noqa: F841
        sync(d, r)
    if m:
        drive(d, square(16, 0.1))


case("bound_after_the_break", python_ir(bound_after_the_break, Q0, 4))

# The first if comes after the first loop end.
# CHECK-LABEL: // CASE: bound_after_the_break{{$}}
# CHECK-NOT:   {{^}}scf.if{{$}}
# CHECK:       {{^}}scf.for_end{{$}}
# CHECK:       {{^}}scf.if{{$}}
# CHECK:       // END: bound_after_the_break{{$}}


# ── A break on a value known while tracing ──


@pulse.kernel
def left_on_a_python_value(qudit, tries: int):
    d = get_drive_line(qudit)
    for i in range(tries):
        if i == 3:
            break
        drive(d, square(16, 0.1))


ir = python_ir(left_on_a_python_value, Q0, 16)
case("python_value", ir)
case("python_value_not", ir)

# CHECK-LABEL: // CASE: python_value{{$}}
# CHECK-COUNT-3: {{^}}pulse.drive{{$}}
# CHECK-NOT:   {{^}}pulse.drive{{$}}
# CHECK:       // END: python_value{{$}}
# CHECK-LABEL: // CASE: python_value_not{{$}}
# CHECK-NOT:   {{^}}pulse.leave_if{{$}}
# CHECK:       // END: python_value_not{{$}}


# ── Host code before the loop runs once ──

_ONCE = """\
{before}
for _ in range(tries):
    m = readout(r, square(64, 0.05))
    sync(d, r)
    if not m:
        {leave}
    drive(d, square(16, 0.1))
    sync(d, r)"""


def _once(before: str, leave: str, scope: dict):
    source = (
        "def k(qudit, tries: int):\n"
        "    d = get_drive_line(qudit)\n"
        "    r = get_readout_line(qudit)\n"
        + "".join(f"    {line}\n" for line in _ONCE.format(before=before, leave=leave).splitlines())
    )
    scope = dict(vars(pulse)) | scope
    exec(compile(source, "<once>", "exec"), scope)
    return pulse.kernel(scope["k"])


for leave in ("break", "continue"):
    for budget in (1, 2, 16):
        amps = iter([0.11, 0.22, 0.33, 0.44])

        def host() -> int:
            return 8

        kernel = _once(
            "drive(d, square(40, next(AMPS)))\nwait(d, host())", leave, {"AMPS": amps, "host": host}
        )
        case(
            f"host_code {leave} {budget}",
            python_ir(kernel, Q0, budget, unroll_threshold=rolled(budget)),
        )

# A break leaves at the op; a continue does not.
# CHECK-LABEL: // CASE: host_code break 1{{$}}
# CHECK:       {{^}}pulse.leave_if{{$}}
# CHECK-LABEL: // CASE: host_code break 2{{$}}
# CHECK:       {{^}}pulse.leave_if{{$}}
# CHECK-LABEL: // CASE: host_code break 16{{$}}
# CHECK:       {{^}}pulse.leave_if{{$}}
# CHECK-LABEL: // CASE: host_code continue 1{{$}}
# CHECK-NOT:   {{^}}pulse.leave_if{{$}}
# CHECK:       // END: host_code continue 1{{$}}
# CHECK-LABEL: // CASE: host_code continue 2{{$}}
# CHECK-NOT:   {{^}}pulse.leave_if{{$}}
# CHECK:       // END: host_code continue 2{{$}}
# CHECK-LABEL: // CASE: host_code continue 16{{$}}
# CHECK-NOT:   {{^}}pulse.leave_if{{$}}
# CHECK:       // END: host_code continue 16{{$}}


# ── A reset last in the round of a loop around ──

_RESET = """\
for _ in range(tries):
    m = readout(r, ro)
    sync(d, r)
    if not m:
        break
    drive(d, flip)
    sync(d, r)"""


def _indented(text: str) -> str:
    return "".join(f"    {line}\n" for line in text.splitlines())


_RESET_LAST_IN_THE_ROUND = (
    "for _ in range(rounds):\n    drive(d, flip)\n    sync(d, r)\n" + _indented(_RESET)
)


def _shape(body: str):
    source = (
        "def k(qudit, rounds: int, tries: int):\n"
        "    d = get_drive_line(qudit)\n"
        "    r = get_readout_line(qudit)\n"
        "    flip = square(16, 0.1)\n"
        "    ro = square(64, 0.05)\n" + _indented(body)
    )
    scope = dict(vars(pulse))
    exec(compile(source, "<shape>", "exec"), scope)
    return pulse.kernel(scope["k"])


case("reset_last", python_ir(_shape(_RESET_LAST_IN_THE_ROUND), Q0, 100, 16))

# Two loops, the outer of 100 rounds, the inner of 16; the first leave_if
# is in the inner one; the outer round ends with its yield right after it.
# CHECK-LABEL: // CASE: reset_last{{$}}
# CHECK-NOT:   {{^}}scf.for{{ }}
# CHECK-NOT:   {{^}}scf.for_end{{$}}
# CHECK-NOT:   {{^}}pulse.leave_if{{$}}
# CHECK:       {{^}}scf.for ub=100{{$}}
# CHECK-NOT:   {{^}}scf.for{{ }}
# CHECK-NOT:   {{^}}scf.for_end{{$}}
# CHECK-NOT:   {{^}}pulse.leave_if{{$}}
# CHECK:       {{^}}scf.for ub=16{{$}}
# CHECK-NOT:   {{^}}scf.for{{ }}
# CHECK-NOT:   {{^}}scf.for_end{{$}}
# CHECK:       {{^}}pulse.leave_if{{$}}
# CHECK-NOT:   {{^}}scf.for{{ }}
# CHECK:       {{^}}scf.for_end{{$}}
# CHECK-NEXT:  {{^}}scf.yield{{$}}
# CHECK-NEXT:  {{^}}scf.for_end{{$}}
# CHECK-NOT:   {{^}}scf.for{{ }}
# CHECK:       // END: reset_last{{$}}


# ── A loop under the unroll threshold, kept ──


@pulse.kernel
def one_call_a_round(qudit, tries: int):
    r = get_readout_line(qudit)
    pulse_ = square(64, 0.05)
    for _ in range(tries):
        m = readout(r, pulse_)
        if not m:
            break


case("over_threshold 9", python_ir(one_call_a_round, Q0, 9))
for budget in (1, 2, 8):
    case(f"threshold_0 {budget}", python_ir(one_call_a_round, Q0, budget, unroll_threshold=0))

# One leave_if each.
# CHECK-LABEL: // CASE: over_threshold 9{{$}}
# CHECK:       {{^}}pulse.leave_if{{$}}
# CHECK-NOT:   {{^}}pulse.leave_if{{$}}
# CHECK:       // END: over_threshold 9{{$}}
# CHECK-LABEL: // CASE: threshold_0 1{{$}}
# CHECK:       {{^}}pulse.leave_if{{$}}
# CHECK-NOT:   {{^}}pulse.leave_if{{$}}
# CHECK:       // END: threshold_0 1{{$}}
# CHECK-LABEL: // CASE: threshold_0 2{{$}}
# CHECK:       {{^}}pulse.leave_if{{$}}
# CHECK-NOT:   {{^}}pulse.leave_if{{$}}
# CHECK:       // END: threshold_0 2{{$}}
# CHECK-LABEL: // CASE: threshold_0 8{{$}}
# CHECK:       {{^}}pulse.leave_if{{$}}
# CHECK-NOT:   {{^}}pulse.leave_if{{$}}
# CHECK:       // END: threshold_0 8{{$}}
