# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s > %t
# RUN: FileCheck %s < %t
# RUN: FileCheck %s --check-prefix=FOR < %t
# RUN: FileCheck %s --check-prefix=LEAVE < %t
# RUN: FileCheck %s --check-prefix=IF < %t

# A loop that is left while the program runs (`break` in one arm of an `if`
# on a value known only then), read on the ops the frontend traces (the
# Python-object IR, each value by its id) and on the module the packed
# program builds. Replaces these pytests of tests/kernel/test_loop_exit.py:
# test_reset_leaves_in_the_middle_of_the_round_when_the_readout_is_zero,
# test_a_return_that_is_the_same_instructions_leaves_the_loop_too,
# test_the_break_may_be_the_first_statement_of_the_round,
# test_the_other_arm_may_be_a_continue, test_a_loop_that_is_left_inside_a_kept_loop,
# test_a_continue_keeps_its_if, test_a_helper_kernel_with_such_a_loop_is_traced_once,
# test_a_break_on_a_python_value_traces_as_before,
# test_a_kernel_that_calls_itself_in_the_round_of_its_left_loop,
# test_a_helper_with_such_a_loop_is_read_as_before,
# test_a_classical_function_with_such_a_loop_is_read_as_before,
# test_arms_that_meet_at_a_return_are_found_as_before.
#
# The FOR, LEAVE and IF prefixes count `scf.for`, `pulse.leave_if` and
# `scf.if` between a section's CASE and END lines.

import cudaq_pulse as pulse
from cudaq_pulse._native import MLIRPipeline, PulseModuleBuilder
from cudaq_pulse.classical import Link
from cudaq_pulse.kernel.bytecode_bridge import _trace_kernel_with_builder, compile_kernel_bytecode
from cudaq_pulse.kernel.packed_ir_builder import PackedIRBuilder
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, square, sync, wait

QS = pulse.quantum_system("transmon_surface17")
Q0 = QS.qudits[0]
CS = pulse.ControlSystem(links={"controller": Link(fixed_ns=4, feedback_ns=8, slots=4)})


def python_ir(kernel, *args, unroll_threshold=None):
    """The kernel traced with *unroll_threshold*, by default its own."""
    if unroll_threshold is None:
        unroll_threshold = kernel.unroll_threshold
    return compile_kernel_bytecode(kernel.__wrapped__, unroll_threshold=unroll_threshold)(*args)


def module_text(kernel, *args, unroll_threshold=None) -> str:
    """The module *kernel* traces to, before any pass: what ``compile``
    builds from the packed program, verified by parsing it."""
    fn = kernel.__wrapped__
    builder = PackedIRBuilder(name=fn.__name__, clock_ghz=QS.clock_ghz)
    if unroll_threshold is not None:
        builder.unroll_threshold = unroll_threshold
    builder.line_tones = QS._line_tones
    builder.machine = CS._machine
    builder.keeps_left_loops = True
    _trace_kernel_with_builder(fn, builder, args)
    _, freq, readout_freqs = QS._frequency_tables(builder.qudit_count)
    module = PulseModuleBuilder().build_from_packed(
        builder.get_buffer(),
        QS.clock_ghz,
        builder.qudit_count,
        freq,
        name=fn.__name__,
        readout_freqs=readout_freqs,
    )
    text = module.print()
    MLIRPipeline().parse_to_module(text)
    return text


def rolled(budget: int) -> int | None:
    """Threshold 0 (every loop kept) for a loop short enough to be written out."""
    return 0 if budget < 16 else None


def ops_of(ir) -> list:
    """The ops of a traced kernel, without the loops of no iterations the
    in-memory program holds for a result a round rebinds and that is held
    elsewhere too (kernel/_loop_entries.py): they are not loops of the kernel."""
    kept, skipping = [], 0
    for op in ir.ops:
        if skipping:
            skipping += (op.kind == "scf.for") - (op.kind == "scf.for_end")
        elif op.kind == "scf.for" and op.attrs.get("ub") == 0:
            skipping = 1
        else:
            kept.append(op)
    return kept


def kinds(ir) -> list[str]:
    return [op.kind for op in ops_of(ir)]


def dump(ir) -> None:
    """One line per op: `%id:type, ... = kind(%id, ...) {attrs}`."""
    for op in ops_of(ir):
        res = ", ".join(f"%{r.vid}:{r.vtype}" for r in op.results)
        opr = ", ".join(f"%{o.vid}" for o in op.operands)
        attrs = ", ".join(f"{k}: {op.attrs[k]!r}" for k in sorted(op.attrs))
        print(f"{res} = {op.kind}({opr}) {{{attrs}}}".lstrip())


def case(name: str) -> None:
    print(f"// CASE: {name}")


def end(name: str) -> None:
    print(f"// END: {name}")


# ── The reset: left in the middle of the round when the readout is zero ──


@pulse.kernel
def reset(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    for _ in range(tries):
        m = readout(r, square(64, 0.05))
        sync(d, r)
        if not m:
            break
        drive(d, square(16, 0.1))
        sync(d, r)
    wait(d, 8)


for budget in (1, 2, 16, 1024):
    name = f"reset budget={budget}"
    case(name)
    dump(python_ir(reset, Q0, budget, unroll_threshold=rolled(budget)))
    end(name)

# `if not m: break`: left when the measurement does not hold. The op takes
# the flag, then each value the loop carries as it is at the break: the lines
# after the sync, the readout's tone and result, the drive's tone as it
# entered the round. What follows the loop takes the loop's results.
#
# CHECK-LABEL: // CASE: reset budget=1{{$}}
# CHECK-NOT:   = scf.if(
# CHECK:       = scf.for() {lb: 0, step: 1, ub: 1, var: '_'}
# CHECK-NEXT:  = pulse.square(
# CHECK-NEXT:  %{{[0-9]+}}:readout_line, [[RT:%[0-9]+]]:tone, [[M:%[0-9]+]]:measurement = pulse.readout(
# CHECK-NEXT:  [[D:%[0-9]+]]:drive_line, [[R:%[0-9]+]]:readout_line = pulse.sync(
# CHECK-NEXT:  = pulse.leave_if([[M]], [[D]], [[DT:%-?[0-9]+]], [[M]], [[R]], [[RT]]) {negated: True}
# CHECK-NEXT:  = pulse.square(
# CHECK-NEXT:  = pulse.drive([[D]],
# CHECK-NEXT:  = pulse.sync(
# CHECK-NEXT:  = scf.yield(
# CHECK-NEXT:  [[DOUTV:%[0-9]+]]:drive_line, {{.*}} = scf.for_end(%{{-?[0-9]+}}, [[DT]], %{{-?[0-9]+}}, %{{-?[0-9]+}}, %{{-?[0-9]+}}) {iter_args: ['d', 'd.tone', 'm', 'r', 'r.tone']}
# CHECK-NEXT:  = pulse.wait([[DOUTV]])
# CHECK-NOT:   {{= scf.for\(|= scf.if\(}}
# CHECK:       // END: reset budget=1{{$}}

# CHECK-LABEL: // CASE: reset budget=2{{$}}
# CHECK-NOT:   = scf.if(
# CHECK:       = scf.for() {lb: 0, step: 1, ub: 2, var: '_'}
# CHECK-NEXT:  = pulse.square(
# CHECK-NEXT:  %{{[0-9]+}}:readout_line, [[RT:%[0-9]+]]:tone, [[M:%[0-9]+]]:measurement = pulse.readout(
# CHECK-NEXT:  [[D:%[0-9]+]]:drive_line, [[R:%[0-9]+]]:readout_line = pulse.sync(
# CHECK-NEXT:  = pulse.leave_if([[M]], [[D]], [[DT:%-?[0-9]+]], [[M]], [[R]], [[RT]]) {negated: True}
# CHECK-NEXT:  = pulse.square(
# CHECK-NEXT:  = pulse.drive([[D]],
# CHECK-NEXT:  = pulse.sync(
# CHECK-NEXT:  = scf.yield(
# CHECK-NEXT:  [[DOUTV:%[0-9]+]]:drive_line, {{.*}} = scf.for_end(%{{-?[0-9]+}}, [[DT]], %{{-?[0-9]+}}, %{{-?[0-9]+}}, %{{-?[0-9]+}}) {iter_args: ['d', 'd.tone', 'm', 'r', 'r.tone']}
# CHECK-NEXT:  = pulse.wait([[DOUTV]])
# CHECK-NOT:   {{= scf.for\(|= scf.if\(}}
# CHECK:       // END: reset budget=2{{$}}

# CHECK-LABEL: // CASE: reset budget=16{{$}}
# CHECK-NOT:   = scf.if(
# CHECK:       = scf.for() {lb: 0, step: 1, ub: 16, var: '_'}
# CHECK-NEXT:  = pulse.square(
# CHECK-NEXT:  %{{[0-9]+}}:readout_line, [[RT:%[0-9]+]]:tone, [[M:%[0-9]+]]:measurement = pulse.readout(
# CHECK-NEXT:  [[D:%[0-9]+]]:drive_line, [[R:%[0-9]+]]:readout_line = pulse.sync(
# CHECK-NEXT:  = pulse.leave_if([[M]], [[D]], [[DT:%-?[0-9]+]], [[M]], [[R]], [[RT]]) {negated: True}
# CHECK-NEXT:  = pulse.square(
# CHECK-NEXT:  = pulse.drive([[D]],
# CHECK-NEXT:  = pulse.sync(
# CHECK-NEXT:  = scf.yield(
# CHECK-NEXT:  [[DOUTV:%[0-9]+]]:drive_line, {{.*}} = scf.for_end(%{{-?[0-9]+}}, [[DT]], %{{-?[0-9]+}}, %{{-?[0-9]+}}, %{{-?[0-9]+}}) {iter_args: ['d', 'd.tone', 'm', 'r', 'r.tone']}
# CHECK-NEXT:  = pulse.wait([[DOUTV]])
# CHECK-NOT:   {{= scf.for\(|= scf.if\(}}
# CHECK:       // END: reset budget=16{{$}}

# CHECK-LABEL: // CASE: reset budget=1024{{$}}
# CHECK-NOT:   = scf.if(
# CHECK:       = scf.for() {lb: 0, step: 1, ub: 1024, var: '_'}
# CHECK-NEXT:  = pulse.square(
# CHECK-NEXT:  %{{[0-9]+}}:readout_line, [[RT:%[0-9]+]]:tone, [[M:%[0-9]+]]:measurement = pulse.readout(
# CHECK-NEXT:  [[D:%[0-9]+]]:drive_line, [[R:%[0-9]+]]:readout_line = pulse.sync(
# CHECK-NEXT:  = pulse.leave_if([[M]], [[D]], [[DT:%-?[0-9]+]], [[M]], [[R]], [[RT]]) {negated: True}
# CHECK-NEXT:  = pulse.square(
# CHECK-NEXT:  = pulse.drive([[D]],
# CHECK-NEXT:  = pulse.sync(
# CHECK-NEXT:  = scf.yield(
# CHECK-NEXT:  [[DOUTV:%[0-9]+]]:drive_line, {{.*}} = scf.for_end(%{{-?[0-9]+}}, [[DT]], %{{-?[0-9]+}}, %{{-?[0-9]+}}, %{{-?[0-9]+}}) {iter_args: ['d', 'd.tone', 'm', 'r', 'r.tone']}
# CHECK-NEXT:  = pulse.wait([[DOUTV]])
# CHECK-NOT:   {{= scf.for\(|= scf.if\(}}
# CHECK:       // END: reset budget=1024{{$}}

# ── `return` and `break` at the loop's end are the same instructions ──


@pulse.kernel
def returns_where_the_loop_ends(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    for _ in range(tries):
        m = readout(r, square(64, 0.05))
        sync(d, r)
        if not m:
            return
        drive(d, square(16, 0.1))
        sync(d, r)


@pulse.kernel
def breaks_where_the_loop_ends(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    for _ in range(tries):
        m = readout(r, square(64, 0.05))
        sync(d, r)
        if not m:
            break
        drive(d, square(16, 0.1))
        sync(d, r)


# Nothing follows the loop: the interpreter's compiler writes `break` and
# `return` there as the same instructions.
name = "a return where the loop ends"
case(name)
returned = python_ir(returns_where_the_loop_ends, Q0, 16)
dump(returned)
print(
    f"same kinds as the break: {kinds(returned) == kinds(python_ir(breaks_where_the_loop_ends, Q0, 16))}"
)
end(name)

# LEAVE-LABEL: // CASE: a return where the loop ends
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a return where the loop ends
# CHECK-LABEL: // CASE: a return where the loop ends
# CHECK:       same kinds as the break: True

# ── The break may be the first statement of the round ──


@pulse.kernel
def break_first(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    m = readout(r, square(64, 0.05))
    for _ in range(tries):
        if m:
            break
        drive(d, square(16, 0.1))
        sync(d, r)
        m = readout(r, square(64, 0.05))
    wait(d, 8)


name = "break first, traced"
case(name)
dump(python_ir(break_first, Q0, 4))
end(name)
name = "break first, module"
case(name)
print(module_text(break_first, Q0, 4))
end(name)

# The op is the first of the round, not negated; nothing ran yet in the
# round, so each value it takes is as the value entered the round.
# CHECK-LABEL: // CASE: break first, traced
# CHECK:       = scf.for(
# CHECK-NEXT:  = pulse.leave_if(%{{-?[0-9]+}}, [[V:.*]]) {negated: False}
# CHECK-NOT:   {{scf\.for[ (]}}
# CHECK:       = scf.for_end([[V]]) {iter_args:
# CHECK-NOT:   {{scf\.for[ (]}}
# CHECK:       // END: break first, traced
# LEAVE-LABEL: // CASE: break first, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: break first, module

# ── The other arm may be a continue ──


@pulse.kernel
def break_or_continue(qudit, tries: int):
    r = get_readout_line(qudit)
    for _ in range(tries):
        m = readout(r, square(64, 0.05))
        if m:
            break
        else:
            continue


name = "break or continue, traced"
case(name)
dump(python_ir(break_or_continue, Q0, 16))
end(name)
name = "break or continue, module"
case(name)
print(module_text(break_or_continue, Q0, 16))
end(name)

# LEAVE-LABEL: // CASE: break or continue, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: break or continue, traced
# LEAVE-LABEL: // CASE: break or continue, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: break or continue, module

# ── A loop that is left inside a kept loop ──


@pulse.kernel
def inner_loop_is_left(qudit, rounds: int, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    for _ in range(rounds):
        for _ in range(tries):
            m = readout(r, square(64, 0.05))
            sync(d, r)
            if not m:
                break
            drive(d, square(16, 0.1))
            sync(d, r)
        drive(d, square(16, 0.2))
        sync(d, r)


name = "inner loop is left, traced"
case(name)
dump(python_ir(inner_loop_is_left, Q0, 12, 3))
end(name)
name = "inner loop is left, module"
case(name)
print(module_text(inner_loop_is_left, Q0, 12, 3))
end(name)

# Two loops, one op, and the op stands in the inner loop.
# FOR-LABEL: // CASE: inner loop is left, traced
# FOR-COUNT-2: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: inner loop is left, traced
# LEAVE-LABEL: // CASE: inner loop is left, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: inner loop is left, traced
# CHECK-LABEL: // CASE: inner loop is left, traced
# CHECK-NOT:   scf.for_end(
# CHECK:       = pulse.leave_if(
# CHECK:       = scf.for_end(
# FOR-LABEL: // CASE: inner loop is left, module
# FOR-COUNT-2: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: inner loop is left, module
# LEAVE-LABEL: // CASE: inner loop is left, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: inner loop is left, module

# ── A continue keeps its if ──


@pulse.kernel
def goes_on_in_both_arms(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    for _ in range(tries):
        m = readout(r, square(64, 0.05))
        sync(d, r)
        if not m:
            continue
        drive(d, square(16, 0.1))
        sync(d, r)


name = "a continue keeps its if"
case(name)
dump(python_ir(goes_on_in_both_arms, Q0, 16))
end(name)

# IF-LABEL: // CASE: a continue keeps its if
# IF-COUNT-1: {{scf\.if[ (]}}
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: a continue keeps its if
# LEAVE-LABEL: // CASE: a continue keeps its if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a continue keeps its if

# ── A kernel is traced once ──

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


# A helper kernel with such a loop is traced once: the iterator it reads
# before its loop gives the trace its first value and stands at its second
# afterwards.
for budget in (2, 16):
    amps = iter([0.11, 0.22, 0.33])
    inner = _once("drive(d, square(40, next(AMPS)))", "break", {"AMPS": amps})

    @pulse.kernel
    def outer(qudit, tries: int):
        inner(qudit, tries)  # noqa: B023

    name = f"a helper kernel traced once budget={budget}"
    case(name)
    dump(python_ir(outer, Q0, budget, unroll_threshold=rolled(budget)))
    print(f"next amplitude: {next(amps)}")
    end(name)

# CHECK-LABEL: // CASE: a helper kernel traced once budget=2
# CHECK-NOT:   = pulse.square(
# CHECK:       = pulse.square() {amplitude: 0.11, duration: 40}
# CHECK:       next amplitude: 0.22
# LEAVE-LABEL: // CASE: a helper kernel traced once budget=2
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a helper kernel traced once budget=2
# CHECK-LABEL: // CASE: a helper kernel traced once budget=16
# CHECK-NOT:   = pulse.square(
# CHECK:       = pulse.square() {amplitude: 0.11, duration: 40}
# CHECK:       next amplitude: 0.22
# LEAVE-LABEL: // CASE: a helper kernel traced once budget=16
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a helper kernel traced once budget=16

# A break on a Python value: its round does not come to an if on a value
# known only when the program runs, so the loop is written out (or kept) as a
# loop with any other if.
for budget in (2, 16):
    flagged = _once("stop_now = False", "pass\n    if stop_now:\n        break", {})
    plain = _once("stop_now = False", "pass\n    if stop_now:\n        wait(d, 8)", {})
    name = f"a break on a python value budget={budget}"
    case(name)
    print(
        f"same kinds as a wait: {kinds(python_ir(flagged, Q0, budget)) == kinds(python_ir(plain, Q0, budget))}"
    )
    end(name)

# CHECK-LABEL: // CASE: a break on a python value budget=2
# CHECK-NEXT:  same kinds as a wait: True
# CHECK-LABEL: // CASE: a break on a python value budget=16
# CHECK-NEXT:  same kinds as a wait: True

# ── A kernel that calls itself in the round of its left loop ──


@pulse.kernel
def calls_itself(qudit, tries: int, depth: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    for _ in range(tries):
        m = readout(r, square(64, 0.05))
        sync(d, r)
        if not m:
            break
        if depth:
            calls_itself(qudit, tries, depth - 1)


# The call's loop has the same code and header as the loop around it, and is
# kept and left on its own.
for depth in (0, 1, 2):
    name = f"calls itself depth={depth}, traced"
    case(name)
    dump(python_ir(calls_itself, Q0, 16, depth))
    end(name)
for depth in (1, 2):
    name = f"calls itself depth={depth}, module"
    case(name)
    print(module_text(calls_itself, Q0, 16, depth))
    end(name)

# FOR-LABEL: // CASE: calls itself depth=0, traced
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: calls itself depth=0, traced
# LEAVE-LABEL: // CASE: calls itself depth=0, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: calls itself depth=0, traced
# FOR-LABEL: // CASE: calls itself depth=1, traced
# FOR-COUNT-2: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: calls itself depth=1, traced
# LEAVE-LABEL: // CASE: calls itself depth=1, traced
# LEAVE-COUNT-2: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: calls itself depth=1, traced
# FOR-LABEL: // CASE: calls itself depth=2, traced
# FOR-COUNT-3: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: calls itself depth=2, traced
# LEAVE-LABEL: // CASE: calls itself depth=2, traced
# LEAVE-COUNT-3: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: calls itself depth=2, traced
# LEAVE-LABEL: // CASE: calls itself depth=1, module
# LEAVE-COUNT-2: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: calls itself depth=1, module
# LEAVE-LABEL: // CASE: calls itself depth=2, module
# LEAVE-COUNT-3: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: calls itself depth=2, module

# ── Helpers and classical functions with such a loop are read as before ──


def first_big(levels):
    found = 0.0
    for level in range(len(levels)):
        if levels[level] > 0.15:
            found = levels[level]
            break
    return found


def scan(levels):
    for level in range(len(levels)):
        if levels[level] > 0.15:
            break
    return 0.2


# The helper check reads a helper's decoded code: one whose loop has a break
# still changes nothing, so the kernel's loop around it stays one.
for helper in (first_big, scan):

    @pulse.kernel
    def train(qudit, tries: int):
        d = get_drive_line(qudit)
        for _ in range(tries):
            drive(d, square(16, helper((0.1, 0.2, 0.3))))  # noqa: B023

    name = f"a helper with such a loop: {helper.__name__}"
    case(name)
    dump(python_ir(train, Q0, 1000))
    end(name)

# FOR-LABEL: // CASE: a helper with such a loop: first_big
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: a helper with such a loop: first_big
# CHECK-LABEL: // CASE: a helper with such a loop: first_big
# CHECK-NOT:   = pulse.drive(
# CHECK:       = pulse.drive(
# CHECK-NOT:   = pulse.drive(
# CHECK:       // END: a helper with such a loop: first_big
# FOR-LABEL: // CASE: a helper with such a loop: scan
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: a helper with such a loop: scan
# CHECK-LABEL: // CASE: a helper with such a loop: scan
# CHECK-NOT:   = pulse.drive(
# CHECK:       = pulse.drive(
# CHECK-NOT:   = pulse.drive(
# CHECK:       // END: a helper with such a loop: scan


@pulse.classical(max_latency_ns=200, link="controller")
def first_set(bits: pulse.Bits) -> bool:
    for index in range(1):
        if bits[index]:
            break
    return bool(bits[0])


@pulse.kernel
def asks_a_function_with_such_a_loop(qudit):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    m = readout(r, square(64, 0.05))
    sync(d, r)
    if first_set.submit([m]).result():
        drive(d, square(16, 0.1))


name = "a classical function with such a loop"
case(name)
print(module_text(asks_a_function_with_such_a_loop, Q0))
end(name)

# CHECK-LABEL: // CASE: a classical function with such a loop
# CHECK-NOT:   classical.submit
# CHECK:       classical.submit
# CHECK-NOT:   classical.submit
# CHECK:       // END: a classical function with such a loop
# LEAVE-LABEL: // CASE: a classical function with such a loop
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a classical function with such a loop

# ── Arms that meet at a return after such a loop ──


@pulse.kernel
def returns_in_both_arms_after_such_a_loop(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    m = readout(r, square(64, 0.05))
    for _ in range(tries):
        again = readout(r, square(64, 0.05))
        sync(d, r)
        if not again:
            break
    if m:
        drive(d, square(16, 0.1))
        return
    wait(d, 8)
    return


name = "arms that meet at a return"
case(name)
dump(python_ir(returns_in_both_arms_after_such_a_loop, Q0, 16))
end(name)

# LEAVE-LABEL: // CASE: arms that meet at a return
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: arms that meet at a return
# IF-LABEL: // CASE: arms that meet at a return
# IF-COUNT-1: {{scf\.if[ (]}}
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: arms that meet at a return
