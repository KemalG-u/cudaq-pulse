# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s > %t
# RUN: FileCheck %s --check-prefix=FOR < %t
# RUN: FileCheck %s --check-prefix=LEAVE < %t
# RUN: FileCheck %s --check-prefix=IF < %t

# A break leaves its loop wherever the interpreter's compiler sends it (back
# to the header of the loop around, to the function's end, across the end of
# an if around the loop, as the else arm of its if, ...): each shape, with
# 100 rounds and with 2 rounds of the loop around, traces to so many loops,
# so many `pulse.leave_if` and so many `scf.if`, on the ops the frontend
# traces and on the module the packed program builds. A condition of two
# results kept in a name is one value at the if (read on the module only: the
# in-memory builder does not hold such a condition). Replaces these pytests
# of tests/kernel/test_loop_exit.py:
# test_a_break_leaves_its_loop_wherever_the_interpreter_sends_it,
# test_a_loop_is_left_on_a_condition_of_two_results_kept_in_a_name.
#
# The FOR, LEAVE and IF prefixes count `scf.for`, `pulse.leave_if` and
# `scf.if` between a section's CASE and END lines.

import cudaq_pulse as pulse
from cudaq_pulse._native import MLIRPipeline, PulseModuleBuilder
from cudaq_pulse.classical import Link
from cudaq_pulse.kernel.bytecode_bridge import _trace_kernel_with_builder, compile_kernel_bytecode
from cudaq_pulse.kernel.packed_ir_builder import PackedIRBuilder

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


# By shape: the body, and the loops and ops it traces to.
SHAPES = {
    # The break jumps back to the header of the loop around.
    "the reset last in the round": (
        "for _ in range(rounds):\n    drive(d, flip)\n    sync(d, r)\n" + _indented(_RESET),
        (2, 1),
    ),
    "the reset before a statement of the round": (
        "for _ in range(rounds):\n    drive(d, flip)\n    sync(d, r)\n"
        + _indented(_RESET)
        + "    wait(d, 8)",
        (2, 1),
    ),
    "three loops, each last in the one around": (
        "for _ in range(rounds):\n    for _ in range(rounds):\n" + _indented(_indented(_RESET)),
        (3, 1),
    ),
    "two resets in a round, the second last": (
        "for _ in range(rounds):\n" + _indented(_RESET) + _indented(_RESET),
        (3, 2),
    ),
    "last in a loop over a list": ("for amp in [0.1, 0.2]:\n" + _indented(_RESET), (2, 2)),
    "a continue and a break, last in the round": (
        "for _ in range(rounds):\n    drive(d, flip)\n    sync(d, r)\n"
        "    for _ in range(tries):\n        m = readout(r, ro)\n        sync(d, r)\n"
        "        if m:\n            continue\n        break",
        (2, 1),
    ),
    # The break is the end of the function.
    "last in the kernel": (_RESET, (1, 1)),
    "last in the kernel, a return after it": (_RESET + "\nreturn", (1, 1)),
    # The break jumps across the end of an if around the loop.
    "in a Python if, code after it": (
        "if rounds > 1:\n" + _indented(_RESET) + "drive(d, flip)",
        (1, 1),
    ),
    "in a Python if, nothing after it": ("if rounds > 1:\n" + _indented(_RESET), (1, 1)),
    # The break is the else arm of its if.
    "in the else arm of its if": (
        "for _ in range(tries):\n    m = readout(r, ro)\n    sync(d, r)\n    if m:\n"
        "        drive(d, flip)\n    else:\n        break\n    sync(d, r)",
        (1, 1),
    ),
    "in the else arm of its if, code after the loop": (
        "for _ in range(tries):\n    m = readout(r, ro)\n    sync(d, r)\n    if m:\n"
        "        drive(d, flip)\n    else:\n        break\n    sync(d, r)\nwait(d, 8)",
        (1, 1),
    ),
    # A loop over a list in the round.
    "a loop over a list before the if": (
        "for _ in range(tries):\n    for amp in [0.1, 0.2]:\n        drive(d, square(16, amp))\n"
        "    m = readout(r, ro)\n    sync(d, r)\n    if not m:\n        break",
        (1, 1),
    ),
    "a loop over a list after the if": (
        "for _ in range(tries):\n    m = readout(r, ro)\n    sync(d, r)\n    if not m:\n"
        "        break\n    for amp in [0.1, 0.2]:\n        drive(d, square(16, amp))",
        (1, 1),
    ),
}
# A result that the round carries into the next round, or that is held
# elsewhere too as the loop begins: the tracer gives such a name a value of
# its own before it traces the round (kernel/_loop_entries.py), in its own
# attempt at the loop and again in the trace of the loop that is left.
_READ = "m = readout(r, ro)\nsync(d, r)\n"
_UNTIL = (
    "for _ in range(tries):\n    if not m:\n        break\n    drive(d, flip)\n"
    "    sync(d, r)\n    m = readout(r, ro)\n    sync(d, r)"
)
SHAPES |= {
    "the flag is the last round's result": (_READ + _UNTIL, (1, 1)),
    "the first result is held under another name too": (
        _READ + "first = m\n" + _UNTIL + "\nif first:\n    drive(d, flip)",
        (1, 1, 1),
    ),
    "the first result is held in a list too": (
        _READ + "kept = [m]\n" + _UNTIL + "\nif kept[0]:\n    drive(d, flip)",
        (1, 1, 1),
    ),
    "a reset after a readout": ("first = readout(r, ro)\nsync(d, r)\n" + _RESET, (1, 1)),
    "the reset in rounds after a readout": (
        _READ + "for _ in range(rounds):\n    drive(d, flip)\n    sync(d, r)\n" + _indented(_RESET),
        (2, 1),
    ),
}
# A condition on results kept in a name: one value at the if.
_KEEP = _READ + "c = not m\n"
SHAPES |= {
    "a condition kept in the round": (
        "for _ in range(tries):\n    m = readout(r, ro)\n    sync(d, r)\n    stop = not m\n"
        "    if stop:\n        break\n    drive(d, flip)\n    sync(d, r)",
        (1, 1),
    ),
    "a condition kept before the loop": (
        _KEEP + "for _ in range(tries):\n    if c:\n        break\n    drive(d, flip)\n"
        "    sync(d, r)",
        (1, 1),
    ),
    "a condition kept before the loop, its result bound again": (
        _KEEP + "for _ in range(tries):\n    if c:\n        break\n    drive(d, flip)\n"
        "    sync(d, r)\n    m = readout(r, ro)\n    sync(d, r)",
        (1, 1),
    ),
}
# A condition of two results, kept in a name in the round, is one value at
# the if too. The in-memory builder does not hold such a condition (with or
# without a loop): read on the module the packed program builds.
MODULE_SHAPES = {
    "a condition of two results, and": (
        "for _ in range(tries):\n    m0 = readout(r, ro)\n    sync(d, r)\n"
        "    m1 = readout(r, ro)\n    sync(d, r)\n    c = m1 and m0\n    if c:\n"
        "        break\n    drive(d, flip)\n    sync(d, r)"
    ),
    "a condition of two results, or": (
        "for _ in range(tries):\n    m0 = readout(r, ro)\n    sync(d, r)\n"
        "    m1 = readout(r, ro)\n    sync(d, r)\n    c = m1 or m0\n    if not c:\n"
        "        break\n    drive(d, flip)\n    sync(d, r)"
    ),
}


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


for shape, (body, _) in SHAPES.items():
    kernel = _shape(body)
    for rounds in (100, 2):
        name = f"{shape}, rounds={rounds}, traced"
        case(name)
        dump(python_ir(kernel, Q0, rounds, 16))
        end(name)
        name = f"{shape}, rounds={rounds}, module"
        case(name)
        print(module_text(kernel, Q0, rounds, 16))
        end(name)

for shape, body in MODULE_SHAPES.items():
    name = f"{shape}, module"
    case(name)
    print(module_text(_shape(body), Q0, 100, 16))
    end(name)

# Each shape: (loops, ops, ifs after the loop, if any) as SHAPES lists them.
# FOR-LABEL: // CASE: the reset last in the round, rounds=100, traced
# FOR-COUNT-2: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: the reset last in the round, rounds=100, traced
# LEAVE-LABEL: // CASE: the reset last in the round, rounds=100, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: the reset last in the round, rounds=100, traced
# IF-LABEL: // CASE: the reset last in the round, rounds=100, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: the reset last in the round, rounds=100, traced
# LEAVE-LABEL: // CASE: the reset last in the round, rounds=100, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: the reset last in the round, rounds=100, module
# IF-LABEL: // CASE: the reset last in the round, rounds=100, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: the reset last in the round, rounds=100, module
# FOR-LABEL: // CASE: the reset last in the round, rounds=2, traced
# FOR-COUNT-2: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: the reset last in the round, rounds=2, traced
# LEAVE-LABEL: // CASE: the reset last in the round, rounds=2, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: the reset last in the round, rounds=2, traced
# IF-LABEL: // CASE: the reset last in the round, rounds=2, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: the reset last in the round, rounds=2, traced
# LEAVE-LABEL: // CASE: the reset last in the round, rounds=2, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: the reset last in the round, rounds=2, module
# IF-LABEL: // CASE: the reset last in the round, rounds=2, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: the reset last in the round, rounds=2, module
# FOR-LABEL: // CASE: the reset before a statement of the round, rounds=100, traced
# FOR-COUNT-2: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: the reset before a statement of the round, rounds=100, traced
# LEAVE-LABEL: // CASE: the reset before a statement of the round, rounds=100, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: the reset before a statement of the round, rounds=100, traced
# IF-LABEL: // CASE: the reset before a statement of the round, rounds=100, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: the reset before a statement of the round, rounds=100, traced
# LEAVE-LABEL: // CASE: the reset before a statement of the round, rounds=100, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: the reset before a statement of the round, rounds=100, module
# IF-LABEL: // CASE: the reset before a statement of the round, rounds=100, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: the reset before a statement of the round, rounds=100, module
# FOR-LABEL: // CASE: the reset before a statement of the round, rounds=2, traced
# FOR-COUNT-2: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: the reset before a statement of the round, rounds=2, traced
# LEAVE-LABEL: // CASE: the reset before a statement of the round, rounds=2, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: the reset before a statement of the round, rounds=2, traced
# IF-LABEL: // CASE: the reset before a statement of the round, rounds=2, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: the reset before a statement of the round, rounds=2, traced
# LEAVE-LABEL: // CASE: the reset before a statement of the round, rounds=2, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: the reset before a statement of the round, rounds=2, module
# IF-LABEL: // CASE: the reset before a statement of the round, rounds=2, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: the reset before a statement of the round, rounds=2, module
# FOR-LABEL: // CASE: three loops, each last in the one around, rounds=100, traced
# FOR-COUNT-3: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: three loops, each last in the one around, rounds=100, traced
# LEAVE-LABEL: // CASE: three loops, each last in the one around, rounds=100, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: three loops, each last in the one around, rounds=100, traced
# IF-LABEL: // CASE: three loops, each last in the one around, rounds=100, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: three loops, each last in the one around, rounds=100, traced
# LEAVE-LABEL: // CASE: three loops, each last in the one around, rounds=100, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: three loops, each last in the one around, rounds=100, module
# IF-LABEL: // CASE: three loops, each last in the one around, rounds=100, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: three loops, each last in the one around, rounds=100, module
# FOR-LABEL: // CASE: three loops, each last in the one around, rounds=2, traced
# FOR-COUNT-3: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: three loops, each last in the one around, rounds=2, traced
# LEAVE-LABEL: // CASE: three loops, each last in the one around, rounds=2, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: three loops, each last in the one around, rounds=2, traced
# IF-LABEL: // CASE: three loops, each last in the one around, rounds=2, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: three loops, each last in the one around, rounds=2, traced
# LEAVE-LABEL: // CASE: three loops, each last in the one around, rounds=2, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: three loops, each last in the one around, rounds=2, module
# IF-LABEL: // CASE: three loops, each last in the one around, rounds=2, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: three loops, each last in the one around, rounds=2, module
# FOR-LABEL: // CASE: two resets in a round, the second last, rounds=100, traced
# FOR-COUNT-3: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: two resets in a round, the second last, rounds=100, traced
# LEAVE-LABEL: // CASE: two resets in a round, the second last, rounds=100, traced
# LEAVE-COUNT-2: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: two resets in a round, the second last, rounds=100, traced
# IF-LABEL: // CASE: two resets in a round, the second last, rounds=100, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: two resets in a round, the second last, rounds=100, traced
# LEAVE-LABEL: // CASE: two resets in a round, the second last, rounds=100, module
# LEAVE-COUNT-2: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: two resets in a round, the second last, rounds=100, module
# IF-LABEL: // CASE: two resets in a round, the second last, rounds=100, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: two resets in a round, the second last, rounds=100, module
# FOR-LABEL: // CASE: two resets in a round, the second last, rounds=2, traced
# FOR-COUNT-3: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: two resets in a round, the second last, rounds=2, traced
# LEAVE-LABEL: // CASE: two resets in a round, the second last, rounds=2, traced
# LEAVE-COUNT-2: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: two resets in a round, the second last, rounds=2, traced
# IF-LABEL: // CASE: two resets in a round, the second last, rounds=2, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: two resets in a round, the second last, rounds=2, traced
# LEAVE-LABEL: // CASE: two resets in a round, the second last, rounds=2, module
# LEAVE-COUNT-2: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: two resets in a round, the second last, rounds=2, module
# IF-LABEL: // CASE: two resets in a round, the second last, rounds=2, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: two resets in a round, the second last, rounds=2, module
# FOR-LABEL: // CASE: last in a loop over a list, rounds=100, traced
# FOR-COUNT-2: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: last in a loop over a list, rounds=100, traced
# LEAVE-LABEL: // CASE: last in a loop over a list, rounds=100, traced
# LEAVE-COUNT-2: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: last in a loop over a list, rounds=100, traced
# IF-LABEL: // CASE: last in a loop over a list, rounds=100, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: last in a loop over a list, rounds=100, traced
# LEAVE-LABEL: // CASE: last in a loop over a list, rounds=100, module
# LEAVE-COUNT-2: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: last in a loop over a list, rounds=100, module
# IF-LABEL: // CASE: last in a loop over a list, rounds=100, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: last in a loop over a list, rounds=100, module
# FOR-LABEL: // CASE: last in a loop over a list, rounds=2, traced
# FOR-COUNT-2: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: last in a loop over a list, rounds=2, traced
# LEAVE-LABEL: // CASE: last in a loop over a list, rounds=2, traced
# LEAVE-COUNT-2: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: last in a loop over a list, rounds=2, traced
# IF-LABEL: // CASE: last in a loop over a list, rounds=2, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: last in a loop over a list, rounds=2, traced
# LEAVE-LABEL: // CASE: last in a loop over a list, rounds=2, module
# LEAVE-COUNT-2: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: last in a loop over a list, rounds=2, module
# IF-LABEL: // CASE: last in a loop over a list, rounds=2, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: last in a loop over a list, rounds=2, module
# FOR-LABEL: // CASE: a continue and a break, last in the round, rounds=100, traced
# FOR-COUNT-2: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: a continue and a break, last in the round, rounds=100, traced
# LEAVE-LABEL: // CASE: a continue and a break, last in the round, rounds=100, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a continue and a break, last in the round, rounds=100, traced
# IF-LABEL: // CASE: a continue and a break, last in the round, rounds=100, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: a continue and a break, last in the round, rounds=100, traced
# LEAVE-LABEL: // CASE: a continue and a break, last in the round, rounds=100, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a continue and a break, last in the round, rounds=100, module
# IF-LABEL: // CASE: a continue and a break, last in the round, rounds=100, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: a continue and a break, last in the round, rounds=100, module
# FOR-LABEL: // CASE: a continue and a break, last in the round, rounds=2, traced
# FOR-COUNT-2: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: a continue and a break, last in the round, rounds=2, traced
# LEAVE-LABEL: // CASE: a continue and a break, last in the round, rounds=2, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a continue and a break, last in the round, rounds=2, traced
# IF-LABEL: // CASE: a continue and a break, last in the round, rounds=2, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: a continue and a break, last in the round, rounds=2, traced
# LEAVE-LABEL: // CASE: a continue and a break, last in the round, rounds=2, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a continue and a break, last in the round, rounds=2, module
# IF-LABEL: // CASE: a continue and a break, last in the round, rounds=2, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: a continue and a break, last in the round, rounds=2, module
# FOR-LABEL: // CASE: last in the kernel, rounds=100, traced
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: last in the kernel, rounds=100, traced
# LEAVE-LABEL: // CASE: last in the kernel, rounds=100, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: last in the kernel, rounds=100, traced
# IF-LABEL: // CASE: last in the kernel, rounds=100, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: last in the kernel, rounds=100, traced
# LEAVE-LABEL: // CASE: last in the kernel, rounds=100, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: last in the kernel, rounds=100, module
# IF-LABEL: // CASE: last in the kernel, rounds=100, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: last in the kernel, rounds=100, module
# FOR-LABEL: // CASE: last in the kernel, rounds=2, traced
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: last in the kernel, rounds=2, traced
# LEAVE-LABEL: // CASE: last in the kernel, rounds=2, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: last in the kernel, rounds=2, traced
# IF-LABEL: // CASE: last in the kernel, rounds=2, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: last in the kernel, rounds=2, traced
# LEAVE-LABEL: // CASE: last in the kernel, rounds=2, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: last in the kernel, rounds=2, module
# IF-LABEL: // CASE: last in the kernel, rounds=2, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: last in the kernel, rounds=2, module
# FOR-LABEL: // CASE: last in the kernel, a return after it, rounds=100, traced
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: last in the kernel, a return after it, rounds=100, traced
# LEAVE-LABEL: // CASE: last in the kernel, a return after it, rounds=100, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: last in the kernel, a return after it, rounds=100, traced
# IF-LABEL: // CASE: last in the kernel, a return after it, rounds=100, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: last in the kernel, a return after it, rounds=100, traced
# LEAVE-LABEL: // CASE: last in the kernel, a return after it, rounds=100, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: last in the kernel, a return after it, rounds=100, module
# IF-LABEL: // CASE: last in the kernel, a return after it, rounds=100, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: last in the kernel, a return after it, rounds=100, module
# FOR-LABEL: // CASE: last in the kernel, a return after it, rounds=2, traced
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: last in the kernel, a return after it, rounds=2, traced
# LEAVE-LABEL: // CASE: last in the kernel, a return after it, rounds=2, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: last in the kernel, a return after it, rounds=2, traced
# IF-LABEL: // CASE: last in the kernel, a return after it, rounds=2, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: last in the kernel, a return after it, rounds=2, traced
# LEAVE-LABEL: // CASE: last in the kernel, a return after it, rounds=2, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: last in the kernel, a return after it, rounds=2, module
# IF-LABEL: // CASE: last in the kernel, a return after it, rounds=2, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: last in the kernel, a return after it, rounds=2, module
# FOR-LABEL: // CASE: in a Python if, code after it, rounds=100, traced
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: in a Python if, code after it, rounds=100, traced
# LEAVE-LABEL: // CASE: in a Python if, code after it, rounds=100, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: in a Python if, code after it, rounds=100, traced
# IF-LABEL: // CASE: in a Python if, code after it, rounds=100, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: in a Python if, code after it, rounds=100, traced
# LEAVE-LABEL: // CASE: in a Python if, code after it, rounds=100, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: in a Python if, code after it, rounds=100, module
# IF-LABEL: // CASE: in a Python if, code after it, rounds=100, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: in a Python if, code after it, rounds=100, module
# FOR-LABEL: // CASE: in a Python if, code after it, rounds=2, traced
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: in a Python if, code after it, rounds=2, traced
# LEAVE-LABEL: // CASE: in a Python if, code after it, rounds=2, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: in a Python if, code after it, rounds=2, traced
# IF-LABEL: // CASE: in a Python if, code after it, rounds=2, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: in a Python if, code after it, rounds=2, traced
# LEAVE-LABEL: // CASE: in a Python if, code after it, rounds=2, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: in a Python if, code after it, rounds=2, module
# IF-LABEL: // CASE: in a Python if, code after it, rounds=2, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: in a Python if, code after it, rounds=2, module
# FOR-LABEL: // CASE: in a Python if, nothing after it, rounds=100, traced
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: in a Python if, nothing after it, rounds=100, traced
# LEAVE-LABEL: // CASE: in a Python if, nothing after it, rounds=100, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: in a Python if, nothing after it, rounds=100, traced
# IF-LABEL: // CASE: in a Python if, nothing after it, rounds=100, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: in a Python if, nothing after it, rounds=100, traced
# LEAVE-LABEL: // CASE: in a Python if, nothing after it, rounds=100, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: in a Python if, nothing after it, rounds=100, module
# IF-LABEL: // CASE: in a Python if, nothing after it, rounds=100, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: in a Python if, nothing after it, rounds=100, module
# FOR-LABEL: // CASE: in a Python if, nothing after it, rounds=2, traced
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: in a Python if, nothing after it, rounds=2, traced
# LEAVE-LABEL: // CASE: in a Python if, nothing after it, rounds=2, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: in a Python if, nothing after it, rounds=2, traced
# IF-LABEL: // CASE: in a Python if, nothing after it, rounds=2, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: in a Python if, nothing after it, rounds=2, traced
# LEAVE-LABEL: // CASE: in a Python if, nothing after it, rounds=2, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: in a Python if, nothing after it, rounds=2, module
# IF-LABEL: // CASE: in a Python if, nothing after it, rounds=2, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: in a Python if, nothing after it, rounds=2, module
# FOR-LABEL: // CASE: in the else arm of its if, rounds=100, traced
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: in the else arm of its if, rounds=100, traced
# LEAVE-LABEL: // CASE: in the else arm of its if, rounds=100, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: in the else arm of its if, rounds=100, traced
# IF-LABEL: // CASE: in the else arm of its if, rounds=100, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: in the else arm of its if, rounds=100, traced
# LEAVE-LABEL: // CASE: in the else arm of its if, rounds=100, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: in the else arm of its if, rounds=100, module
# IF-LABEL: // CASE: in the else arm of its if, rounds=100, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: in the else arm of its if, rounds=100, module
# FOR-LABEL: // CASE: in the else arm of its if, rounds=2, traced
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: in the else arm of its if, rounds=2, traced
# LEAVE-LABEL: // CASE: in the else arm of its if, rounds=2, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: in the else arm of its if, rounds=2, traced
# IF-LABEL: // CASE: in the else arm of its if, rounds=2, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: in the else arm of its if, rounds=2, traced
# LEAVE-LABEL: // CASE: in the else arm of its if, rounds=2, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: in the else arm of its if, rounds=2, module
# IF-LABEL: // CASE: in the else arm of its if, rounds=2, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: in the else arm of its if, rounds=2, module
# FOR-LABEL: // CASE: in the else arm of its if, code after the loop, rounds=100, traced
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: in the else arm of its if, code after the loop, rounds=100, traced
# LEAVE-LABEL: // CASE: in the else arm of its if, code after the loop, rounds=100, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: in the else arm of its if, code after the loop, rounds=100, traced
# IF-LABEL: // CASE: in the else arm of its if, code after the loop, rounds=100, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: in the else arm of its if, code after the loop, rounds=100, traced
# LEAVE-LABEL: // CASE: in the else arm of its if, code after the loop, rounds=100, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: in the else arm of its if, code after the loop, rounds=100, module
# IF-LABEL: // CASE: in the else arm of its if, code after the loop, rounds=100, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: in the else arm of its if, code after the loop, rounds=100, module
# FOR-LABEL: // CASE: in the else arm of its if, code after the loop, rounds=2, traced
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: in the else arm of its if, code after the loop, rounds=2, traced
# LEAVE-LABEL: // CASE: in the else arm of its if, code after the loop, rounds=2, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: in the else arm of its if, code after the loop, rounds=2, traced
# IF-LABEL: // CASE: in the else arm of its if, code after the loop, rounds=2, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: in the else arm of its if, code after the loop, rounds=2, traced
# LEAVE-LABEL: // CASE: in the else arm of its if, code after the loop, rounds=2, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: in the else arm of its if, code after the loop, rounds=2, module
# IF-LABEL: // CASE: in the else arm of its if, code after the loop, rounds=2, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: in the else arm of its if, code after the loop, rounds=2, module
# FOR-LABEL: // CASE: a loop over a list before the if, rounds=100, traced
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: a loop over a list before the if, rounds=100, traced
# LEAVE-LABEL: // CASE: a loop over a list before the if, rounds=100, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a loop over a list before the if, rounds=100, traced
# IF-LABEL: // CASE: a loop over a list before the if, rounds=100, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: a loop over a list before the if, rounds=100, traced
# LEAVE-LABEL: // CASE: a loop over a list before the if, rounds=100, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a loop over a list before the if, rounds=100, module
# IF-LABEL: // CASE: a loop over a list before the if, rounds=100, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: a loop over a list before the if, rounds=100, module
# FOR-LABEL: // CASE: a loop over a list before the if, rounds=2, traced
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: a loop over a list before the if, rounds=2, traced
# LEAVE-LABEL: // CASE: a loop over a list before the if, rounds=2, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a loop over a list before the if, rounds=2, traced
# IF-LABEL: // CASE: a loop over a list before the if, rounds=2, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: a loop over a list before the if, rounds=2, traced
# LEAVE-LABEL: // CASE: a loop over a list before the if, rounds=2, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a loop over a list before the if, rounds=2, module
# IF-LABEL: // CASE: a loop over a list before the if, rounds=2, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: a loop over a list before the if, rounds=2, module
# FOR-LABEL: // CASE: a loop over a list after the if, rounds=100, traced
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: a loop over a list after the if, rounds=100, traced
# LEAVE-LABEL: // CASE: a loop over a list after the if, rounds=100, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a loop over a list after the if, rounds=100, traced
# IF-LABEL: // CASE: a loop over a list after the if, rounds=100, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: a loop over a list after the if, rounds=100, traced
# LEAVE-LABEL: // CASE: a loop over a list after the if, rounds=100, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a loop over a list after the if, rounds=100, module
# IF-LABEL: // CASE: a loop over a list after the if, rounds=100, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: a loop over a list after the if, rounds=100, module
# FOR-LABEL: // CASE: a loop over a list after the if, rounds=2, traced
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: a loop over a list after the if, rounds=2, traced
# LEAVE-LABEL: // CASE: a loop over a list after the if, rounds=2, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a loop over a list after the if, rounds=2, traced
# IF-LABEL: // CASE: a loop over a list after the if, rounds=2, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: a loop over a list after the if, rounds=2, traced
# LEAVE-LABEL: // CASE: a loop over a list after the if, rounds=2, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a loop over a list after the if, rounds=2, module
# IF-LABEL: // CASE: a loop over a list after the if, rounds=2, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: a loop over a list after the if, rounds=2, module
# FOR-LABEL: // CASE: the flag is the last round's result, rounds=100, traced
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: the flag is the last round's result, rounds=100, traced
# LEAVE-LABEL: // CASE: the flag is the last round's result, rounds=100, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: the flag is the last round's result, rounds=100, traced
# IF-LABEL: // CASE: the flag is the last round's result, rounds=100, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: the flag is the last round's result, rounds=100, traced
# LEAVE-LABEL: // CASE: the flag is the last round's result, rounds=100, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: the flag is the last round's result, rounds=100, module
# IF-LABEL: // CASE: the flag is the last round's result, rounds=100, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: the flag is the last round's result, rounds=100, module
# FOR-LABEL: // CASE: the flag is the last round's result, rounds=2, traced
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: the flag is the last round's result, rounds=2, traced
# LEAVE-LABEL: // CASE: the flag is the last round's result, rounds=2, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: the flag is the last round's result, rounds=2, traced
# IF-LABEL: // CASE: the flag is the last round's result, rounds=2, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: the flag is the last round's result, rounds=2, traced
# LEAVE-LABEL: // CASE: the flag is the last round's result, rounds=2, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: the flag is the last round's result, rounds=2, module
# IF-LABEL: // CASE: the flag is the last round's result, rounds=2, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: the flag is the last round's result, rounds=2, module
# FOR-LABEL: // CASE: the first result is held under another name too, rounds=100, traced
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: the first result is held under another name too, rounds=100, traced
# LEAVE-LABEL: // CASE: the first result is held under another name too, rounds=100, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: the first result is held under another name too, rounds=100, traced
# IF-LABEL: // CASE: the first result is held under another name too, rounds=100, traced
# IF-COUNT-1: {{scf\.if[ (]}}
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: the first result is held under another name too, rounds=100, traced
# LEAVE-LABEL: // CASE: the first result is held under another name too, rounds=100, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: the first result is held under another name too, rounds=100, module
# IF-LABEL: // CASE: the first result is held under another name too, rounds=100, module
# IF-COUNT-1: {{scf\.if[ (]}}
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: the first result is held under another name too, rounds=100, module
# FOR-LABEL: // CASE: the first result is held under another name too, rounds=2, traced
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: the first result is held under another name too, rounds=2, traced
# LEAVE-LABEL: // CASE: the first result is held under another name too, rounds=2, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: the first result is held under another name too, rounds=2, traced
# IF-LABEL: // CASE: the first result is held under another name too, rounds=2, traced
# IF-COUNT-1: {{scf\.if[ (]}}
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: the first result is held under another name too, rounds=2, traced
# LEAVE-LABEL: // CASE: the first result is held under another name too, rounds=2, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: the first result is held under another name too, rounds=2, module
# IF-LABEL: // CASE: the first result is held under another name too, rounds=2, module
# IF-COUNT-1: {{scf\.if[ (]}}
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: the first result is held under another name too, rounds=2, module
# FOR-LABEL: // CASE: the first result is held in a list too, rounds=100, traced
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: the first result is held in a list too, rounds=100, traced
# LEAVE-LABEL: // CASE: the first result is held in a list too, rounds=100, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: the first result is held in a list too, rounds=100, traced
# IF-LABEL: // CASE: the first result is held in a list too, rounds=100, traced
# IF-COUNT-1: {{scf\.if[ (]}}
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: the first result is held in a list too, rounds=100, traced
# LEAVE-LABEL: // CASE: the first result is held in a list too, rounds=100, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: the first result is held in a list too, rounds=100, module
# IF-LABEL: // CASE: the first result is held in a list too, rounds=100, module
# IF-COUNT-1: {{scf\.if[ (]}}
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: the first result is held in a list too, rounds=100, module
# FOR-LABEL: // CASE: the first result is held in a list too, rounds=2, traced
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: the first result is held in a list too, rounds=2, traced
# LEAVE-LABEL: // CASE: the first result is held in a list too, rounds=2, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: the first result is held in a list too, rounds=2, traced
# IF-LABEL: // CASE: the first result is held in a list too, rounds=2, traced
# IF-COUNT-1: {{scf\.if[ (]}}
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: the first result is held in a list too, rounds=2, traced
# LEAVE-LABEL: // CASE: the first result is held in a list too, rounds=2, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: the first result is held in a list too, rounds=2, module
# IF-LABEL: // CASE: the first result is held in a list too, rounds=2, module
# IF-COUNT-1: {{scf\.if[ (]}}
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: the first result is held in a list too, rounds=2, module
# FOR-LABEL: // CASE: a reset after a readout, rounds=100, traced
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: a reset after a readout, rounds=100, traced
# LEAVE-LABEL: // CASE: a reset after a readout, rounds=100, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a reset after a readout, rounds=100, traced
# IF-LABEL: // CASE: a reset after a readout, rounds=100, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: a reset after a readout, rounds=100, traced
# LEAVE-LABEL: // CASE: a reset after a readout, rounds=100, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a reset after a readout, rounds=100, module
# IF-LABEL: // CASE: a reset after a readout, rounds=100, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: a reset after a readout, rounds=100, module
# FOR-LABEL: // CASE: a reset after a readout, rounds=2, traced
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: a reset after a readout, rounds=2, traced
# LEAVE-LABEL: // CASE: a reset after a readout, rounds=2, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a reset after a readout, rounds=2, traced
# IF-LABEL: // CASE: a reset after a readout, rounds=2, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: a reset after a readout, rounds=2, traced
# LEAVE-LABEL: // CASE: a reset after a readout, rounds=2, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a reset after a readout, rounds=2, module
# IF-LABEL: // CASE: a reset after a readout, rounds=2, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: a reset after a readout, rounds=2, module
# FOR-LABEL: // CASE: the reset in rounds after a readout, rounds=100, traced
# FOR-COUNT-2: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: the reset in rounds after a readout, rounds=100, traced
# LEAVE-LABEL: // CASE: the reset in rounds after a readout, rounds=100, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: the reset in rounds after a readout, rounds=100, traced
# IF-LABEL: // CASE: the reset in rounds after a readout, rounds=100, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: the reset in rounds after a readout, rounds=100, traced
# LEAVE-LABEL: // CASE: the reset in rounds after a readout, rounds=100, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: the reset in rounds after a readout, rounds=100, module
# IF-LABEL: // CASE: the reset in rounds after a readout, rounds=100, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: the reset in rounds after a readout, rounds=100, module
# FOR-LABEL: // CASE: the reset in rounds after a readout, rounds=2, traced
# FOR-COUNT-2: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: the reset in rounds after a readout, rounds=2, traced
# LEAVE-LABEL: // CASE: the reset in rounds after a readout, rounds=2, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: the reset in rounds after a readout, rounds=2, traced
# IF-LABEL: // CASE: the reset in rounds after a readout, rounds=2, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: the reset in rounds after a readout, rounds=2, traced
# LEAVE-LABEL: // CASE: the reset in rounds after a readout, rounds=2, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: the reset in rounds after a readout, rounds=2, module
# IF-LABEL: // CASE: the reset in rounds after a readout, rounds=2, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: the reset in rounds after a readout, rounds=2, module
# FOR-LABEL: // CASE: a condition kept in the round, rounds=100, traced
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: a condition kept in the round, rounds=100, traced
# LEAVE-LABEL: // CASE: a condition kept in the round, rounds=100, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a condition kept in the round, rounds=100, traced
# IF-LABEL: // CASE: a condition kept in the round, rounds=100, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: a condition kept in the round, rounds=100, traced
# LEAVE-LABEL: // CASE: a condition kept in the round, rounds=100, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a condition kept in the round, rounds=100, module
# IF-LABEL: // CASE: a condition kept in the round, rounds=100, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: a condition kept in the round, rounds=100, module
# FOR-LABEL: // CASE: a condition kept in the round, rounds=2, traced
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: a condition kept in the round, rounds=2, traced
# LEAVE-LABEL: // CASE: a condition kept in the round, rounds=2, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a condition kept in the round, rounds=2, traced
# IF-LABEL: // CASE: a condition kept in the round, rounds=2, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: a condition kept in the round, rounds=2, traced
# LEAVE-LABEL: // CASE: a condition kept in the round, rounds=2, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a condition kept in the round, rounds=2, module
# IF-LABEL: // CASE: a condition kept in the round, rounds=2, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: a condition kept in the round, rounds=2, module
# FOR-LABEL: // CASE: a condition kept before the loop, rounds=100, traced
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: a condition kept before the loop, rounds=100, traced
# LEAVE-LABEL: // CASE: a condition kept before the loop, rounds=100, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a condition kept before the loop, rounds=100, traced
# IF-LABEL: // CASE: a condition kept before the loop, rounds=100, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: a condition kept before the loop, rounds=100, traced
# LEAVE-LABEL: // CASE: a condition kept before the loop, rounds=100, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a condition kept before the loop, rounds=100, module
# IF-LABEL: // CASE: a condition kept before the loop, rounds=100, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: a condition kept before the loop, rounds=100, module
# FOR-LABEL: // CASE: a condition kept before the loop, rounds=2, traced
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: a condition kept before the loop, rounds=2, traced
# LEAVE-LABEL: // CASE: a condition kept before the loop, rounds=2, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a condition kept before the loop, rounds=2, traced
# IF-LABEL: // CASE: a condition kept before the loop, rounds=2, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: a condition kept before the loop, rounds=2, traced
# LEAVE-LABEL: // CASE: a condition kept before the loop, rounds=2, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a condition kept before the loop, rounds=2, module
# IF-LABEL: // CASE: a condition kept before the loop, rounds=2, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: a condition kept before the loop, rounds=2, module
# FOR-LABEL: // CASE: a condition kept before the loop, its result bound again, rounds=100, traced
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: a condition kept before the loop, its result bound again, rounds=100, traced
# LEAVE-LABEL: // CASE: a condition kept before the loop, its result bound again, rounds=100, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a condition kept before the loop, its result bound again, rounds=100, traced
# IF-LABEL: // CASE: a condition kept before the loop, its result bound again, rounds=100, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: a condition kept before the loop, its result bound again, rounds=100, traced
# LEAVE-LABEL: // CASE: a condition kept before the loop, its result bound again, rounds=100, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a condition kept before the loop, its result bound again, rounds=100, module
# IF-LABEL: // CASE: a condition kept before the loop, its result bound again, rounds=100, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: a condition kept before the loop, its result bound again, rounds=100, module
# FOR-LABEL: // CASE: a condition kept before the loop, its result bound again, rounds=2, traced
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: a condition kept before the loop, its result bound again, rounds=2, traced
# LEAVE-LABEL: // CASE: a condition kept before the loop, its result bound again, rounds=2, traced
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a condition kept before the loop, its result bound again, rounds=2, traced
# IF-LABEL: // CASE: a condition kept before the loop, its result bound again, rounds=2, traced
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: a condition kept before the loop, its result bound again, rounds=2, traced
# LEAVE-LABEL: // CASE: a condition kept before the loop, its result bound again, rounds=2, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a condition kept before the loop, its result bound again, rounds=2, module
# IF-LABEL: // CASE: a condition kept before the loop, its result bound again, rounds=2, module
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: a condition kept before the loop, its result bound again, rounds=2, module
# FOR-LABEL: // CASE: a condition of two results, and, module
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: a condition of two results, and, module
# LEAVE-LABEL: // CASE: a condition of two results, and, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a condition of two results, and, module
# FOR-LABEL: // CASE: a condition of two results, or, module
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: a condition of two results, or, module
# LEAVE-LABEL: // CASE: a condition of two results, or, module
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: a condition of two results, or, module
