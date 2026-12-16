# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# A kept loop whose body rebinds a name of a value that is held elsewhere
# too as the loop begins: that the loop stays a loop when kept, and is
# written out otherwise. Replaces, from tests/kernel/test_loop_entries.py:
#   test_a_kept_loop_runs_as_the_loop_written_out
#   test_a_kept_loop_in_a_schedule_block_runs_as_the_loop_written_out
#   test_a_body_that_assigns_to_a_slot_is_left_as_it_was
#   test_the_body_is_traced_once
#   test_a_property_the_body_reads_is_read_once

from __future__ import annotations

import collections
import types
from typing import Any

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import PhysicalQudit

_DEVICE = pulse.quantum_system(
    name="one",
    qudits={0: PhysicalQudit(0, 5.0e9, 0.0, 0.0, anharmonicity_hz=-2.0e8)},
    clock_ghz=2.0,
)


@pulse.classical(max_latency_ns=400)
def pick(bits: pulse.Bits) -> float:
    return 0.05 + 0.1 * bits[0]


@pulse.classical(max_latency_ns=400)
def keep(bits: pulse.Bits) -> pulse.Bits:
    return [bits[0]]


_HELPERS = (
    "def fresh(r, amp):\n    return readout(r, square(200, amp))\n"
    "def same(x):\n    return x\n"
    "def twice(x):\n    return x, x\n"
    "def tested(d, r, x, y):\n"
    "    for i in range(3):\n"
    "        if y:\n"
    "            drive(d, square(40, 0.11))\n"
    "        sync(d, r)\n"
    "        x = readout(r, square(200, 0.0509))\n"
    "        sync(d, r)\n"
    "    if x:\n"
    "        drive(d, square(40, 0.2))\n"
)

_HEAD = "def k(q):\n    d = get_drive_line(q)\n    r = get_readout_line(q)\n"

# m0 read before the loop; with _M01, a pulse and a second result m1.
_M0 = "    m0 = readout(r, square(200, 0.0501))\n    sync(d, r)\n"

_M01 = (
    _M0 + "    drive(d, square(40, 0.3))\n    sync(d, r)\n"
    "    m1 = readout(r, square(200, 0.0502))\n    sync(d, r)\n"
)

_READ = "readout(r, square(200, 0.0509))"

_READ_8 = "readout(r, square(200, 0.0508))"


def _body(*lines: str) -> str:
    return "".join(f"    {line}\n" for line in lines)


def _drive(amplitude: float) -> str:
    return f"drive(d, square(40, {amplitude}))"


# The loop of three rounds that reads a result at the end of each round into
# m0, after *lines*.
def _rounds(*lines: str) -> str:
    return _body(
        "for i in range(3):", *lines, "    sync(d, r)", f"    m0 = {_READ}", "    sync(d, r)"
    )


_IF_A = ("    if a:", "        " + _drive(0.11))

_IF_M0 = ("    if m0:", "        " + _drive(0.14))


# Three loops, one in the other; the innermost runs *lines* and reads a
# result into m0.
def _deep(*lines: str) -> str:
    return _body(
        "for i in range(2):",
        "    for j in range(2):",
        "        for n in range(3):",
        *("        " + line for line in lines),
        "            sync(d, r)",
        f"            m0 = {_READ}",
        "            sync(d, r)",
    )


_CASES = {
    # The kept name is used in the body; another name of its value is rebound.
    "tested": _M0 + "    a = m0\n" + _rounds(*_IF_A),
    "tested after the rebinding": _M0
    + _body(
        "a = m0",
        "for i in range(3):",
        "    sync(d, r)",
        f"    m0 = {_READ}",
        "    sync(d, r)",
        *_IF_A,
    ),
    "the second name rebound": _M0
    + _body(
        "a = m0",
        "for i in range(3):",
        *_IF_M0,
        "    sync(d, r)",
        f"    a = {_READ}",
        "    sync(d, r)",
        "if a:",
        "    " + _drive(0.2),
    ),
    "both names tested": _M0 + "    a = m0\n" + _rounds(*_IF_M0, *_IF_A),
    "tested negated": _M0 + "    a = m0\n" + _rounds("    if not a:", "        " + _drive(0.11)),
    "tested with another result": _M01
    + "    a = m0\n"
    + _rounds("    if a and m1:", "        " + _drive(0.11)),
    "as an amplitude": _M0
    + "    a = m0\n"
    + _rounds("    drive(d, square(40, 0.11 if a else 0.05))"),
    "as a classical call's bits": _M0
    + "    a = m0\n"
    + _rounds("    amp = pick.submit([a]).result()", "    drive(d, square(40, amp))"),
    "as the bits of a tested answer": _M0
    + "    a = m0\n"
    + _rounds("    (bit,) = keep.submit([a]).result()", "    if bit:", "        " + _drive(0.11)),
    # How the second name is made.
    "by a tuple assignment": _M0
    + _body(
        "a, b = m0, m0",
        "for i in range(3):",
        *_IF_A,
        "    sync(d, r)",
        f"    b = {_READ}",
        "    sync(d, r)",
        "if b:",
        "    " + _drive(0.2),
    ),
    "rebound by a tuple assignment": _M0
    + _body(
        "a = m0",
        "for i in range(3):",
        *_IF_A,
        "    sync(d, r)",
        f"    m0, other = {_READ}, a",
        "    sync(d, r)",
    ),
    "by a helper that returns its argument": _M0 + "    a = same(m0)\n" + _rounds(*_IF_A),
    "by a helper that returns a readout twice": _body(
        "a, b = twice(fresh(r, 0.0501))",
        "sync(d, r)",
        "for i in range(3):",
        *_IF_A,
        "    sync(d, r)",
        "    b = fresh(r, 0.0509)",
        "    sync(d, r)",
        "if b:",
        "    " + _drive(0.2),
    ),
    "as two parameters of a helper": _M0 + "    tested(d, r, m0, m0)\n",
    # Three names.
    "three names, two rebound apart": _M0
    + _body(
        "a = m0",
        "b = m0",
        "for i in range(3):",
        *_IF_A,
        "    sync(d, r)",
        f"    m0 = {_READ_8}",
        "    sync(d, r)",
        "    " + _drive(0.3),
        "    sync(d, r)",
        f"    b = {_READ}",
        "    sync(d, r)",
        "if m0:",
        "    " + _drive(0.2),
        "if b:",
        "    " + _drive(0.23),
    ),
    "three names, two rebound alike": _M0
    + _body(
        "a = m0",
        "b = m0",
        "for i in range(3):",
        *_IF_A,
        "    if b:",
        "        " + _drive(0.14),
        "    sync(d, r)",
        f"    m0 = b = {_READ_8}",
        "    sync(d, r)",
        "if m0:",
        "    " + _drive(0.2),
    ),
    # Two names of one value that leave the body on different values.
    "two names rebound apart": _M0
    + _body(
        "m1 = m0",
        "for i in range(2):",
        "    " + _drive(0.11),
        "    sync(d, r)",
        "    m1 = readout(r, square(200, 0.0502))",
        "    " + _drive(0.3),
        "    sync(d, r)",
        "    m0 = readout(r, square(200, 0.0503))",
        "    sync(d, r)",
        "if m1:",
        "    " + _drive(0.12),
        "if m0:",
        "    " + _drive(0.13),
    ),
    "two names tested and rebound apart": _M0
    + _body(
        "m1 = m0",
        "for i in range(2):",
        "    if m1:",
        "        " + _drive(0.11),
        "    if m0:",
        "        " + _drive(0.15),
        "    sync(d, r)",
        "    m1 = readout(r, square(200, 0.0502))",
        "    " + _drive(0.3),
        "    sync(d, r)",
        "    m0 = readout(r, square(200, 0.0503))",
        "    sync(d, r)",
        "if m1:",
        "    " + _drive(0.12),
        "if m0:",
        "    " + _drive(0.13),
    ),
    # Nested loops.
    "the inner loop rebinds": _M0
    + _body(
        "a = m0",
        "for i in range(2):",
        "    for j in range(2):",
        "        if a:",
        "            " + _drive(0.11),
        "        sync(d, r)",
        f"        m0 = {_READ}",
        "        sync(d, r)",
    ),
    "the outer loop rebinds": _M0
    + _body(
        "a = m0",
        "for i in range(2):",
        "    for j in range(2):",
        "        if a:",
        "            " + _drive(0.11),
        "        if m0:",
        "            " + _drive(0.14),
        "    sync(d, r)",
        f"    m0 = {_READ}",
        "    sync(d, r)",
    ),
    "the second name made in the outer loop": _M0
    + _body(
        "for i in range(2):",
        "    a = m0",
        "    for j in range(2):",
        "        if a:",
        "            " + _drive(0.11),
        "        sync(d, r)",
        f"        m0 = {_READ}",
        "        sync(d, r)",
    ),
    "a second name at each level": _M0
    + _body(
        "a = m0",
        "for i in range(2):",
        "    b = m0",
        "    for j in range(2):",
        "        if a:",
        "            " + _drive(0.11),
        "        if b:",
        "            " + _drive(0.14),
        "        sync(d, r)",
        f"        m0 = {_READ}",
        "        sync(d, r)",
    ),
    # The value held in a list, a tuple or a dict, or in a condition or a
    # choice kept in a name.
    "held in a tuple": _M0
    + "    t = (m0, 1)\n"
    + _rounds("    if t[0]:", "        " + _drive(0.11)),
    "held in a list": _M0 + "    t = [m0]\n" + _rounds("    if t[0]:", "        " + _drive(0.11)),
    "held in a dict": _M0
    + "    t = {'a': m0}\n"
    + _rounds("    if t['a']:", "        " + _drive(0.11)),
    "held in a tuple in a list": _M0
    + "    t = [(m0, 1)]\n"
    + _rounds("    if t[0][0]:", "        " + _drive(0.11)),
    "in a negation kept in a name": _M0
    + "    c = not m0\n"
    + _rounds("    if c:", "        " + _drive(0.11)),
    "in a choice kept in a name": _M0
    + "    amp = 0.11 if m0 else 0.05\n"
    + _rounds("    drive(d, square(40, amp))"),
    # Both loops of a nest rebind two names of one value apart: the inner
    # loop begins each time on the values the outer loop carries.
    "two names rebound apart in a nest": _M0
    + _body(
        "a = m0",
        "for i in range(2):",
        *_IF_M0,
        "    for j in range(2):",
        "        sync(d, r)",
        f"        m0 = {_READ_8}",
        "        sync(d, r)",
        "        if m0 or a:",
        "            " + _drive(0.11),
        "        sync(d, r)",
        f"        a = {_READ}",
        "        sync(d, r)",
    ),
    # A name that takes the old value of the rebound name.
    "a name takes the rebound name's old value": _M0
    + _body(
        "a = same(m0)",
        "b = m0",
        "for i in range(2):",
        *_IF_M0,
        "    if b:",
        "        " + _drive(0.12),
        "    sync(d, r)",
        f"    m0, a = {_READ}, m0",
        "    sync(d, r)",
        "if b:",
        "    " + _drive(0.2),
    ),
    # Holders that no look at the locals finds: an object's attribute, with
    # and without ``__slots__``, a deque, a list of the module.
    "held in an object": _M0
    + "    box = types.SimpleNamespace(v=m0)\n"
    + _rounds("    if box.v:", "        " + _drive(0.11)),
    "held in an object with slots": _M0
    + "    box = Slotted(m0)\n"
    + _rounds("    if box.v:", "        " + _drive(0.11)),
    "held in a deque": _M0
    + "    queue = collections.deque([m0])\n"
    + _rounds("    if queue[0]:", "        " + _drive(0.11)),
    "held in a list of the module": _M0
    + "    GLOBAL.clear()\n    GLOBAL.append(m0)\n"
    + _rounds("    if GLOBAL[0]:", "        " + _drive(0.11)),
    # The body's code rebinds the name, but not in the iteration traced:
    # the name keeps its value, in a loop and in a loop inside one that
    # does rebind it.
    "rebound only in code that does not run": _M0
    + _body(
        "a = m0",
        "for i in range(3):",
        *_IF_M0,
        *_IF_A,
        "    if NEVER:",
        f"        m0 = {_READ}",
    ),
    # After such a loop the name holds the shared result again: the next
    # loop sets it apart as the first did.
    "rebound by the second of two loops": _M0
    + _body(
        "a = m0",
        "for i in range(3):",
        *_IF_M0,
        "    if m0:",
        "        " + _drive(0.12),
        "    if NEVER:",
        f"        m0 = {_READ_8}",
    )
    + _rounds(*_IF_A),
    "rebound in the outer loop, not in the inner one's run": _M0
    + _body(
        "a = m0",
        "for i in range(2):",
        "    for j in range(2):",
        "        if m0:",
        "            " + _drive(0.14),
        "        if NEVER:",
        f"            m0 = {_READ_8}",
        "    if a:",
        "        " + _drive(0.11),
        "    sync(d, r)",
        f"    m0 = {_READ}",
        "    sync(d, r)",
    ),
    # How the function's code stores the name: a comprehension anywhere in
    # the function that uses the name for its own variable, or a generator
    # expression that reads it, changes the instruction of every store to it.
    "a comprehension before the loop uses the name": "    junk = [0 for m0 in range(2)]\n"
    + _M0
    + "    a = m0\n"
    + _rounds(*_IF_A),
    "a comprehension after the loop uses the name": _M0
    + "    a = m0\n"
    + _rounds(*_IF_A)
    + "    junk = [0 for m0 in range(2)]\n",
    "a generator expression reads the name": _M0
    + "    a = m0\n"
    + "    none = sum(1 for _ in range(2) if m0 is None)\n"
    + _rounds(*_IF_A),
    # Each loop of a function is read for itself.
    "two loops that rebind different names": _M01
    + _body(
        "a = m0",
        "b = m1",
        "for i in range(3):",
        *_IF_A,
        "    sync(d, r)",
        f"    m0 = {_READ}",
        "    sync(d, r)",
        "for i in range(3):",
        "    if b:",
        "        " + _drive(0.12),
        "    sync(d, r)",
        f"    m1 = {_READ_8}",
        "    sync(d, r)",
    ),
    # Three loops deep: two rolls are under way around the innermost.
    "three loops deep": _M0 + "    a = m0\n" + _deep(*_IF_A),
    # Two results, each under a second name, whose first names the body
    # rebinds alike: each is read on its own value in the first iteration.
    "two results rebound alike": _M01
    + _body(
        "a = m0",
        "b = m1",
        "for i in range(3):",
        *_IF_M0,
        "    if m1:",
        "        " + _drive(0.12),
        *_IF_A,
        "    sync(d, r)",
        f"    m0 = m1 = {_READ}",
        "    sync(d, r)",
        "if b:",
        "    " + _drive(0.2),
    ),
}


class _Slotted:
    __slots__ = ("v",)

    def __init__(self, v):
        self.v = v


class _Flag:
    """A property that flips a flag of the class each time it is read."""

    on = False

    @property
    def one(self):
        _Flag.on = not _Flag.on
        return 1


_GLOBAL: list[Any] = []


def _scope() -> dict[str, Any]:
    return {
        "pick": pick,
        "keep": keep,
        "collections": collections,
        "types": types,
        "Slotted": _Slotted,
        "Flag": _Flag,
        "FLAG": _Flag(),
        "GLOBAL": _GLOBAL,
        "NEVER": False,
    }


def _lower(body: str, **options) -> pulse.ScheduledKernel:
    scope = _scope()
    exec(compile(_HELPERS + _HEAD + body, "<loop entries>", "exec"), scope)  # noqa: S102
    return pulse.compile(pulse.kernel(scope["k"]), quantum_system=_DEVICE, **options).lower(
        _DEVICE.qudits[0]
    )


# A kernel with a schedule of its own is a schedule block of the kernel that
# calls it: the loop, the second holder and the value the name is given are
# inside the block, or the result comes into the block from the caller.
_BLOCK_HEAD = '@pulse.kernel(schedule="alap")\ndef inner(q):\n' + _HEAD.split("\n", 1)[1]

_IN_BLOCK = {
    "one name rebound": _BLOCK_HEAD
    + _M0
    + "    a = m0\n"
    + _rounds(*_IF_A)
    + _body("if a:", "    " + _drive(0.2))
    + "def k(q):\n    inner(q)\n",
    "two names rebound alike": _BLOCK_HEAD
    + _M0
    + _body(
        "a = m0",
        "b = m0",
        "for i in range(3):",
        *_IF_A,
        "    if b:",
        "        " + _drive(0.12),
        "    sync(d, r)",
        f"    b = m0 = {_READ}",
        "    sync(d, r)",
        "if a:",
        "    " + _drive(0.2),
    )
    + "def k(q):\n    inner(q)\n",
    "the block twice": _BLOCK_HEAD
    + _M0
    + "    a = m0\n"
    + _rounds(*_IF_A)
    + "def k(q):\n    inner(q)\n    inner(q)\n",
    "the block in a loop": _BLOCK_HEAD
    + _M0
    + "    a = m0\n"
    + _rounds(*_IF_A)
    + "def k(q):\n    for j in range(2):\n        inner(q)\n",
    "the result from the caller": '@pulse.kernel(schedule="alap")\ndef inner(d, r, m0, a):\n'
    + _rounds(*_IF_A)
    + _body("if a:", "    " + _drive(0.2))
    + _HEAD
    + _M0
    + "    inner(d, r, m0, m0)\n",
}


def _lower_block(source: str, **options) -> pulse.ScheduledKernel:
    scope = _scope()
    scope["pulse"] = pulse
    exec(compile(_HELPERS + source, "<loop entries>", "exec"), scope)  # noqa: S102
    return pulse.compile(pulse.kernel(scope["k"]), quantum_system=_DEVICE, **options).lower(
        _DEVICE.qudits[0]
    )


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# test_a_kept_loop_runs_as_the_loop_written_out
for name, body in _CASES.items():
    case(f"kept: {name}", _lower(body).mlir())
    case(f"written out: {name}", _lower(body, unroll_threshold=10**6).mlir())
# CHECK-LABEL: // CASE: kept: tested{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: tested{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: tested after the rebinding{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: tested after the rebinding{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: the second name rebound{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: the second name rebound{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: both names tested{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: both names tested{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: tested negated{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: tested negated{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: tested with another result{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: tested with another result{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: as an amplitude{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: as an amplitude{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: as a classical call's bits{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: as a classical call's bits{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: as the bits of a tested answer{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: as the bits of a tested answer{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: by a tuple assignment{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: by a tuple assignment{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: rebound by a tuple assignment{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: rebound by a tuple assignment{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: by a helper that returns its argument{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: by a helper that returns its argument{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: by a helper that returns a readout twice{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: by a helper that returns a readout twice{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: as two parameters of a helper{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: as two parameters of a helper{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: three names, two rebound apart{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: three names, two rebound apart{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: three names, two rebound alike{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: three names, two rebound alike{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: two names rebound apart{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: two names rebound apart{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: two names tested and rebound apart{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: two names tested and rebound apart{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: the inner loop rebinds{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: the inner loop rebinds{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: the outer loop rebinds{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: the outer loop rebinds{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: the second name made in the outer loop{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: the second name made in the outer loop{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: a second name at each level{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: a second name at each level{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: held in a tuple{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: held in a tuple{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: held in a list{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: held in a list{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: held in a dict{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: held in a dict{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: held in a tuple in a list{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: held in a tuple in a list{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: in a negation kept in a name{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: in a negation kept in a name{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: in a choice kept in a name{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: in a choice kept in a name{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: two names rebound apart in a nest{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: two names rebound apart in a nest{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: a name takes the rebound name's old value{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: a name takes the rebound name's old value{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: held in an object{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: held in an object{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: held in an object with slots{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: held in an object with slots{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: held in a deque{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: held in a deque{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: held in a list of the module{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: held in a list of the module{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: rebound only in code that does not run{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: rebound only in code that does not run{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: rebound by the second of two loops{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: rebound by the second of two loops{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: rebound in the outer loop, not in the inner one's run{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: rebound in the outer loop, not in the inner one's run{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: a comprehension before the loop uses the name{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: a comprehension before the loop uses the name{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: a comprehension after the loop uses the name{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: a comprehension after the loop uses the name{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: a generator expression reads the name{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: a generator expression reads the name{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: two loops that rebind different names{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: two loops that rebind different names{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: three loops deep{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: three loops deep{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept: two results rebound alike{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: written out: two results rebound alike{{$}}
# CHECK-NOT:   scf.for

# test_a_kept_loop_in_a_schedule_block_runs_as_the_loop_written_out
for name, source in _IN_BLOCK.items():
    text = _lower_block(source).mlir()
    case(f"block loop: {name}", text)
    case(f"block casts: {name}", text)
# CHECK-LABEL: // CASE: block loop: one name rebound{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: block casts: one name rebound{{$}}
# CHECK-NOT:   unrealized_conversion_cast
# CHECK-LABEL: // CASE: block loop: two names rebound alike{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: block casts: two names rebound alike{{$}}
# CHECK-NOT:   unrealized_conversion_cast
# CHECK-LABEL: // CASE: block loop: the block twice{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: block casts: the block twice{{$}}
# CHECK-NOT:   unrealized_conversion_cast
# CHECK-LABEL: // CASE: block loop: the block in a loop{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: block casts: the block in a loop{{$}}
# CHECK-NOT:   unrealized_conversion_cast
# CHECK-LABEL: // CASE: block loop: the result from the caller{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: block casts: the result from the caller{{$}}
# CHECK-NOT:   unrealized_conversion_cast


# test_a_body_that_assigns_to_a_slot_is_left_as_it_was
def slot_body(holder, slot, trips):
    return _M0 + _body(
        f"h = {holder}",
        f"for i in range({trips}):",
        f"    {slot} = m0",
        "    " + _drive(0.03),
        "    sync(d, r)",
        f"    m0 = {_READ}",
        "    sync(d, r)",
        "if m0:",
        "    " + _drive(0.3),
    )


for index, (holder, slot) in enumerate(
    [("[m0, m0]", "h[1]"), ("{'k': m0}", "h['k']"), ("[m0]", "h[0]")]
):
    case(f"slot {index} short", _lower(slot_body(holder, slot, 3)).mlir())
    case(f"slot {index} long", _lower(slot_body(holder, slot, 400)).mlir())
# CHECK-LABEL: // CASE: slot 0 short{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: slot 0 long{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: slot 1 short{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: slot 1 long{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: slot 2 short{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: slot 2 long{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for

# test_the_body_is_traced_once (the body prints as it is traced)
body = _M0 + "    a = m0\n" + _rounds("    print('traced')", *_IF_A)
case("traced once", _lower(body).mlir())
# CHECK-LABEL: // CASE: traced once{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for

# test_a_property_the_body_reads_is_read_once: read once, the flag is up,
# and the pulse of 0.3 after the loop is driven.
body = _M0 + _body(
    "a = m0",
    "for i in range(3):",
    "    amp = 0.1 + 0.01 * FLAG.one",
    "    if m0:",
    "        drive(d, square(40, amp))",
    "    sync(d, r)",
    f"    m0 = {_READ}",
    "    sync(d, r)",
    "if Flag.on:",
    "    " + _drive(0.3),
    "if a:",
    "    " + _drive(0.35),
)
_Flag.on = False
text = _lower(body).mlir()
case("property loop", text)
case("property pulse", text)
# CHECK-LABEL: // CASE: property loop{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: property pulse{{$}}
# CHECK:       3.000000e-01
# CHECK-NOT:   3.000000e-01
