# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A kept loop whose body rebinds a name of a value that is held elsewhere
too as the loop begins (under a second name, in a list, in a condition kept
in a name) is the program Python runs: the other holder keeps the value it
had before the loop, and two names of one value that the body rebinds to
different values are carried apart.

Each kernel is compiled with the loop kept (the default) and written out
(``unroll_threshold=10**6``). The two must simulate alike from ``|+>``, and
where the kept loop exports, its events must drive what plain Python drives
for every sequence of readout outcomes.

Which names enter the loop on a value of their own is settled before the
body is traced, so the body is traced as often as without it: once.

Three kinds of test are here. Most compile a program that was wrong, or
was refused, before the fix, and fail without it. Some read
``kernel/_loop_entries.py`` itself (how many names a compile sets apart,
what is read from a body's code and how often, a trace function set while
that module is first imported) and have nothing to run against without it. The
rest are guards: they pass without the fix as well, and hold what was
right, or is left as it was:

- ``test_a_kept_loop_runs_as_the_loop_written_out`` for "tested after the
  rebinding" and "rebound only in code that does not run";
- ``test_an_unused_second_holder_changes_nothing``;
- ``test_the_body_is_traced_once``;
- ``test_a_loop_that_is_written_out_after_all_is_the_written_out_loop``;
- ``test_a_trace_function_that_reads_the_locals_of_frames_changes_no_program`` with
  no trace function, or with one set while a kernel is compiled;
- what ``test_a_body_that_assigns_to_a_slot_is_left_as_it_was`` asserts of
  the program (its count of names set apart reads the module).

The checks of the program's text (names rebound alike or in one arm, names
a loop left on one value, the link, nothing standing for a value, a list or
tuple the body makes, a name the body left alone) are in
``test/Python/loop_entries.py``; that a kept loop stays a loop, and a
property the body reads is read once, in ``test/Python/loop_entries_kept.py``.
"""

from __future__ import annotations

import collections
import hashlib
import json
import os
import re
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.kernel import _loop_entries
from cudaq_pulse.quantum_systems import PhysicalQudit

from tests._ir import python_ir

_DEVICE = pulse.quantum_system(
    name="one",
    qudits={0: PhysicalQudit(0, 5.0e9, 0.0, 0.0, anharmonicity_hz=-2.0e8)},
    clock_ghz=2.0,
)
_PLUS = np.array([1, 1]) / np.sqrt(2)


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


def _mlir(low: pulse.ScheduledKernel) -> str:
    text = low.mlir()
    return re.sub(r" loc\([^)]*\)", "", text[text.index("func.func") :])


def _branches(low: pulse.ScheduledKernel) -> dict[tuple[int, ...], float]:
    found: dict[tuple[int, ...], float] = {}
    for branch in pulse.simulate(low, initial_state=_PLUS, levels=2).branches:
        key = tuple(branch.levels)
        found[key] = found.get(key, 0.0) + float(branch.probability)
    return found


class _MoreOutcomesError(Exception):
    pass


def _python_drives(body: str) -> dict[str, list[float]] | None:
    """What the kernel drives as plain Python, for each sequence of readout
    outcomes: the amplitudes, sorted, by the (readout amplitude, outcome)
    pairs in order. None if it calls a classical function."""
    if ".submit(" in body:
        return None
    seen: list[tuple[float, int]] = []
    drives: list[float] = []
    given: list[int] = []

    def readout(line, amplitude):
        if len(seen) == len(given):
            raise _MoreOutcomesError
        outcome = given[len(seen)]
        seen.append((amplitude, outcome))
        return bool(outcome)

    scope = _scope() | {
        "readout": readout,
        "drive": lambda line, amplitude: drives.append(amplitude),
        "square": lambda duration, amplitude: round(amplitude, 6),
        "sync": lambda *lines: None,
        "get_drive_line": lambda q: None,
        "get_readout_line": lambda q: None,
    }
    exec(compile(_HELPERS + _HEAD + body, "<loop entries>", "exec"), scope)  # noqa: S102
    table = {}
    pending: list[list[int]] = [[]]
    while pending:
        given = pending.pop()
        seen.clear()
        drives.clear()
        try:
            scope["k"](None)
        except _MoreOutcomesError:
            pending += [[*given, 0], [*given, 1]]
            continue
        table[repr(seen)] = sorted(drives)
    return table


def _exported_drives(low: pulse.ScheduledKernel) -> dict[str, list[float]] | None:
    """The table of ``_python_drives`` read from the export's events, or None
    if the program does not export or tests more than single readouts."""
    try:
        events = low.export_to_controller()["events"]
    except (pulse.PulseError, TypeError):
        return None
    events = [e for e in events if e["kind"] in ("readout", "drive")]
    for event in events:
        for condition in event["conditions"]:
            if condition["test"] != "is_set" or len(condition["readouts"]) != 1:
                return None
            if condition["answers"]:
                return None
    table: dict[str, list[float]] = {}

    def walk(at, outcomes, seen, drives):
        for index in range(at, len(events)):
            event = events[index]
            if not all(outcomes.get(c["readouts"][0]) is c["arm"] for c in event["conditions"]):
                continue
            amplitude = round(event["amplitude"]["re"], 6)
            if event["kind"] == "readout":
                for outcome in (0, 1):
                    walk(
                        index + 1,
                        {**outcomes, event["index"]: bool(outcome)},
                        [*seen, (amplitude, outcome)],
                        list(drives),
                    )
                return
            # Pulses of one amplitude that follow each other are one event.
            drives.extend([amplitude] * max(1, event["duration_cycles"] // 40))
        assert table.setdefault(repr(seen), sorted(drives)) == sorted(drives)

    walk(0, {}, [], [])
    return table


@pytest.mark.parametrize("name", list(_CASES))
def test_a_kept_loop_runs_as_the_loop_written_out(name):
    body = _CASES[name]
    kept = _lower(body)
    written = _lower(body, unroll_threshold=10**6)
    expected = _branches(written)
    found = _branches(kept)
    assert found.keys() == expected.keys()
    assert all(found[key] == pytest.approx(expected[key], abs=1e-9) for key in expected)
    python = _python_drives(body)
    if python is not None:
        assert _exported_drives(written) in (python, None)
        assert _exported_drives(kept) in (python, None)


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


@pytest.mark.parametrize("name", list(_IN_BLOCK))
def test_a_kept_loop_in_a_schedule_block_runs_as_the_loop_written_out(name):
    kept = _lower_block(_IN_BLOCK[name])
    written = _lower_block(_IN_BLOCK[name], unroll_threshold=10**6)
    expected = _branches(written)
    found = _branches(kept)
    assert found.keys() == expected.keys()
    assert all(found[key] == pytest.approx(expected[key], abs=1e-9) for key in expected)


@pytest.mark.parametrize("name", ["tested", "tested after the rebinding", "held in a list"])
def test_a_kept_loop_exports_what_python_drives(name):
    body = _CASES[name]
    assert _exported_drives(_lower(body)) == _python_drives(body)


# The names that need no value of their own compile as they did.
_PLAIN = _M0 + _rounds(*_IF_M0)


@pytest.mark.parametrize(
    "lines",
    [
        "    a = m0\n",  # a second name that is not used
        "    t = [m0]\n",  # a list that is not read
        "    t = [1, 2]\n    u = {'a': (3, 4)}\n",  # lists and dicts of other things
    ],
)
def test_an_unused_second_holder_changes_nothing(lines):
    plain = _lower(_PLAIN)
    held = _lower(_M0 + lines + _rounds(*_IF_M0))
    assert _mlir(held) == _mlir(plain)
    assert held.metrics.op_count == plain.metrics.op_count


def test_the_trace_gives_the_rebound_name_a_value_of_its_own():
    scope: dict[str, Any] = {}
    exec(compile(_HEAD + _CASES["tested"], "<loop entries>", "exec"), scope)  # noqa: S102
    ir = python_ir(pulse.kernel(scope["k"]), _DEVICE.qudits[0])
    readout = next(op for op in ir.ops if op.kind == "pulse.readout")
    result = readout.results[2]
    loops = [op for op in ir.ops if op.kind == "scf.for"]
    ends = [op for op in ir.ops if op.kind == "scf.for_end"]
    # A loop of no iterations carries the result; the kept loop carries that
    # loop's result, and its if tests the result itself.
    assert [op.attrs["ub"] for op in loops] == [0, 3]
    assert len(ends[0].operands) == 1 and ends[0].operands[0] is result
    own = ends[0].results[0]
    assert any(value is own for value in ends[1].operands)
    assert not any(value is result for value in ends[1].operands)
    test = next(op for op in ir.ops if op.kind == "scf.if")
    assert test.operands[0] is result


# How many names a compile gives a value of their own: one record each, and
# one more once its loop has been traced.
def _own_values(body: str, monkeypatch) -> int:
    stand_in = _loop_entries._stand_in
    served = _loop_entries._served
    seen = []
    done = []

    def counting(builder, value):
        seen.append(value)
        return stand_in(builder, value)

    def serving(builder, own, value, twin=None):
        done.append(own)
        return served(builder, own, value, twin)

    monkeypatch.setattr(_loop_entries, "_stand_in", counting)
    monkeypatch.setattr(_loop_entries, "_served", serving)
    try:
        _lower(body)
    except (RuntimeError, ValueError):
        pass  # a carried waveform does not schedule
    monkeypatch.undo()
    assert not _loop_entries._AROUND
    assert len(done) == len(seen)
    return len(seen)


_NEST = _body(
    "for i in range(2):",
    "    for j in range(2):",
    "        if m0:",
    "            " + _drive(0.11),
    "        sync(d, r)",
    f"        m0 = {_READ}",
    "        sync(d, r)",
)


@pytest.mark.parametrize(
    ("body", "count"),
    [
        # A result only its name holds enters as it is, in a nest too, and
        # whatever else the locals hold.
        (_PLAIN, 0),
        (_M0 + _NEST, 0),
        (_M0 + _deep(*_IF_M0), 0),
        (_M0 + "    t = [1, 2]\n    u = {'a': (3, 4)}\n" + _rounds(*_IF_M0), 0),
        # Of the holders of one result, the names the body's code stores.
        (_CASES["tested"], 1),
        (_CASES["two names rebound apart"], 2),
        (_CASES["three names, two rebound apart"], 2),
        (_CASES["held in an object with slots"], 1),
        (_CASES["rebound only in code that does not run"], 1),
        # Each loop of a nest whose code stores the name.
        (_M0 + "    a = m0\n" + _NEST, 2),
        (_CASES["three loops deep"], 3),
        # Whichever instruction stores the name.
        (_CASES["a comprehension before the loop uses the name"], 1),
        (_CASES["a generator expression reads the name"], 1),
        # A name of another result than the shared one enters as it is.
        (_M01 + "    a = m0\n" + _rounds("    if a:", "        m1 = m0"), 1),
        # Two names of a waveform enter as they are.
        (
            _M0
            + _body(
                "w = square(40, 0.2)",
                "v = w",
                "for i in range(3):",
                "    v = wf_scale(v, 0.5)",
                "    w = wf_scale(w, 0.8)",
                "    drive(d, w)",
            ),
            0,
        ),
    ],
)
def test_the_names_that_enter_on_a_value_of_their_own(body, count, monkeypatch):
    assert _own_values(body, monkeypatch) == count


# A body that assigns to a slot of a list or a dict is left as it was: the
# loop stays kept, whatever its length, and no name gets a value of its own.
@pytest.mark.parametrize(
    ("holder", "slot"), [("[m0, m0]", "h[1]"), ("{'k': m0}", "h['k']"), ("[m0]", "h[0]")]
)
def test_a_body_that_assigns_to_a_slot_is_left_as_it_was(holder, slot, monkeypatch):
    def body(trips):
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

    assert _own_values(body(3), monkeypatch) == 0
    short, long = _lower(body(3)), _lower(body(400))
    assert long.metrics.op_count == short.metrics.op_count
    assert _exported_drives(_lower(body(3), unroll_threshold=10**6)) == _python_drives(body(3))


# The body is traced once: code of the host it runs, runs once.
def test_the_body_is_traced_once(capsys):
    body = _M0 + "    a = m0\n" + _rounds("    print('traced')", *_IF_A)
    _lower(body)
    assert capsys.readouterr().out.count("traced") == 1


def test_a_loop_that_is_written_out_after_all_is_the_written_out_loop():
    # The count makes every iteration differ: the loop does not roll, and
    # the name that was given a value of its own holds the result again.
    body = _M0 + _body(
        "a = m0",
        "n = 0",
        "for i in range(3):",
        "    n = n + 1",
        *_IF_A,
        *_IF_M0,
        "    sync(d, r)",
        f"    m0 = {_READ}",
        "    sync(d, r)",
        "if m0:",
        "    " + _drive(0.2),
    )
    kept = _lower(body)
    assert _mlir(kept) == _mlir(_lower(body, unroll_threshold=10**6))
    assert _exported_drives(kept) == _python_drives(body)


def test_the_loop_s_own_variable_is_not_looked_at(monkeypatch):
    names = []
    body = _loop_entries._body

    def recording(prog, for_idx, exit_idx):
        found = body(prog, for_idx, exit_idx)
        names.append(found[0])
        return found

    # A kernel of its own, so that no other test has read its loop.
    text = _M0 + "    a = m0\n" + _rounds("    if a:", "        " + _drive(0.1357))
    monkeypatch.setattr(_loop_entries, "_body", recording)
    _lower(text)
    assert names == [("m0",)]


def test_a_body_s_code_is_read_once(monkeypatch):
    read = []
    body = _loop_entries._body

    def recording(prog, for_idx, exit_idx):
        read.append(for_idx)
        return body(prog, for_idx, exit_idx)

    # A kernel of its own, so that no other test has read its loops: two,
    # each read once however often the kernel is compiled.
    loop = _rounds("    if a:", "        " + _drive(0.1234))
    text = _M0 + "    a = m0\n" + loop + loop
    monkeypatch.setattr(_loop_entries, "_body", recording)
    _lower(text)
    _lower(text)
    assert len(read) == 2 and read[0] != read[1]


# A trace or profile function (a debugger's, a profiler's) that reads or
# keeps the locals of the frames that run holds references of its own. What
# it holds while this code is first imported, or while a kernel is compiled,
# must not change which names enter a loop on a value of their own once it
# is unset, nor the program while it is set: each program is the one
# compiled here, with no such function set. Each case is a process of its
# own.
_TRACED = """
import hashlib, importlib, json, sys, threading
import cudaq_pulse

kind, when = sys.argv[1:]
kept = []

def reads_locals(frame, event, arg):
    frame.f_locals
    return reads_locals

def keeps_frames(frame, event, arg):
    kept.append(frame)
    kept.append(dict(frame.f_locals))
    return keeps_frames

def profiles(frame, event, arg):
    frame.f_locals

def start():
    if kind == "profile":
        sys.setprofile(profiles)
    elif kind == "stepper":
        import bdb

        class Stepper(bdb.Bdb):
            def user_line(self, frame):
                frame.f_locals

        stepper = Stepper()
        stepper.reset()
        stepper.set_step()
        sys.settrace(stepper.trace_dispatch)
    else:
        sys.settrace(keeps_frames if kind == "frames" else reads_locals)

def stop():
    sys.settrace(None)
    sys.setprofile(None)

def first_import():
    # The modules it imports are loaded first, so that the trace function
    # sees the import of this one module (see _IMPORTED_FIRST).
    for name in ("_bytecode_normalize", "_emitter", "ir_builder", "packed_ir_builder"):
        importlib.import_module("cudaq_pulse.kernel." + name)
    start()
    importlib.import_module("cudaq_pulse.kernel._loop_entries")
    stop()

if when == "import":
    first_import()
elif when == "import in another thread":
    thread = threading.Thread(target=first_import)
    thread.start()
    thread.join()
import tests.kernel.test_loop_entries as t

def programs():
    return {name: hashlib.sha256(t._mlir(t._lower(body)).encode()).hexdigest()
            for name, body in t._TRACED_CASES.items()}

if when == "second compile":
    programs()
elif when == "first compile":
    start()
    programs()
    stop()
if when in ("compile", "second compile"):
    start()
found = programs()
stop()
print(json.dumps(found))
"""
# _IMPORTED_FIRST: CPython 3.12.0 to 3.12.9 give the variables of a
# comprehension at the top of a module None where a trace function reads the
# module's locals while the comprehension runs ("RuntimeWarning: assigning
# None to unbound local"), and the tracer's modules build three of their
# tables that way: imported under such a trace function there, they hold
# wrong tables and a compile fails with "unknown pulse op". 3.12.10 and later
# read the locals without changing them. This module has no such statement,
# and its import is what these cases are about.
_TRACED_CASES = {
    "a second name": _CASES["tested"],
    "a list": _CASES["held in a list"],
    "three loops deep": _CASES["three loops deep"],
    "no other holder": _PLAIN,
    "no other holder, three loops deep": _M0 + _deep(*_IF_M0),
}


# CPython 3.13.0 to 3.13.2 end with a segmentation fault where a trace
# function makes a dict of ``frame.f_locals`` while an inlined comprehension
# runs over a name that is also a cell of its function (the comprehension's
# value is where the cell is, and the interpreter reads it as the cell). A
# compile runs such a function, ``Kernel._specialize``; 3.13.3 reads it.
_F_LOCALS_ENDS_THE_PROCESS = pytest.mark.skipif(
    (3, 13) <= sys.version_info < (3, 13, 3),
    reason="CPython 3.13.0 to 3.13.2: dict(frame.f_locals) of a frame whose comprehension "
    "runs over a name that is also a cell ends the process",
)


@pytest.mark.parametrize(
    ("kind", "when"),
    [
        ("none", "never"),
        ("trace", "import"),
        ("trace", "import in another thread"),
        ("trace", "compile"),
        ("trace", "second compile"),
        ("profile", "import"),
        ("profile", "compile"),
        ("stepper", "import"),
        ("frames", "import"),
        pytest.param("frames", "compile", marks=_F_LOCALS_ENDS_THE_PROCESS),
        pytest.param("frames", "first compile", marks=_F_LOCALS_ENDS_THE_PROCESS),
    ],
)
def test_a_trace_function_that_reads_the_locals_of_frames_changes_no_program(kind, when):
    root = Path(__file__).resolve().parents[2]
    run = subprocess.run(  # noqa: S603
        [sys.executable, "-c", _TRACED, kind, when],
        cwd=root,
        env=dict(os.environ, PYTHONPATH=os.pathsep.join([str(root), *sys.path])),
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert run.returncode == 0, run.stderr
    found = json.loads(run.stdout.splitlines()[-1])
    for name, body in _TRACED_CASES.items():
        assert found[name] == hashlib.sha256(_mlir(_lower(body)).encode()).hexdigest(), name
