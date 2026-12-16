# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where the arms of an if that end the function meet, loaded the first
time ``join_point`` is asked about such an if.

Python compiles a ``return`` that follows an ``if``/``else`` into each arm,
and an author may write the same ``return`` in an arm and after the ``if``.
Both arms then end the function, each with its own copy of the statement.
When every return the arms can reach is one statement that only reads names
and constants and builds tuples and lists of them, the arms meet where the
last copy starts: the if is traced as any if with a join, and the statement
once after it. An arm that ends at its own copy runs that copy, which does
nothing, and has then reached the join.
"""

from __future__ import annotations

from typing import Any

from .._errors import _hide
from . import _bytecode_normalize as bc
from .ir_builder import CompilationError

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide


class ReturnJoin(int):
    """The join of an if whose arms meet at the return statement they all
    end with: the index of the first instruction of its last copy. The
    tracer tells such a join by its type, so the fact lasts as long as the
    join does, wherever it is kept."""

    __slots__ = ()


_RETURN = (bc.RETURN, None)
_NOTHING = (bc.LOAD_CONST, None)

# The instructions of a return statement the arms can meet at.
_READS = frozenset(
    {bc.LOAD_FAST, bc.LOAD_CONST, bc.LOAD_GLOBAL, bc.LOAD_DEREF, bc.BUILD_TUPLE, bc.BUILD_LIST}
)
# The instructions that do not go on to the next one alone.
_FLOW = frozenset({bc.RETURN, bc.JUMP, bc.FOR_ITER, *bc._CONDITIONAL_JUMPS, *bc._ENDS})

# The kinds of return statement: one of names and constants, a return of
# nothing, one inside a for loop, one that does more than read, and a copy
# Python made, on the path of a ``break``, of the return after a loop.
_READ, _NONE, _LOOP, _MORE, _BREAK = range(5)


class Returns:
    """The returns of a function that returns a value somewhere: for each
    instruction, the forms of return statement it can reach (a bit each,
    ``reach``) and the last return it can reach (``last``); and of each
    form its kind, its length and the line of its first return."""

    __slots__ = ("kinds", "last", "reach")

    def __init__(
        self, reach: list[int], last: list[int], kinds: list[tuple[int, int, int | None]]
    ) -> None:
        self.reach = reach
        self.last = last
        self.kinds = kinds

    def join(self, branch: int, exit_node: int) -> int:
        """Where the arms of the if at *branch*, which end the function,
        meet: a ``ReturnJoin`` when every return they can reach is one
        statement of names and constants, else *exit_node*."""
        forms = self.reach[branch]
        if forms & (forms - 1) or not forms:
            return exit_node
        kind, length, _ = self.kinds[forms.bit_length() - 1]
        if kind != _READ:
            return exit_node
        return ReturnJoin(self.last[branch] - length + 1)

    def forms(self, branch: int) -> list[tuple[int, int, int | None]]:
        """(kind, length, line) of each form the if at *branch* can reach."""
        forms = self.reach[branch]
        return [self.kinds[bit] for bit in range(forms.bit_length()) if forms >> bit & 1]


def returns_apart(view: bc.DecodedCode, branch: int, none: bool = False) -> CompilationError:
    """The error for the if at ``view.instrs[branch]``, whose arms end the
    function and of which one returned a value (``_returned_arms``): a
    return they can reach inside a for loop or by a ``break``, or (*none*)
    an arm that returned no value."""
    found = returns_of(getattr(view, "base", view)).forms(branch)
    by_kind = {kind: line for kind, _, line in reversed(found)}
    if _LOOP in by_kind:
        reason = f"the return at line {by_kind[_LOOP]} is inside a for loop"
        fix = _first_found(view, branch, by_kind[_LOOP], by_kind.get(_READ))
    elif none:
        reason = "one path returns a value where another returns none"
        fix = "return a value on every path, or on none"
    else:
        # An arm leaves a loop with ``break`` for the return after it, of
        # which Python made a copy on that path: nothing the author wrote
        # differs.
        return CompilationError(
            f"an arm of the measurement-conditioned if at line {view.location(branch)[1]} "
            f"reaches the return at line {by_kind[_BREAK]}, after a for loop, by a `break`; a "
            "return of a value reached so from such an if is not supported",
            code="runtime_value",
            fix="return the value from a return the arms reach without a `break`; for a loop "
            "left when a measurement holds, keep the value of the first round whose test holds "
            "in a name, with a flag in place of the `break` (`found = False` before the loop, "
            "the test as `if ... and not found:`, setting the name and `found = True`), and "
            "return the name after the loop; the rounds after that one still run",
        )
    return CompilationError(
        f"the arms of a measurement-conditioned if end the function, and {reason}; which arm "
        "runs is known only when the program runs, so the function must return one value "
        "whichever arm runs",
        code="runtime_value",
        fix=fix,
    )


def _first_found(view: bc.DecodedCode, branch: int, inside: int | None, after: int | None) -> str:
    """How to write a loop whose if, at ``view.instrs[branch]``, returns
    at line *inside*, the function returning at line *after* past the
    loop: a name holds the value of the first round whose test held, and
    the function returns it after the loop. In the author's words where
    the source has them on lines of their own."""
    import linecache
    import re

    filename = view.location(branch)[0]

    def said(line: int | None, pattern: str) -> str | None:
        text = linecache.getline(filename, line).strip() if line else ""
        found = re.fullmatch(pattern, text)
        return found[1] if found else None

    instrs = getattr(view, "base", view).instrs
    # The if must be in a loop: an if around the loop tests no round.
    looped = any(op == bc.FOR_ITER and i < branch < arg[0] for i, (op, arg) in enumerate(instrs))
    test = said(view.location(branch)[1], r"if (.+):") if looped else None
    value = said(inside, r"return (.+)")
    other = said(after, r"return (.+)")
    if test is None or value is None or other is None:
        return (
            "keep the value of the first round whose test holds in a name, with a flag "
            "(`found = False` before the loop, the test as `if ... and not found:`, "
            "setting the name and `found = True` in place of the return), and return the "
            "name after the loop; the rounds after that one still run"
        )
    if not re.fullmatch(r"(not )?[\w.]+", test):
        test = f"({test})"
    return (
        f"keep the value of the first round whose test holds in a name, and return it after "
        f"the loop: `found = False` and `value = {other}` before the loop; "
        f"`if {test} and not found:` with `value = {value}` and `found = True` in place of "
        f"`return {value}`; `return value` after the loop. The rounds after that one still run"
    )


def returns_of(decoded: bc.DecodedCode) -> Returns:
    """The returns of the function *decoded*: one pass over its instructions
    from the last to the first, and more only for loops, whatever the
    number of its ifs and returns."""
    instrs = decoded.instrs
    positions = decoded.positions
    n = len(instrs)
    # The form of each return statement, by operation and by the type and
    # text of a constant: 0.0 and -0.0, 1 and True are different statements.
    loops = [(i, instr[1][0]) for i, instr in enumerate(instrs) if instr[0] == bc.FOR_ITER]
    bit_of: dict[Any, int] = {}
    first: list[int] = []
    lengths: list[int] = []
    form_at: dict[int, int] = {}
    at = -1
    for _ in range(instrs.count(_RETURN)):
        at = instrs.index(_RETURN, at + 1)
        k = _statement(instrs, positions, at)
        key: Any = None
        if k > 1 and instrs[at - 1] != _NOTHING:
            key = tuple([(op, type(arg), repr(arg)) for op, arg in instrs[at - k + 1 : at]])
            # A copy placed among a loop's instructions is a form of its own.
            if loops and any(start < at < end for start, end in loops):
                key = (True, key)
        bit = bit_of.get(key)
        if bit is None:
            bit = bit_of[key] = len(first)
            first.append(at)
            lengths.append(k if key is not None else 0)
        form_at[at] = 1 << bit
    reach = [0] * (n + 1)
    last = [-1] * (n + 1)
    flow = _FLOW
    before = None
    while True:
        for i in range(n - 1, -1, -1):
            op = instrs[i][0]
            if op not in flow:
                reach[i] = reach[i + 1]
                last[i] = last[i + 1]
            elif op == bc.RETURN:
                reach[i] = form_at[i]
                last[i] = i
            elif op == bc.JUMP:
                other = instrs[i][1]
                reach[i] = reach[other]
                last[i] = last[other]
            elif op not in bc._ENDS:
                other = instrs[i][1]
                if op == bc.FOR_ITER:
                    other = other[0]
                reach[i] = reach[i + 1] | reach[other]
                last[i] = max(last[i + 1], last[other])
        # A jump back to a loop's head may reach more than was known there.
        if not loops or before == (reach, last):
            break
        before = (reach[:], last[:])
    kinds: list[tuple[int, int, int | None]] = []
    for at, k in zip(first, lengths, strict=True):
        ops = {op for op, _ in instrs[at - k + 1 : at]}
        among = any(start < at < end for start, end in loops)
        if not k:
            kind = _NONE
        elif among and (bc.SWAP in ops or bc.POP_TOP in ops):
            # The statement drops the loop's iterator: after reading the
            # value, or before loading a constant.
            kind = _LOOP
        elif not ops <= _READS:
            kind = _MORE
        else:
            kind = _BREAK if among else _READ
        kinds.append((kind, k, decoded.location(at)[1]))
    return Returns(reach, last, kinds)


# How many instructions the return statement that ends at index *r* is:
# the return and those before it within the statement's source span.
def _statement(instrs: Any, positions: Any, r: int) -> int:
    span = positions[r]
    if span is None or None in span:
        return 1
    start, end = (span[0], span[2]), (span[1], span[3])
    k = 1
    while k <= r:
        at = positions[r - k]
        if at is None or None in at or (at[0], at[2]) < start or (at[1], at[3]) > end:
            break
        # Another copy of the statement, just before this one.
        if instrs[r - k][0] == bc.RETURN:
            break
        k += 1
    return k
