# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sites over time: where the qudits sit while a scheduled program runs.

While a kernel is traced, ``_sites`` follows where each qudit that can be
moved sits in the order the kernel is written, and a statement whose
meaning depends on it (the reach of a zone line's drive) takes it from
there. The schedule then gives every op a time. This module reads the
scheduled program once and confirms that it runs as written:

1. In transit, nothing reaches the qudit: no drive or readout whose reach
   holds a qudit may overlap a move of it, in any round of the loops around
   either, unless its line says it reaches moving qudits. Waits and tone
   changes may.
2. A site holds one qudit at a time: a qudit's arrival at a site ends no
   sooner than the departure of the qudit that sat there before.
3. One qudit's moves run in the order they are written: each ends before
   the next one of the same qudit starts.
4. A zone line's drive or readout reaches what it reached as written: a
   move of one of the line's candidates into or out of the zone runs, in
   time, on the side of it it is written on; and a move that carries a
   qudit it reaches from a site back to the same site does not overlap it
   (rule 1).

``segments`` then gives, for one run (the arm each measured if takes),
where the qudits rest and which are carried over time, read lazily.

A move written in a kept loop is checked by walking the loop's body once:
the tracer keeps a loop rolled only when each round begins where the first
one does, so the rounds differ only in their times, which every check here
takes into account (an op's start in the first round and its shift per
round). Ops in the two arms of a measured ``if`` never run together and
are not compared. A message gives the times of the first two executions
found that break the rule, which may be in a later round than the first.

Two refusals are conservative: a move that leaves a site that depends on
the path (``ANY_SITE``) is taken to leave every site some move arrives at
(rule 2) and to leave the zone of every zone line (rule 4), even where it
is outside them on every path; and a zone line's reach, given per path
without the outcomes that select each, makes rule 4 order every move of a
candidate into or out of the zone.

The scheduled program is read as ``PulseModule.site_tree`` gives it, with
the moves in it:

- ``("move", number, line, -1, start, duration, shifts, variable, qudits,
  from_sites, to_sites)``: the eight fields every timed op has, then the
  qudits moved, the sites they leave (``_sites.ANY_SITE`` where that depends
  on the path the program took) and the sites they reach;
- a drive or readout of a zone line carries its reach as a ninth field: one
  tuple of qudits per distinct set of sites the paths hold at that point.

Lines are ``(role, qudits[, name])``. The module is loaded only for a
program that moves qudits; nothing else reads it.
"""

from __future__ import annotations

import bisect
import heapq
import itertools
import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any

from ._errors import CompilationError, InternalError, UnsupportedError, _hide
from ._sites import ANY_SITE

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

__all__ = ["ZoneLine", "check", "confirm", "segments"]


class ZoneLine:
    """What the check needs of a zone line: the zone's name, its sites, and
    the line's candidates (the qudits it can reach)."""

    __slots__ = ("candidates", "name", "sites")

    def __init__(self, name: str, sites: Iterable[int], candidates: Iterable[int]) -> None:
        self.name = name
        self.sites = frozenset(sites)
        self.candidates = frozenset(candidates)


class _Op:
    """One op of the scheduled program as the checks see it: its start and
    end in the first round of the loops around it and the start's shift per
    round of each, ``path`` the loops around it ((loop, 0, rounds),
    outermost first, the form ``_idle_windows._overlap`` reads), ``arms``
    the (branch, arm, loops around the branch) around it, and ``order`` its
    place in the program as written."""

    __slots__ = (
        "arms",
        "end",
        "from_sites",
        "kind",
        "line",
        "order",
        "path",
        "qudits",
        "reach",
        "shifts",
        "start",
        "to_sites",
        "tone",
    )

    def __init__(
        self,
        kind: str,
        line: int,
        tone: int,
        start: int,
        end: int,
        shifts: tuple[int, ...],
        path: tuple[tuple[int, int, int], ...],
        arms: tuple[tuple[int, int, int], ...],
        order: int,
    ) -> None:
        self.kind = kind
        self.line = line
        self.tone = tone
        self.start = start
        self.end = end
        self.shifts = shifts
        self.path = path
        self.arms = arms
        self.order = order
        self.qudits: tuple[int, ...] = ()
        self.from_sites: tuple[int, ...] = ()
        self.to_sites: tuple[int, ...] = ()
        self.reach: tuple[tuple[int, ...], ...] | None = None


class _Line:
    __slots__ = ("name", "qudits", "role")

    def __init__(self, entry: Sequence[Any]) -> None:
        self.role = str(entry[0])
        held = entry[1]
        self.qudits: tuple[int, ...]
        if self.role == "move":
            # A move line reaches no qudit: (role, its index among the
            # control system's move lines[, name]).
            self.qudits = ()
        elif isinstance(held, int):
            self.qudits = (held,) if held >= 0 else ()
        else:
            self.qudits = tuple(q for q in held if q >= 0)
        if len(entry) > 2 and entry[2]:
            self.name = repr(str(entry[2]))
        elif self.role == "move":
            self.name = "the move line"
        elif self.qudits:
            self.name = f"the {self.role} line of qudit {self.qudits[0]}"
        else:
            self.name = f"a {self.role} line"


def _apart(a: _Op, b: _Op) -> int:
    """0 when *a* and *b* can run in one round of the loops around them;
    else they lie in the two arms of one branch, which only runs both in
    different rounds of the loops around it: how many loops those are."""
    if not a.arms or not b.arms:
        return 0
    mine = {branch: (arm, depth) for branch, arm, depth in a.arms}
    for branch, arm, depth in b.arms:
        other = mine.get(branch)
        if other is not None and other[0] != arm:
            return depth + 1
    return 0


def _clash(a: _Op, b: _Op) -> tuple[int, int, int, int] | None:
    """An execution of *a* and one of *b* that overlap and can run
    together, over every round of the loops around them: their (start,
    end, start, end); None when there is none. Where the rounds are too
    many to search, the first rounds' times stand for them."""
    apart = _apart(a, b) - 1
    if apart == 0:
        # Both arms of a branch outside every loop: never both.
        return None
    # Per loop, outermost first, the terms (shift, least, most, depth, of)
    # of a's start less b's start: "both", the difference of their rounds
    # in a loop that holds both with one shift; "a" or "b", one's round.
    terms: list[tuple[int, int, int, int, str]] = []
    shared = True
    for depth in range(max(len(a.path), len(b.path))):
        mine = a.path[depth] if depth < len(a.path) else None
        other = b.path[depth] if depth < len(b.path) else None
        shared = shared and mine is not None and other is not None and mine[0] == other[0]
        if shared and a.shifts[depth] == b.shifts[depth]:
            assert mine is not None
            terms.append((a.shifts[depth], 1 - mine[2], mine[2] - 1, depth, "both"))
            continue
        if depth < apart:
            # Rounds that cannot be told apart: as if any could meet.
            apart = -1
        if mine is not None:
            terms.append((a.shifts[depth], 0, mine[2] - 1, depth, "a"))
        if other is not None:
            terms.append((b.shifts[depth], 1 - other[2], 0, depth, "b"))
    low, high = a.start - a.end, b.end - b.start
    tries: list[list[tuple[int, int, int, int, str]]] = []
    if apart < 0:
        tries.append(terms)
    else:
        # In the loops around the branch, the rounds differ in one at least.
        # (The loops outside the one they differ in: the same round, 0.)
        for depth in range(apart):
            shift, least, most, _, _ = next(t for t in terms if t[3] == depth)
            rest = [t for t in terms if t[3] > depth]
            for lo, hi in ((least, -1), (1, most)):
                if lo <= hi:
                    tries.append([*rest, (shift, lo, hi, depth, "both")])
    for chosen in tries:
        found = _search(a.start - b.start, sorted(chosen, reverse=True), low, high)
        if found is None:
            continue
        rounds_a = [0] * len(a.path)
        rounds_b = [0] * len(b.path)
        for (_, _, _, depth, of), m in found:
            if of == "both":
                rounds_b[depth] = max(0, -m)
                rounds_a[depth] = rounds_b[depth] + m
            elif of == "a":
                rounds_a[depth] = m
            else:
                rounds_b[depth] = -m
        at_a = a.start + sum(k * x for k, x in zip(rounds_a, a.shifts, strict=True))
        at_b = b.start + sum(k * x for k, x in zip(rounds_b, b.shifts, strict=True))
        return at_a, at_a + a.end - a.start, at_b, at_b + b.end - b.start
    return None


def _search(
    offset: int, terms: list[tuple[int, int, int, int, str]], low: int, high: int
) -> list[Any] | None:
    """Whole m per term (shift, least, most, ...) with ``offset + sum(m *
    shift)`` strictly between *low* and *high*: the terms with their m, or
    None. Terms of no shift take their least m. Past 4096 choices of one
    term, its first choice stands for the rest (a clash is assumed)."""
    if not terms:
        return [] if low < offset < high else None
    term, rest = terms[0], terms[1:]
    step, least, most = term[0], term[1], term[2]
    if step <= 0:
        found = _search(offset, rest, low, high)
        return None if found is None else [(term, least), *found]
    under = sum(min(t[0] * t[1], t[0] * t[2]) for t in rest)
    over = sum(max(t[0] * t[1], t[0] * t[2]) for t in rest)
    first = max(least, (low - over - offset) // step + 1)
    last = min(most, -((offset + under - high) // step) - 1)
    if first > last:
        return None
    if last - first > 4096:
        return [(term, first), *((t, t[1]) for t in rest)]
    for m in range(first, last + 1):
        found = _search(offset + m * step, rest, low, high)
        if found is not None:
            return [(term, m), *found]
    return None


def _shared(a: _Op, b: _Op) -> int:
    """How many loops, outermost first, hold both."""
    n = 0
    for x, y in zip(a.path, b.path, strict=False):
        if x[0] != y[0]:
            break
        n += 1
    return n


def _slack(a: _Op, b: _Op, carried: int | None, at_end: bool) -> tuple[int, int, int]:
    """The least, over the executions of *a* and *b* in which *a* comes
    just before *b* as written, of the time from *a*'s end to *b*'s start
    (or to *b*'s end with *at_end*), with those two times: (least, a's end,
    b's start or end). With *carried* None they run in the same round of
    every loop that holds both; with *carried* = d, *b* runs in the round
    after *a*'s of the loop at depth d (and in the same round of the loops
    outside it). An execution of *a* in a loop that does not hold *b*
    comes before *b* in its last round; one of *b* in a loop that does not
    hold *a*, in its first."""
    at_a = a.end
    at_b = b.end if at_end else b.start
    shared = _shared(a, b)
    for depth, (_, _, rounds) in enumerate(a.path):
        sa = a.shifts[depth]
        last = rounds - 1
        if depth >= shared or (carried is not None and depth > carried):
            at_a += sa * last
            continue
        sb = b.shifts[depth]
        if carried is not None and depth == carried:
            # b in round i + 1, a in round i, for i in 0 .. rounds - 2.
            i = rounds - 2 if sb < sa else 0
            at_a += sa * i
            at_b += sb * (i + 1)
        else:
            i = last if sb < sa else 0
            at_a += sa * i
            at_b += sb * i
    return at_b - at_a, at_a, at_b


def _flatten(tree: list[Any]) -> tuple[list[_Op], list[Any]]:
    """The ops of *tree* that the checks read (drives, readouts, moves), in
    program order, and the tree again with each replaced by its ``_Op``
    (loops and branches kept), for the walk in program order. Ops in a loop
    of no round never run and are left out. A program that moves qudits
    and has an op whose time is known only when it runs (a move itself
    among them) is refused."""
    ops: list[_Op] = []
    counter = [0]
    unknown: list[str] = []

    def walk(
        nodes: list[Any],
        path: tuple[tuple[int, int, int], ...],
        arms: tuple[tuple[int, int, int], ...],
    ) -> list[Any]:
        out: list[Any] = []
        for node in nodes:
            kind = node[0]
            if kind == "for":
                rounds = int(node[1])
                counter[0] += 1
                loop = counter[0]
                if rounds > 0:
                    body = walk(node[2], (*path, (loop, 0, rounds)), arms)
                    out.append(("for", rounds, body, len(path), loop))
            elif kind == "if":
                counter[0] += 1
                branch = counter[0]
                then = walk(node[1], path, (*arms, (branch, 0, len(path))))
                other = walk(node[2], path, (*arms, (branch, 1, len(path))))
                out.append(("if", then, other))
            elif kind in ("sync", "answer"):
                continue
            else:
                start, duration, shifts, variable = node[4], node[5], node[6], node[7]
                if start is None or duration is None or None in shifts or variable:
                    unknown.append(kind)
                    continue
                if kind not in ("drive", "readout", "move"):
                    continue
                op = _Op(
                    kind,
                    int(node[2]),
                    int(node[3]),
                    int(start),
                    int(start) + int(duration),
                    tuple(int(s) for s in shifts),
                    path,
                    arms,
                    len(ops),
                )
                if kind == "move":
                    op.qudits = tuple(node[8])
                    op.from_sites = tuple(node[9])
                    op.to_sites = tuple(node[10])
                elif len(node) > 8 and node[8] is not None:
                    op.reach = tuple(tuple(r) for r in node[8])
                ops.append(op)
                out.append(op)
        return out

    ordered = walk(tree, (), ())
    if "move" in unknown:
        raise UnsupportedError(
            "a move whose time the schedule does not give (its start, length, or start "
            "in each round of the loops around it is not known): a move needs them known "
            "when the program is compiled, in every round"
        )
    if unknown and any(op.kind == "move" for op in ops):
        raise UnsupportedError(
            "a program that moves qudits needs the time of each of its ops known when it "
            "is compiled; this one has an op whose time or length is known only when the "
            "program runs"
        )
    return ops, ordered


class _Key:
    """The ops of one key (a qudit, a site, a zone line) met so far as
    written: the latest group of each class, and the class met last
    (None after branches that end on different ones)."""

    __slots__ = ("last", "recent")

    def __init__(self) -> None:
        self.last: dict[str, list[tuple[_Op, int | None]]] = {}
        self.recent: str | None = ""

    def copy(self) -> _Key:
        other = _Key()
        other.last = {cls: list(items) for cls, items in self.last.items()}
        other.recent = self.recent
        return other


# For each kind of key: which earlier class must end before a later class
# starts ("start") or ends ("end"). A class that must follow itself is a
# chain: its group is the latest op alone.
_RULES: dict[str, dict[tuple[str, str], str]] = {
    # 3: one qudit's moves in the order written.
    "qudit": {("move", "move"): "start"},
    # 4: a zone line's drive or readout and the moves into or out of its
    # zone.
    "zone": {("reach", "move"): "start", ("move", "reach"): "start"},
    # 2: an arrival ends no sooner than the departure before it.
    "site": {("leave", "arrive"): "end"},
}
_CHAINS = frozenset({("qudit", "move")})


def _pairs(
    tree: list[Any], keys_of: Any
) -> list[tuple[_Op, _Op, int | None, str, tuple[Any, ...]]]:
    """Each pair (a, b, carried, need, key) of ops that the rules order: a
    written before b, with no op of a's class of the key between them as
    written (a group of one class is ordered with the group before and the
    group after it, so every op is compared with its neighbours only)."""
    found: dict[tuple[int, int, int | None, tuple[Any, ...]], Any] = {}

    def meet(state: dict[tuple[Any, ...], _Key], op: _Op) -> None:
        for key, cls in keys_of(op):
            held = state.get(key)
            if held is None:
                held = state[key] = _Key()
            rules = _RULES[key[0]]
            for earlier, items in held.last.items():
                need = rules.get((earlier, cls))
                if need is None:
                    continue
                for a, carried in items:
                    if a is op and carried is None:
                        continue
                    found.setdefault((a.order, op.order, carried, key), (a, op, carried, need, key))
            if (key[0], cls) in _CHAINS or (held.recent is not None and held.recent != cls):
                held.last[cls] = [(op, None)]
            else:
                held.last.setdefault(cls, []).append((op, None))
            held.recent = cls

    def walk(nodes: list[Any], state: dict[tuple[Any, ...], _Key]) -> dict[tuple[Any, ...], _Key]:
        for node in nodes:
            if node.__class__ is _Op:
                meet(state, node)
            elif node[0] == "for":
                _, rounds, body, depth, loop = node
                entry = {key: held.copy() for key, held in state.items()}
                state = walk(body, entry)
                if rounds > 1:
                    # The next round begins where this one ends: what its
                    # ops meet first was met a round earlier.
                    again: dict[tuple[Any, ...], _Key] = {}
                    for key, held in state.items():
                        moved = held.copy()
                        for cls, items in moved.last.items():
                            moved.last[cls] = [
                                (
                                    op,
                                    depth if _holds(op, depth, loop) else carried,
                                )
                                for op, carried in items
                            ]
                        again[key] = moved
                    state = walk(body, again)
                    # After the loop, its ops are met in its last round.
                    for held in state.values():
                        for cls, items in held.last.items():
                            held.last[cls] = [
                                (op, None if _holds(op, depth, loop) else carried)
                                for op, carried in items
                            ]
            else:
                _, then, other = node
                a = walk(then, {key: held.copy() for key, held in state.items()})
                b = walk(other, {key: held.copy() for key, held in state.items()})
                merged: dict[tuple[Any, ...], _Key] = {}
                for key in a.keys() | b.keys():
                    x, y = a.get(key), b.get(key)
                    if x is None or y is None:
                        held = (x or y).copy()  # type: ignore[union-attr]
                        held.recent = None
                        merged[key] = held
                        continue
                    held = _Key()
                    for cls in x.last.keys() | y.last.keys():
                        items = list(x.last.get(cls, ()))
                        seen = {id(op) for op, _ in items}
                        items += [item for item in y.last.get(cls, ()) if id(item[0]) not in seen]
                        held.last[cls] = items
                    held.recent = x.recent if x.recent == y.recent else None
                    merged[key] = held
                state = merged
        return state

    walk(tree, {})
    return list(found.values())


def _holds(op: _Op, depth: int, loop: int) -> bool:
    """Whether *op* lies in the loop *loop*, at *depth*."""
    return len(op.path) > depth and op.path[depth][0] == loop


def _when(cycles: int, clock_ghz: float) -> str:
    ns = cycles / clock_ghz
    if abs(ns) >= 1000:
        return f"{ns / 1000:g} us"
    return f"{ns:g} ns"


def _qudits_named(qudits: Iterable[int]) -> str:
    listed = sorted(set(qudits))
    word = "qudit" if len(listed) == 1 else "qudits"
    return f"{word} {', '.join(str(q) for q in listed)}"


def confirm(
    lines: Sequence[Sequence[Any]],
    tree: list[Any],
    *,
    zones: Mapping[int, ZoneLine] | None = None,
    reaches_moving: Iterable[int] = (),
    clock_ghz: float = 1.0,
) -> None:
    """Check that the scheduled program *tree* runs its moves as written
    (the module's rules 1-4), or raise ``CompilationError`` naming the
    first op that does not, the lines involved and the sync that fixes it.

    *lines* are the program's lines by index, ``(role, qudits[, name])``;
    *zones* the zone lines among them by index; *reaches_moving* the
    indices of the lines that reach moving qudits; *clock_ghz* the clock
    the times are counted in, for the messages."""
    named = [_Line(entry) for entry in lines]
    zones = dict(zones or {})
    moving_ok = frozenset(reaches_moving)
    ops, ordered = _flatten(tree)
    moves = [op for op in ops if op.kind == "move"]
    if not moves:
        return

    def name(index: int) -> str:
        return named[index].name if 0 <= index < len(named) else "a line"

    def toned(op: _Op) -> tuple[int, ...]:
        # The qudits of another line whose tone op sends.
        if op.tone >= 0 and op.tone != op.line and op.tone < len(named):
            return named[op.tone].qudits
        return ()

    def reach(op: _Op) -> frozenset[int]:
        if op.reach is not None:
            held = {q for r in op.reach for q in r}
        else:
            held = set(named[op.line].qudits) if 0 <= op.line < len(named) else set()
        held.update(toned(op))
        return frozenset(held)

    # Rule 1: nothing reaches a qudit in transit. A zone line's drive or
    # readout is held to rule 4 for the moves into or out of its zone; here
    # only to the moves that carry a qudit it reaches from a site back to
    # the same site.
    carried_by: dict[tuple[int, bool], _Carried] = {}
    for op in moves:
        for q, f, t in zip(op.qudits, op.from_sites, op.to_sites, strict=True):
            carried_by.setdefault((q, False), _Carried()).add(op)
            if f == t and f != ANY_SITE:
                carried_by.setdefault((q, True), _Carried()).add(op)
    for op in ops:
        if op.kind == "move" or op.line in moving_ok:
            continue
        zoned = op.line in zones
        reached = reach(op)
        # A zone line's reach is checked against in-place moves only (rule 4
        # orders the others); the qudits of a tone it sends, against all.
        sent = toned(op)
        for q in sorted(reached):
            held = carried_by.get((q, zoned and q not in sent))
            found = None if held is None else held.clash(op)
            if found is None:
                continue
            move, (p0, _, m0, m1) = found
            with_it = [x for x in move.qudits if x in reached]
            first, then = (op, move) if op.order < move.order else (move, op)
            raise CompilationError(
                f"{_qudits_named(move.qudits)} "
                f"{'is' if len(move.qudits) == 1 else 'are'} carried "
                f"{_when(m0, clock_ghz)}..{_when(m1, clock_ghz)} by "
                f"{name(move.line)}, and the {op.kind} on {name(op.line)} at "
                f"{_when(p0, clock_ghz)} reaches {_qudits_named(with_it)} meanwhile; "
                "a line reaches no qudit in transit",
                code="other",
                fix=f"sync {name(then.line)} after {name(first.line)}",
            )

    # Rules 2-4: what must run in the order written.
    arrivals = {s for op in moves for s in op.to_sites}

    def keys_of(op: _Op) -> list[tuple[tuple[Any, ...], str]]:
        found: list[tuple[tuple[Any, ...], str]] = []
        if op.kind == "move":
            for q, s, t in zip(op.qudits, op.from_sites, op.to_sites, strict=True):
                found.append((("qudit", q), "move"))
                if s == ANY_SITE:
                    found += [(("site", x), "leave") for x in sorted(arrivals)]
                elif s != t:
                    found.append((("site", s), "leave"))
                if s != t:
                    found.append((("site", t), "arrive"))
            for index, zone in zones.items():
                if any(
                    q in zone.candidates
                    and (s == ANY_SITE or s in zone.sites or t in zone.sites)
                    and (s != t)
                    for q, s, t in zip(op.qudits, op.from_sites, op.to_sites, strict=True)
                ):
                    found.append((("zone", index), "move"))
        elif op.line in zones:
            found.append((("zone", op.line), "reach"))
        return found

    for a, b, carried, need, key in sorted(
        _pairs(ordered, keys_of), key=lambda found: (found[1].order, found[0].order)
    ):
        least, a_end, b_at = _slack(a, b, carried, need == "end")
        if least >= 0:
            continue
        kind = key[0]
        fix = f"sync {name(b.line)} after {name(a.line)}"
        if kind == "qudit":
            q = key[1]
            message = (
                f"qudit {q} is moved by {name(b.line)} from {_when(b_at, clock_ghz)}, "
                f"before its move by {name(a.line)}, written before it, ends "
                f"({_when(a_end, clock_ghz)}); a qudit's moves run in the order written"
            )
            if a.line == b.line:
                fix = f"start the later move on {name(b.line)} after the earlier one ends"
        elif kind == "site":
            s = key[1]
            here = [q for q, t in zip(b.qudits, b.to_sites, strict=True) if t == s]
            gone = [
                q
                for q, f, t in zip(a.qudits, a.from_sites, a.to_sites, strict=True)
                if f in (s, ANY_SITE) and f != t
            ]
            message = (
                f"{_qudits_named(here)} arrives at site {s} at {_when(b_at, clock_ghz)}, "
                f"before {_qudits_named(gone)} has left it ({_when(a_end, clock_ghz)}); "
                "a site holds one qudit"
            )
        else:
            zone = zones[key[1]]
            if a.kind == "move":
                move, other = a, b
                m1, o0 = a_end, b_at
                m0, o1 = m1 - (a.end - a.start), o0 + (b.end - b.start)
            else:
                other, move = a, b
                o1, m0 = a_end, b_at
                o0, m1 = o1 - (a.end - a.start), m0 + (b.end - b.start)
            side = "after" if move is b else "before"
            moved = [
                (q, f, t)
                for q, f, t in zip(move.qudits, move.from_sites, move.to_sites, strict=True)
                if q in zone.candidates and f != t
            ]
            q, f, t = moved[0]
            where = "a site that depends on the path" if f == ANY_SITE else f"site {f}"
            message = (
                f"the {other.kind} on {name(other.line)} at {_when(o0, clock_ghz)}.."
                f"{_when(o1, clock_ghz)} reaches the qudits in zone {zone.name!r} as "
                f"written, but the move of qudit {q} from {where} to site {t} by "
                f"{name(move.line)}, written {side} it, runs "
                f"{_when(m0, clock_ghz)}..{_when(m1, clock_ghz)}"
            )
        raise CompilationError(message, code="other", fix=fix)


class _Carried:
    """The moves that carry one qudit, for rule 1. Those outside every loop
    are kept per arms they lie in, each list sorted by start with the
    latest end so far, so that an op outside every loop finds by bisection
    the moves it may overlap, in the lists of arms that can run with it;
    those in loops are compared with each op."""

    __slots__ = ("arms", "looped")

    def __init__(self) -> None:
        self.arms: dict[tuple[tuple[int, int, int], ...], _Sorted] = {}
        self.looped: list[_Op] = []

    def add(self, move: _Op) -> None:
        if move.path:
            self.looped.append(move)
            return
        held = self.arms.get(move.arms)
        if held is None:
            held = self.arms[move.arms] = _Sorted()
        held.add(move)

    def clash(self, op: _Op) -> tuple[_Op, tuple[int, int, int, int]] | None:
        """A move of these that overlaps *op* in a round both run in, with
        the two executions' times, or None."""
        mine = {branch: arm for branch, arm, _ in op.arms}
        for arms, held in self.arms.items():
            if any(mine.get(branch, arm) != arm for branch, arm, _ in arms):
                # Outside every loop, the other arm of a branch never runs
                # with op's.
                continue
            found = held.clash(op)
            if found is not None:
                return found
        for move in self.looped:
            times = _clash(op, move)
            if times is not None:
                return move, times
        return None


class _Sorted:
    """Moves outside every loop, in one set of arms, by start."""

    __slots__ = ("ends", "moves", "starts")

    def __init__(self) -> None:
        self.moves: list[_Op] = []
        self.starts: list[int] = []
        self.ends: list[int] = []

    def add(self, move: _Op) -> None:
        self.moves.append(move)
        self.starts = []

    def clash(self, op: _Op) -> tuple[_Op, tuple[int, int, int, int]] | None:
        moves = self.moves
        if op.path or len(moves) < 8:
            candidates: Iterable[_Op] = moves
        else:
            if not self.starts:
                moves.sort(key=lambda m: m.start)
                self.starts = [m.start for m in moves]
                latest = moves[0].end
                self.ends = []
                for m in moves:
                    latest = max(latest, m.end)
                    self.ends.append(latest)
            # Moves that start before op ends, back to the last whose
            # latest end so far is past op's start.
            k = bisect.bisect_left(self.starts, op.end)
            ends: list[int] = self.ends
            candidates = (
                moves[i]
                for i in itertools.takewhile(lambda i: ends[i] > op.start, range(k - 1, -1, -1))
            )
        for move in candidates:
            times = _clash(op, move)
            if times is not None:
                return move, times
        return None


def check(
    module: Any,
    lines: Sequence[Sequence[Any]] | None = None,
    **facts: Any,
) -> None:
    """``confirm`` on scheduled *module* as its ``site_tree()`` reads it;
    *lines* in place of the module's own, when given."""
    own, tree = module.site_tree()
    confirm(own if lines is None else lines, tree, **facts)


# ── Segments: where the qudits are over one run ───────────────────────────


def _numbered(tree: list[Any]) -> list[Any]:
    """*tree* with each if numbered in program order (its then arm before
    its else arm): ("if", number, then, other); loops ("for", rounds,
    body); timed ops kept as they are; syncs and answers left out."""
    count = [0]

    def walk(nodes: list[Any]) -> list[Any]:
        out: list[Any] = []
        for node in nodes:
            kind = node[0]
            if kind == "for":
                if node[1] > 0:
                    out.append(("for", int(node[1]), walk(node[2])))
            elif kind == "if":
                number = count[0]
                count[0] += 1
                out.append(("if", number, walk(node[1]), walk(node[2])))
            elif kind not in ("sync", "answer"):
                if node[4] is None or node[5] is None or None in node[6] or node[7]:
                    raise UnsupportedError(
                        "segments: the program has an op whose time or length is known only "
                        "when it runs"
                    )
                out.append(node)
        return out

    return walk(tree)


def segments(
    tree: list[Any],
    start: Mapping[int, int],
    choose: Any,
) -> Iterator[tuple[int, int, dict[int, int], dict[int, tuple[int, int, int, int, int]]]]:
    """Where the qudits are over one run of the scheduled program *tree*
    (``site_tree``'s, with its moves), in time order: ``(t0, t1, at,
    carried)`` per stretch in which nothing moves or lands, times in
    cycles. ``at`` maps each qudit at rest to its site; ``carried`` maps
    each qudit in transit to ``(from_site, to_site, line, move_t0,
    move_t1)``. *start* gives each qudit's site at the start;
    ``choose(branch, rounds)`` the arm of the run at each measured if:
    True for its then arm, ``branch`` the if's place among the program's
    ifs as written (then arms before else arms) and ``rounds`` the round of
    each loop around it, outermost first. ``choose`` must be a function of
    its two arguments only: it is asked out of program order, and may be
    asked again. The last stretch ends where the run's last op does.
    Without a move there is one stretch.

    *tree* must be one ``confirm`` accepts. The run is read as a merge of
    one stream per move op written, each giving its executions' starts in
    the order of its rounds, which rule 3 makes their time order: memory
    holds the streams open and the moves in flight, never more as the
    rounds grow; time grows with the moves run."""
    numbered = _numbered(tree)
    asked: dict[tuple[int, tuple[int, ...]], bool] = {}

    def arm(branch: int, rounds: tuple[int, ...]) -> bool:
        key = (branch, rounds)
        found = asked.get(key)
        if found is None:
            if len(asked) >= 4096:
                asked.clear()
            found = asked[key] = bool(choose(branch, rounds))
        return found

    # Each move op written: (start in round 0, order, node, rounds of each
    # loop around it, (branch, then arm?, loops around the branch) of each
    # arm around it), by start.
    written: list[tuple[int, int, Any, tuple[int, ...], tuple[tuple[int, bool, int], ...]]] = []

    def walk(nodes: list[Any], loops: tuple[int, ...], arms: Any) -> None:
        for node in nodes:
            kind = node[0]
            if kind == "for":
                walk(node[2], (*loops, node[1]), arms)
            elif kind == "if":
                walk(node[2], loops, (*arms, (node[1], True, len(loops))))
                walk(node[3], loops, (*arms, (node[1], False, len(loops))))
            elif kind == "move":
                written.append((node[4], len(written), node, loops, arms))

    walk(numbered, (), ())
    written.sort(key=lambda entry: (entry[0], entry[1]))

    at = dict(start)
    carried: dict[int, tuple[int, int, int, int, int]] = {}
    streams: list[tuple[int, int, Iterator[int], Any]] = []
    flying: list[tuple[int, int, int, Any]] = []
    now = 0
    opened = 0
    while True:
        if opened < len(written) and (not streams or written[opened][0] <= streams[0][0]):
            # A stream starts no sooner than its op's start in round 0.
            entry = written[opened]
            opened += 1
            runs = _starts(entry[2], entry[3], entry[4], arm)
            first = next(runs, None)
            if first is not None:
                heapq.heappush(streams, (first, entry[1], runs, entry[2]))
            continue
        nearest = streams[0][0] if streams else math.inf
        # Moves that land by the next start land first.
        while flying and flying[0][0] <= nearest:
            t, _, _, node = heapq.heappop(flying)
            if t > now:
                yield now, t, dict(at), dict(carried)
                now = t
            for q, s in zip(node[8], node[10], strict=True):
                carried.pop(q, None)
                at[q] = s
        if not streams:
            break
        t0, order, runs, node = heapq.heappop(streams)
        if t0 < now:
            raise InternalError(
                "segments(): a move op's executions do not start in time order; the "
                "program must be one confirm() accepts"
            )
        if t0 > now:
            yield now, t0, dict(at), dict(carried)
            now = t0
        t1 = t0 + node[5]
        for q, s in zip(node[8], node[10], strict=True):
            carried[q] = (at.pop(q, ANY_SITE), s, node[2], t0, t1)
        # A move of no length lands after it leaves, before the next start.
        heapq.heappush(flying, (t1, order, 0, node))
        following = next(runs, None)
        if following is not None:
            heapq.heappush(streams, (following, order, runs, node))
    # The run's end, found once its moves are all given out.
    end = max(_ends(numbered, arm), default=0)
    if end > now:
        yield now, end, dict(at), dict(carried)


def _starts(
    node: Any, loops: tuple[int, ...], arms: tuple[tuple[int, bool, int], ...], arm: Any
) -> Iterator[int]:
    """The start of each execution of move *node* in a run, in the order of
    its rounds: a counter over the rounds of the *loops* around it, skipping
    the rounds in which an if around it takes the other arm."""
    if any(k <= 0 for k in loops):
        return
    shifts = node[6]
    rounds = [0] * len(loops)
    while True:
        held = tuple(rounds)
        if all(arm(branch, held[:depth]) is then for branch, then, depth in arms):
            yield node[4] + sum(k * x for k, x in zip(held, shifts, strict=True))
        d = len(rounds) - 1
        while d >= 0:
            rounds[d] += 1
            if rounds[d] < loops[d]:
                break
            rounds[d] = 0
            d -= 1
        if d < 0:
            return


def _ends(numbered: list[Any], arm: Any) -> Iterator[int]:
    """The end of every op of a run, read in program order; memory holds
    the levels of the walk only."""
    stack: list[Any] = [[numbered, 0, (), None]]
    while stack:
        level = stack[-1]
        nodes, index, rounds, loop = level
        if index >= len(nodes):
            if loop is not None and loop[1] + 1 < loop[0]:
                level[1] = 0
                level[2] = (*rounds[:-1], loop[1] + 1)
                level[3] = (loop[0], loop[1] + 1)
            else:
                stack.pop()
            continue
        node = nodes[index]
        level[1] = index + 1
        kind = node[0]
        if kind == "for":
            stack.append([node[2], 0, (*rounds, 0), (node[1], 0)])
        elif kind == "if":
            stack.append([node[2] if arm(node[1], rounds) else node[3], 0, rounds, None])
        else:
            yield node[4] + sum(k * x for k, x in zip(rounds, node[6], strict=False)) + node[5]
