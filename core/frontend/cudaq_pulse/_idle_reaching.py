# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Idle replacement with fills that drive other lines: which filled
windows to leave alone because a fill drives another qudit's drive line,
or a coupling line, that is not idle over the whole window (``reaching``).
A program whose fills drive only their own qudit's line never loads it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._errors import _hide
from ._idle_windows import _Event, _first, _line_name, _pumped, gaps

# Named as its own: _idle_fills.Counting swaps it to count the exact tests.
from ._idle_windows import _overlap as _overlap

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ._idle_windows import Gap, IdleWindow


def _not_plain(gap: Gap) -> str | None:
    """Why another qudit's fill may not drive the line of *gap*'s qudit in
    it, or None: it must be the same in every round, in no arm, after no
    wait of run-time length, with the tone's frequency as the system gives
    it (as for a window of the qudit's own)."""
    qudit = gap.qudit
    if gap.branched():
        return f"qudit {qudit}'s idle time there is in or next to an arm of a branch"
    if gap.barrier:
        return (
            f"qudit {qudit}'s idle time there comes after a wait whose length is known only "
            "when the program runs"
        )
    if gap.detuned:
        return f"the kernel changed the frequency of qudit {qudit}'s tone"
    if gap.holes or gap.varies or gap.uneven or gap.wraps():
        return f"qudit {qudit}'s idle time there differs between rounds"
    return None


def reaching(
    lines: list[tuple[str, int]],
    items: list[Any],
    windows: Iterable[IdleWindow],
    reached: dict[tuple[int, int], dict[Any, int]],
    name: str,
) -> dict[tuple[int, int], str]:
    """The windows to leave alone, by (qudit, end), with the reason, among
    the filled *windows* of the program read as *lines* and *items*, whose
    fills drive the drive lines of the other qudits in *reached* (by
    (qudit, cycles)): such a line must be idle over the whole window,
    two windows' fills must not drive one line in one of its idle
    stretches (both are left alone), and a window whose line another
    window's fill drives is not filled again."""
    filled = [w for w in windows if w.filled and reached.get((w.qudit, w.cycles))]
    if not filled:
        return {}
    found = gaps(lines, items)
    readouts = {qudit for role, qudit in lines if role in ("readout", "coupling")}
    reasons: dict[tuple[int, int], str] = {}
    # By other line (a qudit's drive line, or a coupling line by its
    # qudits): the windows whose fills drive it, and the idle stretch of
    # it each lies in.
    driven: dict[Any, list[tuple[IdleWindow, Gap | None]]] = {}
    for w in filled:
        for target in reached[w.qudit, w.cycles]:
            # A coupling line is idle where each qudit it reaches is, but
            # the window's own: the window is that qudit's idle time.
            others = (
                tuple(q for q in target if q != w.qudit) if target.__class__ is tuple else (target,)
            )
            stretch = None
            left = False
            for other in others:
                stretch = None
                for gap in found.get(other, ()):
                    for start, end in gap.idle():
                        if start <= w.start and w.end <= end:
                            stretch = gap
                if other in found and stretch is None:
                    busy = _busy(found[other], w.start, w.end)
                    held = (
                        f"qudit {other} is busy from {busy[0]} to {busy[1]}"
                        if busy[0] < busy[1]
                        else _cut(found[other], w.start, w.end, other)
                    )
                    reasons[w.qudit, w.end] = (
                        f"left alone: {name} drives {_line_name(target)}, and {held}"
                    )
                    left = True
                    break
                why = None if stretch is None else _not_plain(stretch)
                if why is not None:
                    reasons[w.qudit, w.end] = (
                        f"left alone: {name} drives {_line_name(target)}, and {why}"
                    )
                    left = True
                    break
                # Every round of the window, which the stretch was found for
                # the first of.
                if other in found or other in readouts:
                    read = _read_during(lines, items, other, _window_event(found, w))
                    if read is not None:
                        reasons[w.qudit, w.end] = (
                            f"left alone: {name} drives {_line_name(target)}, and qudit {other} "
                            f"is busy "
                            f"from {read[0]} to {read[1]}"
                        )
                        left = True
                        break
            if left:
                continue
            driven.setdefault(target, []).append((w, stretch))
    rows = {(w.qudit, w.end): w for w in windows}
    for target, by in driven.items():
        owners = set(target) if target.__class__ is tuple else {target}
        for w, stretch in by:
            for v, again in by:
                if v is w:
                    continue
                if (again is stretch and stretch is not None) or (
                    v.start < w.end and w.start < v.end
                ):
                    reasons[w.qudit, w.end] = (
                        f"left alone: {name} drives {_line_name(target)}, which the fill of "
                        f"qudit {v.qudit}'s window from {v.start} to {v.end} drives too"
                    )
            # The other qudits' own windows in that stretch: their lines are
            # not idle there any more.
            for own in rows.values():
                if own.qudit not in owners or own.qudit == w.qudit or not own.filled:
                    continue
                inside = (
                    stretch is not None and stretch.start <= own.start and own.end <= stretch.end
                )
                if inside or (own.start < w.end and w.start < own.end):
                    reasons.setdefault(
                        (own.qudit, own.end),
                        f"left alone: the fill of qudit {w.qudit}'s window from {w.start} to "
                        f"{w.end} drives "
                        + (
                            _line_name(target)
                            if target.__class__ is tuple
                            else "this qudit's drive line"
                        ),
                    )
    return reasons


def _busy(listed: list[Gap], start: int, end: int) -> tuple[int, int]:
    """The first stretch of *start* to *end* that no idle part of *listed*
    covers."""
    at = start
    for low, high in sorted(part for gap in listed for part in gap.idle()):
        if high <= at:
            continue
        if low > at:
            return at, min(low, end)
        at = high
        if at >= end:
            break
    return at, end


def _cut(listed: list[Gap], start: int, end: int, qudit: int) -> str:
    """Why *start* to *end*, which the gaps in *listed* cover with no time
    busy in it, is not one idle stretch of *qudit*: where a change of its
    tone, or a sync of its line, cuts it."""
    cuts = sorted(
        (low, what)
        for gap in listed
        for _, low, high, what in gap.inner
        if low == high and start <= low <= end
    )
    # A change of the tone first: a sync often meets where it is made.
    for low, what in cuts:
        if what == "frame":
            return f"the kernel changed the phase of qudit {qudit}'s tone at {low}"
        if what == "frequency":
            return f"the kernel changed the frequency of qudit {qudit}'s tone at {low}"
    for low, what in cuts:
        if what == "sync":
            return f"a sync of qudit {qudit}'s drive line meets at {low}"
    return f"qudit {qudit}'s idle time there is not one stretch"


def _window_event(found: dict[int, list[Gap]], window: IdleWindow) -> _Event:
    """*window*'s first execution as an event of the loops around it: those
    that hold both ends of the qudit's gap it lies in."""
    path: tuple[tuple[int, int, int], ...] = ()
    shifts: tuple[int, ...] = ()
    for gap in found.get(window.qudit, ()):
        if not any(start <= window.start and window.end <= end for start, end in gap.idle()):
            continue
        ends = [event for event in (gap.lo, gap.hi) if event is not None]
        depth = min((len(event.path) for event in ends), default=0)
        for at in range(depth):
            if any(event.path[at][0] != ends[0].path[at][0] for event in ends):
                break
            loop, _, trips = ends[0].path[at]
            path += ((loop, 0, trips),)
            shifts += (ends[0].shifts[at],)
        break
    return _Event(None, "window", -1, -1, window.start, window.end, shifts, path, ())


def _read_during(
    lines: list[tuple[str, int]], items: list[Any], qudit: int, window: _Event
) -> tuple[int, int] | None:
    """Where *qudit* is busy while *window* runs, in any iteration of the
    loops around either, if it is: an op on its drive line, its readout, a
    coupling line that reaches it, or a pulse at its tone from another
    line. The first and last cycle of that inside the window's first
    execution, or of all its executions when it meets a later one."""
    for item in items:
        if (
            item.__class__ is tuple
            or item.kind not in ("drive", "readout", "wait")
            or not 0 <= item.line < len(lines)
        ):
            continue
        role, owner = lines[item.line]
        mine = owner == qudit and (
            role == "drive" or (role in ("readout", "coupling") and item.kind == "readout")
        )
        if not mine and item.kind != "wait":
            if 0 <= item.tone < len(lines):
                mine = item.tone != item.line and lines[item.tone] == ("drive", qudit)
            elif role == "coupling":
                mine = qudit in _pumped(lines, item)
        if mine and _overlap(window, item):
            low = _first(item)
            high = low + item.end - item.start
            high += sum(
                (trips - 1) * shift
                for (_, _, trips), shift in zip(item.path, item.shifts, strict=True)
            )
            if low < window.end and window.start < high:
                return max(low, window.start), min(high, window.end)
            # It meets a later execution of the window.
            return low, high
    return None
