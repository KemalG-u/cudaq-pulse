# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The schedule of a module whose functions call others, read through the
calls: ``_loops.schedule_of`` makes one for a tree with the functions its
calls run. Imported when such a tree is first read, so a program without
calls defines none of this."""

from __future__ import annotations

import bisect
import operator
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

from ._errors import _hide
from ._loops import Schedule

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide


class _CallBlock:
    """``_Block`` for the nodes of a module with calls: a call's item is
    (the block of the function it runs, the call's start, its start's shift
    per iteration, the lines its function's lines are, None). Every call of
    a function shares the function's block."""

    __slots__ = ("items", "offsets", "size")

    def __init__(self, nodes: Sequence[Any], block_of: Callable[[str], _CallBlock]) -> None:
        self.items: list[Any] = []
        self.offsets: list[int] = []
        self.size = 0
        for node in nodes:
            if len(node) == 2:
                body = _CallBlock(node[1], block_of)
                size = node[0] * body.size
                node = (node[0], body)
            elif node[0] == "call":
                body = block_of(node[1])
                size = body.size
                node = (body, node[2], node[3], node[4], None)
            else:
                size = 1
            if not size:
                continue
            self.items.append(node)
            self.offsets.append(self.size)
            self.size += size


class _NotScheduledError(Exception):
    """An event without a start or a duration, met by ``latest_end``."""


class CallSchedule(Schedule):
    """``Schedule`` of a module whose functions call others
    (``PulseModule.event_tree()`` with its definitions): an event of a call
    is built from the called function's op, the call's start and lines, and
    the iterations of the loops around both. The work to make it does not
    grow with what the called functions hold or how often they run."""

    __slots__ = ("_ends", "_qudits")

    def __init__(
        self,
        nodes: Sequence[Any],
        event: Callable[..., Any],
        definitions: Mapping[str, Sequence[Any]],
        qudits: Sequence[int],
    ) -> None:
        blocks: dict[str, _CallBlock] = {}

        def block_of(name: str) -> _CallBlock:
            block = blocks.get(name)
            if block is None:
                # Entered before its nodes are read: a function that runs
                # back into itself (refused when the module is verified)
                # then finds itself empty.
                block = blocks[name] = _CallBlock((), block_of)
                made = _CallBlock(definitions[name], block_of)
                block.items, block.offsets, block.size = made.items, made.offsets, made.size
            return block

        self._root = _CallBlock(nodes, block_of)  # type: ignore[assignment]
        self._event = event
        self._qudits = qudits
        self._ends: dict[tuple[int, bool], int] = {}

    def __getitem__(self, index: int | slice) -> Any:
        if isinstance(index, slice):
            return [self[k] for k in range(*index.indices(self._root.size))]
        k = operator.index(index)
        if k < 0:
            k += self._root.size
        if not 0 <= k < self._root.size:
            raise IndexError("schedule index out of range")
        block: Any = self._root
        at: list[int] = []
        base: int | None = 0
        lines: Sequence[int] | None = None
        while True:
            j = bisect.bisect_right(block.offsets, k) - 1
            item = block.items[j]
            k -= block.offsets[j]
            if len(item) == 2:
                trips, block = item
                i, k = divmod(k, block.size)
                at.append(i)
            elif len(item) == 5:
                base, lines = self._entered(item, at, base, lines)
                block, at = item[0], []
            else:
                return self._placed(item, at, base, lines)

    def __iter__(self) -> Iterator[Any]:
        return self._events(self._root, [], 0, None)

    def _entered(
        self,
        call: tuple[Any, ...],
        at: Sequence[int],
        base: int | None,
        lines: Sequence[int] | None,
    ) -> tuple[int | None, Sequence[int]]:
        """Where the function of *call* starts and the lines its lines are,
        for a call met at iterations *at* in a function that started at
        *base* on *lines* (``None``: the lines as numbered)."""
        _, start, shifts, bound, _ = call
        if start is None or base is None:
            base = None
        else:
            base += start + sum(i * s for i, s in zip(at, shifts, strict=True) if s is not None)
        return base, bound if lines is None else tuple(lines[line] for line in bound)

    def _events(
        self, block: Any, at: list[int], base: int | None, lines: Sequence[int] | None
    ) -> Iterator[Any]:
        for item in block.items:
            if len(item) == 2:
                trips, body = item
                at.append(0)
                for i in range(trips):
                    at[-1] = i
                    yield from self._events(body, at, base, lines)
                at.pop()
            elif len(item) == 5:
                yield from self._events(item[0], [], *self._entered(item, at, base, lines))
            else:
                yield self._placed(item, at, base, lines)

    def _placed(
        self, op: tuple[Any, ...], at: Sequence[int], base: int | None, lines: Sequence[int] | None
    ) -> Any:
        kind, line, qudit, start, duration, shifts = op
        if start is not None:
            if base is None:
                start = None
            else:
                start += base + sum(i * s for i, s in zip(at, shifts, strict=True) if s is not None)
        if lines is not None:
            line = lines[line]
            qudit = self._qudits[line]
        return self._event(kind, line, qudit, start, duration)

    def latest_end(self, timed_only: bool = False) -> int | None:
        try:
            return self._end(self._root, (), timed_only)
        except _NotScheduledError:
            return None

    def _end(self, block: Any, trips: tuple[int, ...], timed_only: bool) -> int:
        """The latest end of an event of *block*, in the time of the function
        it is in, with the loops around it (their *trips*) at the iterations
        that move each event latest."""

        def late(shifts: Sequence[int | None]) -> int:
            return sum(
                (t - 1) * s for t, s in zip(trips, shifts, strict=True) if s is not None and s > 0
            )

        end = 0
        for item in block.items:
            if len(item) == 2:
                end = max(end, self._end(item[1], (*trips, item[0]), timed_only))
            elif len(item) == 5:
                body, start, shifts, _, _ = item
                if start is None:
                    if timed_only:
                        continue
                    raise _NotScheduledError
                key = (id(body), timed_only)
                inner = self._ends.get(key)
                if inner is None:
                    inner = self._ends[key] = self._end(body, (), timed_only)
                end = max(end, start + late(shifts) + inner)
            else:
                _, _, _, start, duration, shifts = item
                if start is None or duration is None:
                    if timed_only:
                        continue
                    raise _NotScheduledError
                end = max(end, start + late(shifts) + duration)
        return end
