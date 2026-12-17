# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a controller can do (``Controller.supports``)."""

from __future__ import annotations

import enum

from ._errors import _hide

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

__all__ = ["Capability"]


class Capability(enum.StrEnum):
    """What a controller can do, for ``Controller.supports``.

    ``DRIVE`` a line; ``readout`` a qudit; ``wait``, of any length: one
    fixed when the program compiles, one a call binds, and one computed
    while the QPU runs; ``sync`` lines; ``call`` a classical function and
    take its ``answer``; ``branch`` on an outcome or an answer;
    ``runtime_frame_update`` a tone's frequency or phase from a value
    computed while the QPU runs; ``forward_outcome`` of one of its readouts
    to another controller, which branches on it; ``loop``: run a rolled
    loop itself, holding its body once. A controller without ``loop`` plays
    a rolled loop unrolled, so each iteration counts against its
    ``max_pulses``. Unrolling does not change its waveform memory: a
    waveform is stored once per shape however often it plays, so only the
    pulse count goes up.

    ``str(Capability.DRIVE)`` is ``"drive"``, while its ``value`` (and what
    the JSON export writes) is ``"play"``; ``Capability("drive")`` and
    ``Capability("play")`` are both ``DRIVE``. As a ``StrEnum`` it compares
    by its value, so ``Capability.DRIVE == "drive"`` is false: compare with
    the member, ``c is Capability.DRIVE``.
    """

    # The /2 export spells a drive "play"; that value is frozen.
    DRIVE = "play"
    READOUT = "readout"
    WAIT = "wait"
    SYNC = "sync"
    CALL = "call"
    ANSWER = "answer"
    BRANCH = "branch"
    RUNTIME_FRAME_UPDATE = "runtime_frame_update"
    FORWARD_OUTCOME = "forward_outcome"
    LOOP = "loop"

    def __str__(self) -> str:
        # The API word; the value stays the frozen export string.
        return "drive" if self is Capability.DRIVE else self.value

    @classmethod
    def _missing_(cls, value: object) -> Capability | None:
        return cls.DRIVE if value == "drive" else None

    def __format__(self, spec: str) -> str:
        return format(str(self), spec)
