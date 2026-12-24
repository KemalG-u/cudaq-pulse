# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The refusal of a kept loop whose body leaves a list of lines or tones in
another order than its round began with, loaded the first time a loop
carries one value under two names.

A kept loop is one body for all its rounds, and it carries each line once.
A list place whose line the body changes and does not put back (a swap,
``drives.reverse()``) begins the next round on another line than the round
before did: the line the place began on leaves the round under two names
with two values, and no one body plays every round. The extension refuses
such a loop as it builds the module ("one loop value carried to two
different values"), after what it checks of the records before it; the
trace notes the refusal by name at the loop's end, and the compile gives
it in place of the extension's (compiler.build).
"""

from __future__ import annotations

import re
from typing import Any

from .._errors import CompilationError

# A list place, ``drives[4]``; a name, ``a`` or ``a.tone``, is none.
_PLACE = re.compile(r"(\w*)\[(\d+)\]")
# The tracer's own name of a qudit's channel (``_Held.label``), as a loop
# end lists it: ``drive_line4[0]`` (the line) or ``drive_line4[1]`` (its
# tone).
_CHANNEL = re.compile(r"(drive_line|readout_line)\d+(_tone_\d+_\d+)?\[\d+\]")


# The extension's refusal of a loop that carries one value to two.
CARRIED_TWICE = "packed: one loop value carried to two different values"


def note_permuted(
    builder: Any, labels: Any, operands: Any, inits: list[int], yields: list[int]
) -> None:
    """Note on *builder* the refusal of the loop whose end it is about to
    write, which lists *labels*, carried in from *operands* (their vids
    *inits*) and out from *yields*, if a value entering it at a list place
    leaves it there as another value than under another name: as
    ``builder.permuted``, the refusal and the word of the loop's end. The
    first loop noted is kept. Two names that are no list place are left to
    the extension."""
    if "permuted" in vars(builder):
        return
    earlier: dict[int, list[int]] = {}
    for k, init in enumerate(inits):
        if init < 0:
            continue
        same = earlier.setdefault(init, [])
        for j in same:
            if yields[j] != yields[k] and (_place(labels[j]) or _place(labels[k])):
                word = "tone" if operands[k].vtype == "tone" else "line"
                builder.permuted = (_refusal(labels, j, k, word), builder._cur)
                return
        same.append(k)


def _refusal(labels: Any, j: int, k: int, word: str) -> CompilationError:
    one = labels[j]
    at, by = (j, k) if _place(one) else (k, j)
    place, named = labels[at], labels[by]
    match = _PLACE.fullmatch(place)
    assert match is not None
    listed = match.group(1)
    whose = f"the list `{listed}`" if listed else "a list"
    also = "" if _CHANNEL.fullmatch(named) else f" (the {word} `{named}` names)"
    return CompilationError(
        f"a kept loop's body changes the order of {whose} and does not restore it: "
        f"`{place}` begins the round on one {word}{also} and ends it on another, "
        f"so the next round would begin on other {word}s than this one, and a loop kept "
        f"as one body begins every round on the same {word}s",
        code="unsupported_construct",
        fix=f"restore the order of `{listed or place}` before the round ends, or write "
        "the loop out: compile with an unroll_threshold of at least its rounds times the "
        "calls in its body",
    )


def _place(label: str) -> bool:
    return _PLACE.fullmatch(label) is not None and _CHANNEL.fullmatch(label) is None
