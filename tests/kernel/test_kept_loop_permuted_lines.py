# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A kept loop whose body changes the order of a list of lines or tones and
does not restore it is refused by name.

A kept loop is one body for all its rounds, and every round begins on the
same lines. A body that swaps two places of a list, reverses it or rotates
it begins the next round on other lines: the refusal names the list and
the place, says to restore the order or write the loop out, and is
located in the kernel. Written
out (a large enough unroll_threshold), the same kernel compiles; a body
that restores the order keeps the loop, and one that swaps two names
compiles as before.
"""

from __future__ import annotations

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.kernel.ir_builder import CompilationError

from tests._handles import ladder_target

_SYSTEM = ladder_target(8)
_ROUNDS = 12

_KERNEL = """\
def k(qs: list[pulse.Qudit], rounds: int):
    drives = [get_drive_line(q) for q in qs]
    tones = [d.tone for d in drives]
    a = drives[0]
    b = drives[1]
    for _ in range(rounds):
        drive(drives[4], square(16, 0.2))
        drive(a, square(8, 0.2))
{between}        sync(*drives)
"""

# The change each body makes between its drives and its sync, and the place
# and the name of the line the refusal gives.
_PERMUTED = {
    "swap": ("        drives[4], drives[5] = drives[5], drives[4]\n", "`drives[4]`", None),
    "reverse": ("        drives.reverse()\n", "`drives[0]`", "the line `a` names"),
    "rotate": ("        drives.append(drives.pop(0))\n", "`drives[0]`", "the line `a` names"),
    "tones": (
        "        tones[0], tones[1] = tones[1], tones[0]\n",
        "`tones[0]`",
        "the tone `a.tone` names",
    ),
}

_KEPT = {
    "swapped back": "        drives[4], drives[5] = drives[5], drives[4]\n" * 2,
    "reversed twice": "        drives.reverse()\n        drives.reverse()\n",
}


def _kernel(between: str):
    scope = {"pulse": pulse}
    exec("from cudaq_pulse.ops import *\n" + _KERNEL.format(between=between), scope)
    return pulse.kernel(scope["k"])


def _lower(between: str, **options):
    compiled = pulse.compile(_kernel(between), quantum_system=_SYSTEM, **options)
    return compiled.lower(list(_SYSTEM.qudits[:8]), _ROUNDS)


def _events(lowered):
    return sorted((e.kind, e.qudit, e.start_cycles, e.duration_cycles) for e in lowered.schedule)


@pytest.mark.parametrize("case", sorted(_PERMUTED))
def test_a_kept_loop_that_leaves_a_list_out_of_order_is_refused_by_name(case):
    between, place, named = _PERMUTED[case]
    listed = place[1:].split("[")[0]
    with pytest.raises(CompilationError) as raised:
        _lower(between)
    message = str(raised.value)
    assert f"changes the order of the list `{listed}` and does not restore it" in message
    assert f"{place} begins the round on one" in message
    if named is not None:
        assert named in message
    assert f"restore the order of `{listed}` before the round ends" in message
    assert "write the loop out" in message and "unroll_threshold" in message
    assert "packed:" not in message
    # Located in the kernel, as the extension's refusals are.
    assert any("while tracing the kernel" in note for note in raised.value.__notes__)


@pytest.mark.parametrize("case", sorted(_PERMUTED))
def test_the_same_loop_written_out_compiles(case):
    between = _PERMUTED[case][0]
    lowered = _lower(between, unroll_threshold=10**6)
    assert "scf.for" not in lowered.mlir()
    assert lowered.schedule


@pytest.mark.parametrize("case", sorted(_KEPT))
def test_a_body_that_restores_the_order_keeps_the_loop(case):
    between = _KEPT[case]
    kept = _lower(between)
    assert "scf.for" in kept.mlir()
    assert _events(kept) == _events(_lower(between, unroll_threshold=10**6))


def test_a_body_that_swaps_two_names_compiles_as_before():
    between = "        a, b = b, a\n"
    assert _events(_lower(between)) == _events(_lower(between, unroll_threshold=10**6))
