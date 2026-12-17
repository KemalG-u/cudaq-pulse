# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kept loops whose tones' lines wait in the body before each frequency
shift, read through the scheduled program's walk (``backends._program_tree``)
as a backend reads them: each line moves at a period of its own, which the
tree gives per node (its shifts), so a reader moves every tone on in closed
form, at 1e8 rounds in as little time and memory as at a few. Format /2
writes such a loop out round by round and is not read here at 1e7 rounds
or more.

The reader keeps, for each tone, its detuning ``d`` from its line's native
frequency and ``c``, so that its phase at cycle ``t`` is ``(c + d t)`` turns
over the clock: a shift by ``a`` at cycle ``s`` adds ``a`` to ``d`` and takes
``a s`` from ``c``. Over the rounds of loops a change's starts are its start
plus its shift per round of each loop, so their sum is closed form, and a
tone's state after the loops does not depend on the order of its shifts."""

from __future__ import annotations

import json
import math
import random
import subprocess
import sys
from typing import Any

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import backends
from cudaq_pulse.compiler import DEFAULT_PASSES

from tests._handles import ladder_target

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
_SHIFTS = (1000.0, -250.0, 0.5)
CLOCK_HZ = 1e9


class _Backend:
    name = "walk"


def _program(seed: int) -> dict:
    """1 to 3 tones, each shifted every round after a wait on its line; a
    line of no tone waits too, so the lines move at periods of their own."""
    rng = random.Random(seed)
    tones = rng.choice([1, 2, 3])
    groups = [[("wait", tones, rng.randrange(10, 40))]]
    for i in range(tones):
        groups.append(
            [("wait", i, rng.randrange(1, 9)), ("shift_frequency", i, rng.choice(_SHIFTS))]
        )
    rng.shuffle(groups)
    return {
        "tones": tones,
        "before": [
            (rng.choice([1e5, -3e6, 0.0]), rng.random() < 0.5, rng.randrange(4, 200))
            for _ in range(tones)
        ],
        "body": [op for group in groups for op in group],
        "nested": rng.choice([0, 0, 2, 3]),
        "rounds": rng.choice([3, 4, 5, 7, 40]),
    }


def _source(program: dict, rounds: int) -> str:
    tones = program["tones"]
    lines = ["def kern(qs):", f"    d = [get_drive_line(qs[i]) for i in range({tones + 1})]"]
    for i, (shift, after, length) in enumerate(program["before"]):
        first = f"    shift_frequency(d[{i}].tone, {shift!r})"
        held = f"    drive(d[{i}], square({length}, 0.05))"
        lines += [held, first] if after else [first, held]
    pad = "    "
    if program["nested"]:
        lines.append(f"    for _ in range({program['nested']}):")
        pad = "        "
    lines.append(f"{pad}for _ in range({rounds}):")
    for kind, i, value in program["body"]:
        if kind == "wait":
            lines.append(f"{pad}    wait(d[{i}], {value})")
        else:
            lines.append(f"{pad}    {kind}(d[{i}].tone, {value!r})")
    if program["nested"]:
        lines.append(f"{pad}drive(d[{tones}], square(4, 0.1))")
    lines.append("    sync(*d)")
    for i in range(tones):
        lines.append(f"    wait(d[{i}], {5 + 3 * i})")
        lines.append(f"    drive(d[{i}], square(4, 0.1))")
    return "\n".join(lines) + "\n"


def _lowered(program: dict, rounds: int, policy: str, unroll: int = 0):
    scope: dict = {}
    exec(_source(program, rounds), scope)  # noqa: S102
    tones = program["tones"]
    target = ladder_target(tones + 1, clock_ghz=CLOCK_HZ / 1e9)
    return pulse.compile(
        pulse.kernel(scope["kern"], unroll_threshold=unroll),
        control_system=pulse.ControlSystem(
            controllers=[pulse.Controller(drive_lines=list(range(tones + 1)))]
        ),
        quantum_system=target,
        passes=[p for p in DEFAULT_PASSES if p is not pulse.Pass.FUSE_PULSES],
        schedule=policy,
    ).lower(target.qudits[: tones + 1])


def closed_form(nodes: list[Any]) -> dict[int, tuple[float, float]]:
    """Each tone's detuning (Hz) and phase (rad) at its last drive outside
    every loop of *nodes* (a program tree's), reading each loop once: a
    shift in a loop is summed over all its rounds in closed form. Phase
    changes and set_frequency in a loop are not read (none here)."""
    state: dict[int, list[float]] = {}  # tone -> [d, c]
    last: dict[int, tuple[float, float]] = {}

    def visit(body: list[Any], loops: tuple[tuple[int, int], ...]) -> None:
        for node in body:
            kind = node[0]
            if kind == "for":
                assert node[1] is not None, "a loop of rounds known only when it runs"
                visit(node[2], (*loops, (len(loops), node[1])))
            elif kind == "if":
                raise AssertionError("no branches here")
            elif kind == "shift_frequency":
                amount, start, shifts = node[8], node[4], node[6]
                assert amount is not None and start is not None, node
                count = math.prod(trips for _, trips in loops)
                # The sum of the change's starts over every round of the loops.
                starts = count * start + sum(
                    shifts[depth] * count * (trips - 1) / 2 for depth, trips in loops
                )
                d, c = state.setdefault(node[3], [0.0, 0.0])
                state[node[3]] = [d + amount * count, c - amount * starts]
            elif kind in ("set_frequency", "shift_phase", "set_phase"):
                assert not loops, f"{kind} in a loop is not read in closed form"
                assert kind == "set_frequency", kind
            elif kind == "drive" and not loops:
                d, c = state.get(node[3], [0.0, 0.0])
                last[node[3]] = (d, 2 * math.pi * (c + d * node[4]) / CLOCK_HZ)

    visit(nodes, ())
    return last


def _tree(lowered) -> Any:
    return backends._program_tree(_Backend(), lowered)


def _export_finals(lowered, tones: int) -> dict[int, tuple[float, float]]:
    """Each tone's (frequency, phase) at its last drive, from format /1."""
    program = lowered.export_to_controller()
    natives = {line["line"]: line["native_frequency_hz"] for line in program["lines"]}
    out = {}
    for event in program["events"]:
        if event["kind"] == "drive" and event["line"] < tones:
            frequency = event.get("frequency_hz", event.get("frequency"))
            out[event["line"]] = (frequency - natives[event["line"]], event["phase_rad"])
    return out


def _same(got: dict, want: dict, where: str) -> None:
    assert got.keys() == want.keys(), where
    for tone, ((d1, p1), (d2, p2)) in ((t, (got[t], want[t])) for t in got):
        assert d1 == pytest.approx(d2, rel=1e-12, abs=1e-6), f"{where}: tone {tone}"
        off = math.remainder(p1 - p2, 2 * math.pi)
        assert abs(off) <= 1e-6 + 1e-12 * max(abs(p1), abs(p2)), f"{where}: tone {tone} off {off}"


@pytest.mark.parametrize("policy", POLICIES)
def test_the_walk_read_in_closed_form_ends_each_tone_as_the_unrolled_loop(policy):
    """At a few rounds, the closed-form reading of the kept loop's tree ends
    each tone at the frequency and phase that format /1 gives the kept loop
    walked round by round and the loop written out."""
    for seed in range(24):
        program = _program(seed)
        rounds, tones = program["rounds"], program["tones"]
        where = f"seed {seed}, {policy}:\n{_source(program, rounds)}"
        kept = _lowered(program, rounds, policy)
        read = closed_form(_tree(kept)[1])
        _same(read, _export_finals(kept, tones), where)
        unrolled = _lowered(program, rounds, policy, unroll=100_000)
        _same(read, _export_finals(unrolled, tones), where + "(unrolled)")


_CHILD = """
import json, resource, sys, time
sys.path.insert(0, {root!r})
from tests.test_held_back_shifts_walk import _lowered, _program, _tree, closed_form
program = _program({seed})
t0 = time.perf_counter()
lowered = _lowered(program, {rounds}, {policy!r})
tree = _tree(lowered)
read = closed_form(tree[1])
seconds = time.perf_counter() - t0
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
mb = rss / (1024 * 1024 if sys.platform == "darwin" else 1024)
def count(nodes):
    return sum(1 + (count(n[2]) if n[0] == "for" else 0) for n in nodes)
read = {{str(k): v for k, v in read.items()}}
print(json.dumps({{"read": read, "seconds": seconds, "mb": mb, "nodes": count(tree[1])}}))
"""


def _child(seed: int, rounds: int, policy: str) -> dict:
    import pathlib

    root = str(pathlib.Path(__file__).resolve().parents[1])
    code = _CHILD.format(root=root, seed=seed, rounds=rounds, policy=policy)
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=600
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.level2
@pytest.mark.parametrize("policy", POLICIES)
def test_1e8_rounds_are_read_through_the_walk_in_bounded_time_and_memory(policy):
    """A loop of 1e8 rounds whose tones' lines wait before each shift
    compiles, passes the controller check and is read through the walk in
    about the time and memory of 2000 rounds, with as many nodes, each tone
    ending at its frequency shifted by every round."""
    for seed in (0, 1, 2):
        program = _program(seed)
        small, large = _child(seed, 2000, policy), _child(seed, 100_000_000, policy)
        where = f"seed {seed}, {policy}: {small} {large}\n{_source(program, 100_000_000)}"
        assert large["nodes"] == small["nodes"], where
        assert large["seconds"] < 10 * small["seconds"] + 5.0, where
        assert large["mb"] < small["mb"] + 64, where
        outer = program["nested"] or 1
        for i in range(program["tones"]):
            before = program["before"][i][0]
            per_round = sum(
                v for kind, j, v in program["body"] if kind == "shift_frequency" and j == i
            )
            d, phase = large["read"][str(i)]
            assert d == pytest.approx(before + per_round * outer * 100_000_000, rel=1e-12), where
            assert math.isfinite(phase), where
