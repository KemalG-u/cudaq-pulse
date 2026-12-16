# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Random kept loops that shift tones' frequencies every round, the first
rounds' shifts held back to drives before the loop: the export that moves
the tones on in closed form (version=2) ends every tone at the frequency and
phase of the export that walks the rounds out (version=1), and of the same
kernel with its loops unrolled; at 1e7 rounds and more it has as many
events as at fewer. Half the programs wait on a tone's line before each
shift of it."""

from __future__ import annotations

import math
import random

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.compiler import DEFAULT_PASSES

from tests._handles import ladder_target

pytestmark = pytest.mark.level2

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
SEEDS = 32
_NO_TONE_CHANGES = ["play", "readout", "wait", "sync", "branch", "loop"]
_SHIFTS = (1000.0, -250.0, 3.5e4, 0.5)


def _program(seed: int, waits: bool = False) -> dict:
    """The program of *seed*; with *waits*, each shift of a tone follows a
    wait on its line in the body."""
    rng = random.Random(seed)
    tones = rng.choice([1, 1, 2, 3])
    body = [("wait", tones, rng.randrange(1, 40))]
    shifted = rng.sample(range(tones), rng.randrange(1, tones + 1))
    for i in range(tones):
        if i in shifted:
            body.append(("shift_frequency", i, rng.choice(_SHIFTS)))
        if rng.random() < 0.25:
            body.append(("shift_phase", i, rng.choice([0.3, -1.1])))
        if rng.random() < 0.2:
            body.append(("wait", i, rng.randrange(1, 9)))
        if rng.random() < 0.15:
            body.append(("drive", i, rng.choice([4, 12])))
    rng.shuffle(body)
    if waits:
        lengths = random.Random(-1 - seed)
        body = [
            op
            for kind, i, value in body
            for op in ([("wait", i, lengths.randrange(1, 9))] if kind == "shift_frequency" else [])
            + [(kind, i, value)]
        ]
    return {
        "tones": tones,
        # Each tone: its first shift, before or after its drive, and the
        # length of that drive (how long the loop's first shifts are held).
        "before": [
            (rng.choice([1e5, -3e6, 0.0]), rng.random() < 0.5, rng.randrange(4, 400))
            for _ in range(tones)
        ],
        "body": body,
        "nested": rng.choice([0, 0, 0, 2, 3]),
        "rounds": rng.choice([3, 4, 5, 7, 40, 300, 1000]),
        "supports": rng.choice([None, _NO_TONE_CHANGES]),
        # A limit of drives at once walks the program's segments too.
        "limited": rng.random() < 0.3,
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
        elif kind == "drive":
            lines.append(f"{pad}    drive(d[{i}], square({value}, 0.1))")
        else:
            lines.append(f"{pad}    {kind}(d[{i}].tone, {value!r})")
    if program["nested"]:
        lines.append(f"{pad}drive(d[{tones}], square(4, 0.1))")
    lines.append("    sync(*d)")
    for i in range(tones):
        lines.append(f"    shift_phase(d[{i}].tone, 0.5)")
        lines.append(f"    wait(d[{i}], {5 + 3 * i})")
        lines.append(f"    drive(d[{i}], square(4, 0.1))")
    return "\n".join(lines) + "\n"


def _lowered(program: dict, rounds: int, policy: str, unroll: int = 0):
    scope: dict = {}
    exec(_source(program, rounds), scope)  # noqa: S102
    tones = program["tones"]
    target = ladder_target(tones + 1, clock_ghz=1.0)
    lines = list(range(tones + 1))
    return pulse.compile(
        pulse.kernel(scope["kern"], unroll_threshold=unroll),
        control_system=pulse.ControlSystem(
            controllers=[pulse.Controller(drive_lines=lines, supports=program["supports"])],
            max_concurrent_drives=tones + 1 if program["limited"] else None,
        ),
        quantum_system=target,
        passes=[p for p in DEFAULT_PASSES if p is not pulse.Pass.FUSE_PULSES],
        schedule=policy,
    ).lower(target.qudits[: tones + 1])


def _plays(events, out):
    for e in events:
        if e["kind"] == "loop":
            _plays(e["body"], out)
        elif e["kind"] == "play":
            out.append(e)
    return out


def _events(events) -> int:
    return sum(1 + (_events(e["body"]) if e["kind"] == "loop" else 0) for e in events)


def _finals(lowered, tones: int, version: int) -> list:
    """The frequency and phase of each tone's last drive."""
    if version == 1:
        drives = [e for e in lowered.export_to_controller()["events"] if e["kind"] == "drive"]
        return [
            (e.get("frequency_hz", e.get("frequency")), e["phase_rad"]) for e in drives[-tones:]
        ]
    plays = _plays(lowered.export_to_controller(version=2)["events"], [])
    played = [p["tones"][0] for p in plays[-tones:]]
    return [(t.get("frequency_hz", t.get("frequency")), t["phase_rad"]) for t in played]


def _assert_same(got: list, want: list, where: str) -> None:
    assert len(got) == len(want), where
    for (f1, p1), (f2, p2) in zip(got, want, strict=True):
        assert f1 == pytest.approx(f2, rel=1e-12, abs=1e-6), where
        assert p1 is not None and p2 is not None, where
        off = math.remainder(p1 - p2, 2 * math.pi)
        assert abs(off) <= 1e-6 + 1e-12 * max(abs(p1), abs(p2)), f"{where}: phase off by {off}"


def _programs(seeds: int = SEEDS, waits_too: bool = True):
    """Each seed's program, then (with *waits_too*) each seed's with a wait
    before every shift."""
    for waits in (False, True) if waits_too else (False,):
        for seed in range(seeds):
            yield f"seed {seed}{', waits' if waits else ''}", _program(seed, waits)


@pytest.mark.parametrize("policy", POLICIES)
def test_held_back_shifts_move_on_as_the_walked_rounds_and_the_unrolled_loop_do(policy):
    # A kept loop ends each tone at the frequency and phase of its unrolled
    # copy (no change is made before its tone's last drive ends, rolled or
    # not), and version=2's closed form at those of version=1's walk.
    for name, program in _programs():
        tones, rounds = program["tones"], program["rounds"]
        where = f"{name}, {policy}:\n{_source(program, rounds)}"
        kept = _lowered(program, rounds, policy)
        two = _finals(kept, tones, 2)
        _assert_same(two, _finals(kept, tones, 1), where)
        if rounds * (program["nested"] or 1) <= 1000:
            unrolled = _lowered(program, rounds, policy, unroll=100_000)
            _assert_same(two, _finals(unrolled, tones, 1), where + "(unrolled)")


@pytest.mark.parametrize("policy", POLICIES)
def test_held_back_shifts_export_as_many_events_at_1e7_rounds(policy):
    # The shifts of tones whose lines the body leaves idle move on in closed
    # form and export as many events at 1e7 and 1e8 + 1 rounds as at 1e4.
    # A loop whose lines move at periods of their own is written out round
    # by round by format /2: such a loop is read through the walk.
    checked = 0
    for name, program in _programs(SEEDS // 2, waits_too=False):
        tones = program["tones"]
        driven = {i for kind, i, _ in program["body"] if kind == "drive"}
        per_round = [0.0] * tones
        for kind, i, value in program["body"]:
            if kind == "shift_frequency":
                per_round[i] += value
        # A drive of a shifted tone in the body plays at another frequency
        # each round; and 1e8 rounds of more than 1 kHz a round leave every
        # controller's band. A tone's line that waits or drives in the body
        # moves at a period of its own, which format /2 writes out.
        if any(per_round[i] for i in driven) or max(abs(f) for f in per_round) > 1000.0:
            continue
        if any(kind in ("wait", "drive") and i < tones for kind, i, _ in program["body"]):
            continue
        checked += 1
        where = f"{name}, {policy}:\n{_source(program, 10_000)}"
        counts = {}
        finals = {}
        for rounds in (10_000, 10_000_000, 100_000_001):
            lowered = _lowered(program, rounds, policy)
            counts[rounds] = _events(lowered.export_to_controller(version=2)["events"])
            finals[rounds] = _finals(lowered, tones, 2)
        assert counts[10_000] == counts[10_000_000] == counts[100_000_001], where
        outer = program["nested"] or 1
        for rounds in (10_000_000, 100_000_001):
            more = outer * (rounds - 10_000)
            for i, ((f, phase), (f0, _)) in enumerate(
                zip(finals[rounds], finals[10_000], strict=True)
            ):
                assert phase is not None, where
                assert f == pytest.approx(f0 + per_round[i] * more, rel=1e-12, abs=1e-3), where
    assert checked >= 5
