# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A change of a tone's phase or frequency starts no earlier than its line
is ready: after the waits, pulses and syncs before it on that line. So its
``start_cycles`` is the cycle it takes effect at, in the scheduled-program
tree, in the controller export and in the simulator, with its loops kept
rolled or written out, under every policy.

- Three programs that placed a change before that cycle: in a loop of one
  round after waits (a change listed at cycle 0 that takes effect at 64), in
  a kept loop after a drive on its tone (a change before that drive), and
  after a sync.
- Changes after waits and syncs, outside loops and in kept loops, in a
  kernel called with its own schedule, and after a kept call whose
  definition holds the line.
- Random programs of drives, waits, syncs, frequency changes and loops:
  every change starts at or after its line and its tone are free, and the
  phases the tree's starts give each drive are the export's.
"""

from __future__ import annotations

import collections
import importlib.util
import math
import random
import re
from pathlib import Path
from typing import Any

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse._native import _cudaq_pulse_native as native
from cudaq_pulse.ops import (
    drive,
    get_drive_line,
    set_frequency,
    shift_frequency,
    square,
    sync,
    wait,
)

from tests._handles import Q
from tests.test_calls_kept import LIMITS

POLICIES = ["asap", "alap", "rcp", "alap_rcp"]
CHANGES = ("shift_frequency", "set_frequency")
# Every loop kept rolled; every loop written out.
ROLLED, WRITTEN_OUT = 0, 10**6


def seed_23(a, b, df: float):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    for _ in range(1):
        wait(d1, 32)
        drive(d0, square(40, 0.1))
        wait(d0, 56)
        for _ in range(1):
            wait(d1, 32)
            set_frequency(d0.tone, 5002264818.8)
            shift_frequency(d0.tone, df / 4)
            shift_frequency(d1.tone, df / 4)
            shift_frequency(d1.tone, 729855.9)
        drive(d1, square(64, 0.1))
        shift_frequency(d0.tone, -df)
    sync(d0, d1)
    shift_frequency(d0.tone, df)
    shift_frequency(d1.tone, df / 4)
    drive(d0, square(16, 0.1))
    drive(d1, square(16, 0.1))


def seed_23_merged(a, b, df: float):
    """seed_23 with the two shifts of d1's tone in the inner loop as one."""
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    for _ in range(1):
        wait(d1, 32)
        drive(d0, square(40, 0.1))
        wait(d0, 56)
        for _ in range(1):
            wait(d1, 32)
            set_frequency(d0.tone, 5002264818.8)
            shift_frequency(d0.tone, df / 4)
            shift_frequency(d1.tone, df / 4 + 729855.9)
        drive(d1, square(64, 0.1))
        shift_frequency(d0.tone, -df)
    sync(d0, d1)
    shift_frequency(d0.tone, df)
    shift_frequency(d1.tone, df / 4)
    drive(d0, square(16, 0.1))
    drive(d1, square(16, 0.1))


def seed_36(a, b, df: float):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    drive(d0, square(24, 0.1))
    for _ in range(2):
        wait(d1, 32)
        set_frequency(d0.tone, 5.1e9 + 3852375.2)
        shift_frequency(d1.tone, -df)
    set_frequency(d0.tone, 5.0e9 + -66235.0)
    wait(d0, 8)
    drive(d0, square(16, 0.1))
    drive(d1, square(16, 0.1))


def seed_5(a, b, df: float):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    wait(d1, 8)
    for _ in range(1):
        drive(d1, square(16, 0.1))
        sync(d0, d1)
        shift_frequency(d0.tone, df / 4)
    for _ in range(2):
        drive(d1, square(16, 0.1))
        drive(d0, square(16, 0.1))
    shift_frequency(d0.tone, -df)
    shift_frequency(d0.tone, 4409760.0)
    drive(d1, square(24, 0.1))
    drive(d0, square(16, 0.1))
    drive(d1, square(16, 0.1))


DF = 1234567.0
# Each change of each program, in the order it runs, as (line, kind, hertz).
SEEDS: dict[str, tuple[Any, list[tuple[int, str, float]]]] = {
    "seed 23": (
        seed_23,
        [
            (0, "set_frequency", 5002264818.8),
            (0, "shift_frequency", DF / 4),
            (1, "shift_frequency", DF / 4),
            (1, "shift_frequency", 729855.9),
            (0, "shift_frequency", -DF),
            (0, "shift_frequency", DF),
            (1, "shift_frequency", DF / 4),
        ],
    ),
    "seed 36": (
        seed_36,
        [
            (0, "set_frequency", 5.1e9 + 3852375.2),
            (1, "shift_frequency", -DF),
            (0, "set_frequency", 5.1e9 + 3852375.2),
            (1, "shift_frequency", -DF),
            (0, "set_frequency", 5.0e9 - 66235.0),
        ],
    ),
    "seed 5": (
        seed_5,
        [
            (0, "shift_frequency", DF / 4),
            (0, "shift_frequency", -DF),
            (0, "shift_frequency", 4409760.0),
        ],
    ),
}
# Where each program's changes take effect, in the order they run: after
# the waits and syncs before each on its line.
STARTS = {
    "seed 23": [128, 128, 64, 64, 128, 128, 128],
    "seed 36": [56, 32, 56, 64, 56],
    "seed 5": [24, 80, 80],
}


def _lowered(kernel, threshold: int | None, policy: str = "alap", *values) -> Any:
    compiled = pulse.compile(pulse.kernel(kernel), schedule=policy, unroll_threshold=threshold)
    return compiled.lower(Q[0], Q[1], *values)


def _run(sites: list[Any]) -> list[tuple]:
    """The tree's nodes in the order they run, each loop's rounds written
    out: (kind, line, tone, start, duration) for a drive, a wait or a change
    of frequency, ("sync", lines) for a sync."""
    out: list[tuple] = []

    def walk(nodes: list[Any], rounds: tuple[int, ...]) -> None:
        for node in nodes:
            if node[0] == "for":
                for k in range(node[1]):
                    walk(node[2], (*rounds, k))
            elif node[0] == "sync":
                out.append(("sync", tuple(node[2])))
            elif node[0] in ("drive", "wait", *CHANGES):
                start = node[4] + sum(k * s for k, s in zip(rounds, node[6], strict=True))
                out.append((node[0], node[2], node[3], start, node[5]))

    walk(sites, ())
    return out


def _late(run: list[tuple]) -> list[tuple]:
    """The changes of *run* that start before their line or their tone is
    free there: before the end of the ops before them on the line (a sync
    holds each of its lines until the last of them is free), the end of the
    drives on the tone, or a change of the tone before them."""
    line_free: dict[int, int] = collections.defaultdict(int)
    tone_free: dict[int, int] = collections.defaultdict(int)
    early = []
    for item in run:
        if item[0] == "sync":
            met = max(line_free[line] for line in item[1])
            for line in item[1]:
                line_free[line] = met
        elif item[0] in CHANGES:
            _, _, tone, start, _ = item
            if start < max(line_free[tone], tone_free[tone]):
                early.append((item, max(line_free[tone], tone_free[tone])))
            tone_free[tone] = max(tone_free[tone], start)
        else:
            kind, line, tone, start, duration = item
            line_free[line] = max(line_free[line], start + duration)
            if kind == "drive":
                tone_free[tone] = max(tone_free[tone], start + duration)
    return early


def _phases(run: list[tuple], amounts: list[tuple[int, str, float]], natives, clock_hz):
    """Each drive's (phase in turns, frequency) at its (line, start), from
    the tree's starts and the changes' amounts: a tone turns at its
    frequency's offset from the line's native frequency from each change."""
    state = {tone: [0.0, 0, 0.0] for tone in natives}
    by_tone = {tone: iter([a for a in amounts if a[0] == tone]) for tone in natives}
    found = {}
    for item in run:
        if item[0] == "sync" or item[0] == "wait":
            continue
        kind, line, tone, start, _ = item
        offset, since, turns = state[tone]
        now = turns + offset * (start - since) / clock_hz
        if kind == "drive":
            found[(line, start)] = (now, natives[tone] + offset)
            continue
        _, said, hertz = next(by_tone[tone])
        assert said == kind
        offset = offset + hertz if kind == "shift_frequency" else hertz - natives[tone]
        state[tone] = [offset, start, now]
    return found


def _agrees_with_export(scheduled, amounts) -> None:
    """The phase and frequency the tree's starts give each drive are the
    ones the export gives it."""
    exported = scheduled.export_to_controller()
    natives = {k: line["native_frequency_hz"] for k, line in enumerate(exported["lines"])}
    run = _run(scheduled._module.site_tree()[1])
    phases = _phases(run, amounts, natives, exported["clock_ghz"] * 1e9)
    drives = [event for event in exported["events"] if event["kind"] == "drive"]
    assert drives
    for event in drives:
        turns, hertz = phases[(event["line"], event["start_cycles"])]
        apart = math.remainder(2 * math.pi * turns - event["phase_rad"], 2 * math.pi)
        assert abs(apart) < 1e-6, (event, 2 * math.pi * turns)
        assert hertz == pytest.approx(event["frequency_hz"], abs=1e-3)


def _starts(scheduled) -> list[int]:
    return [item[3] for item in _run(scheduled._module.site_tree()[1]) if item[0] in CHANGES]


@pytest.mark.level0
@pytest.mark.parametrize("name", list(SEEDS))
def test_a_change_starts_where_it_takes_effect_rolled_or_written_out(name):
    kernel, amounts = SEEDS[name]
    forms = {t: _lowered(kernel, t, "alap", DF) for t in (ROLLED, None, WRITTEN_OUT)}
    for scheduled in forms.values():
        assert _starts(scheduled) == STARTS[name]
        assert not _late(_run(scheduled._module.site_tree()[1]))
        _agrees_with_export(scheduled, amounts)
    states = [
        np.asarray(pulse.simulate(s, levels=2, seed=7).density_matrix) for s in forms.values()
    ]
    for state in states[1:]:
        np.testing.assert_allclose(state, states[0], atol=1e-9)


def test_the_simulator_makes_the_change_at_its_start():
    """The second shift of d1's tone in seed 23 starts at 64, with the one
    before it: merged into that one, the simulated state is the same."""
    for threshold in (ROLLED, WRITTEN_OUT):
        written = _lowered(seed_23, threshold, "alap", DF)
        merged = _lowered(seed_23_merged, threshold, "alap", DF)
        np.testing.assert_allclose(
            np.asarray(pulse.simulate(written, levels=2, seed=7).density_matrix),
            np.asarray(pulse.simulate(merged, levels=2, seed=7).density_matrix),
            atol=1e-9,
        )


def after_a_wait(a, b):
    d0 = get_drive_line(a)
    drive(d0, square(40, 0.25))
    wait(d0, 32)
    shift_frequency(d0.tone, 2.0e6)
    drive(d0, square(40, 0.25))


def after_a_sync(a, b):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    drive(d1, square(200, 0.1))
    drive(d0, square(40, 0.25))
    sync(d0, d1)
    shift_frequency(d0.tone, 2.0e6)
    drive(d0, square(40, 0.25))
    drive(d1, square(16, 0.1))


def after_waits_in_kept_loops(a, b):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    drive(d0, square(24, 0.1))
    for _ in range(3):
        wait(d0, 32)
        shift_frequency(d0.tone, 1.0e6)
        wait(d1, 56)
        drive(d0, square(24, 0.1))
    drive(d1, square(16, 0.1))


def after_syncs_in_kept_loops(a, b):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    for _ in range(3):
        drive(d1, square(64, 0.1))
        for _ in range(2):
            sync(d0, d1)
            set_frequency(d0.tone, 5.0e9 + 3.0e6)
            shift_frequency(d1.tone, -2.0e6)
            wait(d1, 8)
        drive(d0, square(16, 0.1))
    drive(d0, square(16, 0.1))
    drive(d1, square(16, 0.1))


AFTER = {
    "after a wait": (after_a_wait, [(0, "shift_frequency", 2.0e6)], [72]),
    "after a sync": (after_a_sync, [(0, "shift_frequency", 2.0e6)], [200]),
    "after waits in a kept loop": (
        after_waits_in_kept_loops,
        [(0, "shift_frequency", 1.0e6)] * 3,
        None,
    ),
    "after syncs in a kept loop": (
        after_syncs_in_kept_loops,
        [(0, "set_frequency", 5.0e9 + 3.0e6), (1, "shift_frequency", -2.0e6)] * 6,
        None,
    ),
}


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("name", list(AFTER))
def test_a_change_after_waits_and_syncs_starts_once_its_line_is_ready(name, policy):
    kernel, amounts, starts = AFTER[name]
    written = _lowered(kernel, WRITTEN_OUT, policy)
    rolled = _lowered(kernel, ROLLED, policy)
    for scheduled in (written, rolled):
        run = _run(scheduled._module.site_tree()[1])
        assert not _late(run)
        _agrees_with_export(scheduled, amounts)
    if starts is not None and policy in ("asap", "rcp"):
        assert _starts(written) == starts
    assert _starts(rolled) == _starts(written)


@pulse.kernel(schedule="asap")
def gate_with_a_wait(q):
    d = get_drive_line(q)
    drive(d, square(40, 0.2))
    wait(d, 32)
    shift_frequency(d.tone, 2.0e6)
    drive(d, square(40, 0.2))
    wait(d, 32)


def rounds_of_the_gate(a, b):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    drive(d1, square(64, 0.1))
    for _ in range(3):
        gate_with_a_wait(a)
        sync(d0, d1)
        shift_frequency(d0.tone, 1.0e6)
        drive(d0, square(16, 0.1))


@pytest.mark.parametrize("policy", ["asap", "alap"])
def test_a_change_in_and_after_a_kernel_with_its_own_schedule(policy):
    amounts = [(0, "shift_frequency", 2.0e6), (0, "shift_frequency", 1.0e6)] * 3
    for threshold in (ROLLED, WRITTEN_OUT):
        scheduled = _lowered(rounds_of_the_gate, threshold, policy)
        assert not _late(_run(scheduled._module.site_tree()[1]))
        _agrees_with_export(scheduled, amounts)
        # In each round: after the gate's wait, then after its last wait.
        assert _starts(scheduled) == [72, 144, 232, 304, 392, 464]


_T = "!pulse.drive_line, !pulse.tone"
_DRIVE = "!pulse.drive_line, !pulse.waveform, !pulse.tone"
_WAIT = "(!pulse.drive_line, !pulse.duration) -> !pulse.drive_line"


def _at(start: int, cycles: int) -> str:
    return f"<{{duration_cycles = {cycles} : i64, start_cycles = {start} : i64}}>"


# A definition that drives, waits, changes its tone, drives and holds its
# line 32 cycles more; a caller that changes the tone after the call.
KEPT_CALL = f"""
module {{
  func.func private @gate(%d: !pulse.drive_line, %t: !pulse.tone) -> ({_T})
      attributes {{pulse.length_cycles = 144 : i64,
                   pulse.schedule_state = #pulse.schedule_state<timed>}} {{
    %n40 = arith.constant 40 : i64
    %n32 = arith.constant 32 : i64
    %amp = arith.constant 0.25 : f64
    %zero = arith.constant 0.0 : f64
    %hz = arith.constant 2.0e6 : f64
    %w = pulse.square %n40, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %hold = pulse.duration_from_int %n32 : (i64) -> !pulse.duration
    %d1, %t1 = pulse.drive %d, %w, %t {_at(0, 40)} : {_DRIVE} -> {_T}
    %d2 = pulse.wait %d1, %hold {_at(40, 32)} : {_WAIT}
    %t2 = pulse.shift_frequency %t1, %hz {_at(72, 0)} : !pulse.tone, f64 -> !pulse.tone
    %d3, %t3 = pulse.drive %d2, %w, %t2 {_at(72, 40)} : {_DRIVE} -> {_T}
    %d4 = pulse.wait %d3, %hold {_at(112, 32)} : {_WAIT}
    return %d4, %t3 : {_T}
  }}
  func.func @shot(%q: !pulse.qudit) {{
    %n16 = arith.constant 16 : i64
    %amp = arith.constant 0.25 : f64
    %zero = arith.constant 0.0 : f64
    %hz = arith.constant 1.0e6 : f64
    %w = pulse.square %n16, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({_T})
    %d1, %t1 = pulse.call @gate(%d, %t) : ({_T}) -> ({_T})
    %t2 = pulse.shift_frequency %t1, %hz : !pulse.tone, f64 -> !pulse.tone
    %d2, %t3 = pulse.drive %d1, %w, %t2 : {_DRIVE} -> {_T}
    return
  }}
}}
"""


@pytest.mark.parametrize("policy", POLICIES)
def test_a_change_after_a_kept_call_waits_for_the_line_the_call_holds(policy):
    module = native.MLIRPipeline().parse_to_module(KEPT_CALL)
    module.schedule(policy, **(LIMITS if "rcp" in policy else {}))
    module.run_passes(["pulse-verify"])
    text = module.print()
    call = re.search(r"pulse\.call @gate.*start_cycles = (\d+)", text)
    after = re.search(r"pulse\.shift_frequency %\S+#1, .*start_cycles = (\d+)", text)
    assert call and after
    # The definition holds the line until cycle 144 of the call.
    assert int(after.group(1)) == int(call.group(1)) + 144


def _random_kernel(seed: int, folder: Path) -> tuple[Any, list[tuple[int, str, float]]]:
    """A kernel of random drives, waits, syncs, frequency changes and loops
    on two qudits, written to a file of its own so that it is traced as any
    kernel is; and its changes in the order they run."""
    rng = random.Random(seed)
    body: list[str] = []
    # Each change's (line, kind, hertz), and the loops around it.
    changes: list[tuple[tuple[int, ...], tuple[int, str, float]]] = []

    def statements(depth: int, indent: str, trips: tuple[int, ...]) -> None:
        for _ in range(rng.randint(2, 6)):
            pick = rng.random()
            line = rng.choice((0, 1))
            if pick < 0.25:
                body.append(f"{indent}drive(d{line}, square({rng.choice((16, 24, 40))}, 0.1))")
            elif pick < 0.42:
                body.append(f"{indent}wait(d{line}, {rng.choice((8, 16, 32, 56))})")
            elif pick < 0.52:
                body.append(f"{indent}sync(d0, d1)")
            elif pick < 0.82:
                if rng.random() < 0.7:
                    hertz = round(rng.choice((-1, 1)) * rng.uniform(1e5, 5e6), 1)
                    body.append(f"{indent}shift_frequency(d{line}.tone, {hertz!r})")
                    changes.append((trips, (line, "shift_frequency", hertz)))
                else:
                    hertz = round((5.0e9 if line == 0 else 5.1e9) + rng.uniform(-4e6, 4e6), 1)
                    body.append(f"{indent}set_frequency(d{line}.tone, {hertz!r})")
                    changes.append((trips, (line, "set_frequency", hertz)))
            elif depth < 2:
                count = rng.randint(1, 4)
                body.append(f"{indent}for _ in range({count}):")
                changes.append(((), (-1, "for", count)))
                statements(depth + 1, indent + "    ", (*trips, count))
                changes.append(((), (-1, "end", 0)))
            else:
                body.append(f"{indent}drive(d{line}, square(24, 0.1))")

    statements(0, "    ", ())
    source = "\n".join(
        [
            "from cudaq_pulse.ops import drive, get_drive_line, set_frequency, "
            "shift_frequency, square, sync, wait",
            "",
            "",
            "def program(a, b):",
            "    d0 = get_drive_line(a)",
            "    d1 = get_drive_line(b)",
            *body,
            "    drive(d0, square(16, 0.1))",
            "    drive(d1, square(16, 0.1))",
            "",
        ]
    )
    path = folder / f"random_tone_change_{seed}.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # The changes in the order they run: each loop's body once a round.
    def expand(items: list, at: int) -> tuple[list, int]:
        out: list = []
        while at < len(items):
            _, item = items[at]
            if item[1] == "for":
                inner, after = expand(items, at + 1)
                out += inner * item[2]
                at = after
            elif item[1] == "end":
                return out, at + 1
            else:
                out.append(item)
                at += 1
        return out, at

    return module.program, expand(changes, 0)[0]


def _random_check(seeds, policies, folder: Path) -> None:
    for seed in seeds:
        kernel, amounts = _random_kernel(seed, folder)
        for policy in policies:
            for threshold in (ROLLED, None, WRITTEN_OUT):
                scheduled = _lowered(kernel, threshold, policy)
                run = _run(scheduled._module.site_tree()[1])
                assert not _late(run), (seed, policy, threshold, _late(run)[:2])
                _agrees_with_export(scheduled, amounts)


def test_random_programs_start_each_change_where_it_takes_effect(tmp_path):
    _random_check(range(8), ("asap", "alap"), tmp_path)


@pytest.mark.level2
def test_many_random_programs_start_each_change_where_it_takes_effect(tmp_path):
    _random_check(range(8, 160), POLICIES, tmp_path)
