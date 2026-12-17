# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A kept loop that retunes a tone plays each drive of that tone at the start,
frequency and phase of the same loop written out, under the four schedules."""

from __future__ import annotations

import math

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import CompilationError, Controller, ControlSystem
from cudaq_pulse._program_pieces import legal_cuts, programs_at
from cudaq_pulse.compiler import DEFAULT_PASSES
from cudaq_pulse.ops import (
    drive,
    get_drive_line,
    get_readout_line,
    readout,
    shift_frequency,
    shift_phase,
    square,
    sync,
    wait,
)

from tests._handles import LADDER, Q, ladder_target
from tests.test_program_split import THREE, assert_same_phases, pulse_phases

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
TARGET = ladder_target(2, clock_ghz=1.0)
# Each case below that main places otherwise than written out is a strict
# xfail: the fix that places it as written out turns it into a pass and
# removes the mark.
ON_MAIN = pytest.mark.xfail(strict=True, reason="placed otherwise than written out on main")


def _on_main(values, failing):
    return [pytest.param(v, marks=ON_MAIN) if v in failing else v for v in values]


SYSTEM = ControlSystem(controllers=[Controller(drive_lines=[0, 1], readout_lines=[1])])


def _drives(body, policy: str, unroll: int) -> list[tuple[int, int, float, float]]:
    # The drives of the retuned tone, on line 0. Without fusing pulses:
    # written out, two drives of the tone that meet are fused into one,
    # which a kept loop's last round and the drive after it are not.
    kernel = pulse.kernel(body, unroll_threshold=unroll)
    compiled = pulse.compile(
        kernel,
        control_system=SYSTEM,
        quantum_system=TARGET,
        passes=[p for p in DEFAULT_PASSES if p is not pulse.Pass.FUSE_PULSES],
        schedule=policy,
    )
    program = compiled.lower(*TARGET.qudits[: body.__code__.co_argcount]).export_to_controller()
    return [
        (e["line"], e["start_cycles"], e.get("frequency_hz"), e["phase_rad"])
        for e in program["events"]
        if e["kind"] == "drive" and e["line"] == 0
    ]


def _assert_as_written_out(kept_body, policy: str, written_body=None) -> None:
    kept = _drives(kept_body, policy, 0)
    written = _drives(written_body or kept_body, policy, 10**6)
    assert [k[:3] for k in kept] == [w[:3] for w in written]
    assert [k[3] for k in kept] == pytest.approx([w[3] for w in written], abs=1e-9)


def shift_wait_drive_shift_back(q):
    # A round that opens and closes with a change of one tone: the first is
    # made where the round before left the tone, before the wait.
    d = get_drive_line(q)
    drive(d, square(16, 0.1))
    for _ in range(5):
        shift_frequency(d.tone, 1.0e6)
        wait(d, 50)
        drive(d, square(16, 0.1))
        shift_frequency(d.tone, -1.0e6)
    drive(d, square(16, 0.1))


def sync_with_a_line_late_from_the_round_before(q, r):
    # The round meets line e, still driven from the round before, at a sync
    # after a wait on d: the change is where the sync leaves d.
    d, e = get_drive_line(q), get_drive_line(r)
    for _ in range(4):
        shift_frequency(d.tone, 1.0e6)
        wait(d, 5)
        sync(d, e)
        drive(d, square(16, 0.1))
        drive(e, square(80, 0.1))
    drive(d, square(16, 0.1))


def held_back_beside_two_rounds(q, r):
    # Tone d held by a 400-cycle drive past both rounds of a loop that
    # drives another line: each change waits for the tone, in both rounds.
    d, e = get_drive_line(q), get_drive_line(r)
    drive(d, square(400, 0.05))
    for _ in range(2):
        drive(e, square(50, 0.1))
        shift_frequency(d.tone, 1.0e6)
    drive(d, square(16, 0.1))


def held_back_in_an_inner_loop(q, r):
    # The same, the change in an outer loop around an inner one.
    d, e = get_drive_line(q), get_drive_line(r)
    drive(d, square(1000, 0.05))
    for _ in range(3):
        for _ in range(3):
            drive(e, square(40, 0.1))
        shift_frequency(d.tone, 1.0e6)
    drive(d, square(16, 0.1))


def held_back_in_a_measured_branch(q, r):
    # The change in a measured branch of each of two rounds.
    d, e, m = get_drive_line(q), get_drive_line(r), get_readout_line(r)
    drive(d, square(400, 0.05))
    for _ in range(2):
        drive(e, square(20, 0.1))
        sync(e, m)
        if readout(m, square(30, 0.05)):
            shift_frequency(d.tone, 1.0e6)
    drive(d, square(16, 0.1))


def held_back_beside_a_stated_period(q, r):
    # A loop of a stated period of 50 (a stated loop is never written out).
    d, e = get_drive_line(q), get_drive_line(r)
    drive(d, square(400, 0.05))
    for _ in range(4):
        pulse.round_period(50)
        drive(e, square(10, 0.1))
        shift_frequency(d.tone, 1.0e6)
    drive(d, square(16, 0.1))


def beside_a_period_written_out(q, r):
    # The loop above written out: each round 50 cycles on line e.
    d, e = get_drive_line(q), get_drive_line(r)
    drive(d, square(400, 0.05))
    for _ in range(4):
        drive(e, square(10, 0.1))
        wait(e, 40)
        shift_frequency(d.tone, 1.0e6)
    drive(d, square(16, 0.1))


def held_back_in_some_rounds(q, r):
    # Tone d free after the second round of ten begins: written out, the
    # first changes wait for it and the later ones do not.
    d, e = get_drive_line(q), get_drive_line(r)
    drive(d, square(120, 0.05))
    for _ in range(10):
        drive(e, square(50, 0.1))
        shift_frequency(d.tone, 1.0e6)
    drive(d, square(16, 0.1))


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    "body",
    [
        shift_wait_drive_shift_back,
        sync_with_a_line_late_from_the_round_before,
        held_back_beside_two_rounds,
        held_back_in_an_inner_loop,
        held_back_in_a_measured_branch,
    ],
    ids=lambda body: body.__name__,
)
def test_a_kept_retune_plays_as_written_out(body, policy):
    _assert_as_written_out(body, policy)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_stated_period_retune_plays_as_its_rounds_written_out(policy):
    _assert_as_written_out(held_back_beside_a_stated_period, policy, beside_a_period_written_out)


@pytest.mark.parametrize("policy", _on_main(POLICIES, ("rcp", "alap_rcp")))
def test_a_retune_held_back_in_some_rounds_only_plays_as_written_out_or_is_refused(policy):
    # Written out, the first changes wait for the tone and the later ones do
    # not: no one time in a round places them all. The kept loop either
    # plays as written out or is refused, never placed otherwise.
    try:
        kept = _drives(held_back_in_some_rounds, policy, 0)
    except CompilationError:
        return
    written = _drives(held_back_in_some_rounds, policy, 10**6)
    assert [k[:3] for k in kept] == [w[:3] for w in written]
    assert [k[3] for k in kept] == pytest.approx([w[3] for w in written], abs=1e-9)


@pulse.kernel(unroll_threshold=0)
def branch_then_early_retune(a, b, c):
    """A drive in a measured branch on db (cycles 60 to 76), then a loop
    whose changes of db's tone come after it in the program: written out,
    they wait for the branch's drive, so every cut sees the tone alike."""
    da, db, dc = get_drive_line(a), get_drive_line(b), get_drive_line(c)
    rb = get_readout_line(b)
    sync(db, rb)
    m = readout(rb, square(60, 0.05))
    sync(db, rb)
    if m:
        drive(db, square(16, 0.07))
    for _ in range(2):
        drive(da, square(20, 0.05))
        shift_phase(db.tone, 2.8236)
        drive(da, square(48, 0.03))
        shift_frequency(db.tone, -1.0e6)
        sync(db, da)
    drive(db, square(24, 0.02))
    sync(da, db, dc, rb)
    drive(da, square(4, 0.01))
    drive(db, square(4, 0.01))
    sync(da, db, dc, rb)


def test_every_cut_after_a_branch_then_a_retuning_loop_keeps_the_phases():
    lowered = pulse.compile(
        branch_then_early_retune, quantum_system=LADDER, control_system=THREE, schedule="asap"
    ).lower(Q[0], Q[1], Q[2])
    whole = pulse_phases(lowered.export_to_controller())
    places, _ = legal_cuts(lowered.export_to_controller()["events"], True)
    assert places
    for place in places:
        pieces = programs_at(lowered, [place], 0.0)
        stitched = []
        for piece, start in zip(pieces, [0, place], strict=True):
            stitched += pulse_phases(piece.export_to_controller(), start)
        assert_same_phases(stitched, whole, place)


def held_back_on_lines_of_two_periods(q, r):
    # Tone d held 300 cycles; each round waits 3 on d before its shift and
    # 7 on e: the lines move at periods of their own (no one period).
    d, e = get_drive_line(q), get_drive_line(r)
    drive(d, square(300, 0.05))
    for _ in range(50):
        wait(d, 3)
        shift_frequency(d.tone, 1.0e3)
        wait(e, 7)
    sync(d, e)
    drive(d, square(16, 0.1))


@pytest.mark.parametrize("policy", POLICIES)
def test_held_back_shifts_on_lines_of_two_periods_end_alike_in_both_formats(policy):
    # Format /2 moves the tone on as format /1 walks it and as the loop
    # written out plays it.
    kept = _lowered_two(held_back_on_lines_of_two_periods, policy, 0)
    written = _lowered_two(held_back_on_lines_of_two_periods, policy, 10**6)
    one = _last_drive(kept.export_to_controller()["events"])
    two = _last_drive(kept.export_to_controller(version=2)["events"])
    out = _last_drive(written.export_to_controller()["events"])
    assert two[0] == pytest.approx(one[0]) == pytest.approx(out[0])
    for a, b in ((two[1], one[1]), (one[1], out[1])):
        assert abs(math.remainder(a - b, 2 * math.pi)) < 1e-6


def _lowered_two(body, policy: str, unroll: int):
    kernel = pulse.kernel(body, unroll_threshold=unroll)
    compiled = pulse.compile(kernel, control_system=SYSTEM, quantum_system=TARGET, schedule=policy)
    return compiled.lower(*TARGET.qudits[:2])


def _last_drive(events) -> tuple[float, float]:
    """The frequency and phase of the last drive on line 0, in format /1
    (drives) or /2 (plays, inside loops too)."""
    found = []

    def walk(events):
        for e in events:
            if e["kind"] == "loop":
                walk(e["body"])
            elif e["kind"] == "drive" and e["line"] == 0:
                found.append((e.get("frequency_hz"), e["phase_rad"]))
            elif e["kind"] == "play":  # only line 0 plays here
                tone = e["tones"][0]
                found.append((tone.get("frequency_hz"), tone["phase_rad"]))

    walk(events)
    return found[-1]
