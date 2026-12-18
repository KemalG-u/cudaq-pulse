# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scheduled programs in tests/tone_placement_cases: under every policy each
tone change starts no earlier than its line and its tone are free, and no
later than the next drive or readout of its tone.

s686 and s1312 come from generated programs whose copy, with its loops'
rounds walked one by one, started a tone change before the previous op of
its tone (s1312 at cycle 504 against about 3.19 million)."""

from __future__ import annotations

import math
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse._native import _cudaq_pulse_native as native
from cudaq_pulse.compiler import DEFAULT_PASSES
from cudaq_pulse.ops import (
    drive,
    gaussian,
    get_drive_line,
    get_readout_line,
    readout,
    set_phase,
    shift_frequency,
    shift_phase,
    square,
    sync,
    wait,
)

from tests import test_kept_retunes_as_written_out as retunes
from tests import test_kept_retunes_fuzz as fuzz
from tests._handles import ladder_target, with_line_delays
from tests._tone_placement import misplaced, walked
from tests.test_tone_change_after_line_ready import POLICIES, _early, _past

_CASES = Path(__file__).parent / "tone_placement_cases"
# The limits each program was generated with; the rcp policies take them.
_LIMITS = {
    "s686": {"max_drives": 2, "max_readouts": 2, "switch_penalty": 1},
    "s1312": {"max_drives": 2, "max_readouts": 1, "switch_penalty": 1},
}
# The rounds the checks write out, past which a program is not checked.
_WALK_LIMIT = 3_000_000


class _Scheduled:
    def __init__(self, module):
        self._module = module


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("case", sorted(_LIMITS))
def test_no_tone_change_before_its_line_or_past_its_pulse(case, policy):
    module = native.MLIRPipeline().parse_to_module((_CASES / f"{case}.mlir").read_text())
    module.schedule(policy, **(_LIMITS[case] if "rcp" in policy else {}))
    module.run_passes(["pulse-verify"])
    assert walked(module.site_tree()[1]) <= _WALK_LIMIT
    scheduled = _Scheduled(module)
    assert not _early(scheduled, {}), _early(scheduled, {})[:3]
    assert not _past(scheduled), _past(scheduled)[:3]


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    "body",
    [
        retunes.shift_wait_drive_shift_back,
        retunes.sync_with_a_line_late_from_the_round_before,
        retunes.held_back_beside_two_rounds,
        retunes.held_back_in_an_inner_loop,
        retunes.held_back_in_a_measured_branch,
        retunes.held_back_in_some_rounds,
    ],
    ids=lambda body: body.__name__,
)
def test_kept_retunes_pass_every_check_of_the_harness(body, policy):
    # Kept == written out, version 1 == version 2, nulls alike in both, and
    # no change early or past its pulse (tests/_tone_placement.py).
    qudits = retunes.TARGET.qudits[: body.__code__.co_argcount]
    found = misplaced(
        pulse.kernel(body),
        policy,
        retunes.TARGET,
        qudits,
        control_system=retunes.SYSTEM,
        passes=[p for p in DEFAULT_PASSES if p is not pulse.Pass.FUSE_PULSES],
    )
    assert not found, found


def phase_set_in_nested_rounds_then_driven(a, b):
    d = [get_drive_line(a), get_drive_line(b)]
    shift_frequency(d[0].tone, 1e5)
    for _ in range(20):
        for _ in range(2):
            wait(d[1], 7)
            set_phase(d[0].tone, 0.654)
    sync(*d)
    drive(d[0], square(4, 0.1))


@pytest.mark.parametrize("fuse", [False, True], ids=["unfused", "fused"])
@pytest.mark.parametrize("policy", POLICIES)
def test_a_phase_set_in_kept_nested_rounds_is_made_where_written_out(policy, fuse):
    # Its line is free from cycle 0, so every set_phase is made at 0, as
    # written out: the drive at 280 sees 0.654 + 2 pi * 1e5 Hz * 280 ns
    # (once the kept loop made the last one at 273, giving 0.658398).
    target = ladder_target(2, clock_ghz=1.0)
    passes = [p for p in DEFAULT_PASSES if fuse or p is not pulse.Pass.FUSE_PULSES]
    kernel = pulse.kernel(phase_set_in_nested_rounds_then_driven)
    found = misplaced(kernel, policy, target, target.qudits[:2], passes=passes)
    assert not found, found
    lowered = pulse.compile(
        kernel, schedule=policy, unroll_threshold=0, quantum_system=target, passes=passes
    ).lower(*target.qudits[:2])
    drives = [e for e in lowered.export_to_controller()["events"] if e["kind"] == "drive"]
    assert [e["start_cycles"] for e in drives] == [280]
    assert drives[0]["phase_rad"] == pytest.approx(0.654 + 2 * math.pi * 1e5 * 280e-9, abs=1e-9)


# A loop that states its period, then a loop whose first round changes the
# same tone: that change is made once the stated loop's last drive of the
# tone is done, as in the twin that writes the stated rounds out with waits
# to the period (main made the set_phase of `stated_then_nested` at 0).


def stated_then_changed(a, b):
    d, e = get_drive_line(a), get_drive_line(b)
    shift_frequency(d.tone, 1e5)
    for _ in range(3):
        pulse.round_period(72)
        drive(d, square(40, 0.1))
        shift_phase(d.tone, 0.1)
    for _ in range(2):
        shift_phase(d.tone, 0.2)
        wait(e, 7)
        drive(d, square(8, 0.1))


def stated_then_changed_written_out(a, b):
    d, e = get_drive_line(a), get_drive_line(b)
    shift_frequency(d.tone, 1e5)
    for k in range(3):
        drive(d, square(40, 0.1))
        shift_phase(d.tone, 0.1)
        if k < 2:
            wait(d, 32)
    for _ in range(2):
        shift_phase(d.tone, 0.2)
        wait(e, 7)
        drive(d, square(8, 0.1))


def stated_then_nested(a, b):
    d, e = get_drive_line(a), get_drive_line(b)
    shift_frequency(d.tone, 1e5)
    for _ in range(4):
        pulse.round_period(60)
        drive(d, square(40, 0.1))
    for _ in range(2):
        for _ in range(3):
            set_phase(d.tone, 0.3)
            wait(e, 5)
        drive(d, square(8, 0.1))


def stated_then_nested_written_out(a, b):
    d, e = get_drive_line(a), get_drive_line(b)
    shift_frequency(d.tone, 1e5)
    for k in range(4):
        drive(d, square(40, 0.1))
        if k < 3:
            wait(d, 20)
    for _ in range(2):
        for _ in range(3):
            set_phase(d.tone, 0.3)
            wait(e, 5)
        drive(d, square(8, 0.1))


def _drives_of(body, unroll, policy, system, passes):
    target = ladder_target(2, clock_ghz=1.0)
    lowered = pulse.compile(
        pulse.kernel(body, unroll_threshold=unroll),
        schedule=policy,
        quantum_system=target,
        control_system=system,
        passes=passes,
    ).lower(*target.qudits[:2])
    events = lowered.export_to_controller()["events"]
    drives = sorted(
        (e["line"], e["start_cycles"], e["frequency_hz"], e["phase_rad"])
        for e in events
        if e["kind"] == "drive"
    )
    return lowered, drives


@pytest.mark.parametrize("delay", [0.0, 3.0], ids=["undelayed", "delayed"])
@pytest.mark.parametrize("fuse", [False, True], ids=["unfused", "fused"])
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    ("body", "written_out"),
    [
        (stated_then_changed, stated_then_changed_written_out),
        (stated_then_nested, stated_then_nested_written_out),
    ],
    ids=["changed", "nested"],
)
def test_a_tone_change_first_in_a_loop_after_a_stated_loop_waits_for_its_drive(
    body, written_out, policy, fuse, delay
):
    system = pulse.ControlSystem(
        controllers=with_line_delays(
            [pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1])], {("drive", 0): delay}
        )
    )
    passes = [p for p in DEFAULT_PASSES if fuse or p is not pulse.Pass.FUSE_PULSES]
    lowered, kept = _drives_of(body, 0, policy, system, passes)
    _, twin = _drives_of(written_out, 10**6, policy, system, passes)
    assert not _early(lowered, {}), _early(lowered, {})[:3]
    assert not _past(lowered), _past(lowered)[:3]
    assert [k[:3] for k in kept] == [t[:3] for t in twin]
    for k, t in zip(kept, twin, strict=True):
        assert abs(math.remainder(k[3] - t[3], 2 * math.pi)) < 1e-9, (kept, twin)


def _fuzz_kernel(seed: int, waits: bool):
    """The kept-retunes fuzz's program of `seed`, its kernel and machine."""
    program = fuzz._program(seed, waits)
    scope: dict = {}
    exec(fuzz._source(program, program["rounds"]), scope)  # noqa: S102
    tones = program["tones"]
    lines = list(range(tones + 1))
    system = pulse.ControlSystem(
        controllers=[
            pulse.Controller(drive_lines=lines, readout_lines=[tones], supports=program["supports"])
        ],
        max_concurrent_drives=tones + 1 if program["limited"] else None,
    )
    return scope["kern"], ladder_target(tones + 1, clock_ghz=1.0), system


@pytest.mark.parametrize("fuse", [False, True], ids=["unfused", "fused"])
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    ("seed", "waits"),
    [
        (8, True),
        (12, False),
        (12, True),
        (23, False),
        (35, False),
        (43, False),
        (43, True),
        (44, True),
    ],
    ids=lambda v: str(v),
)
def test_kept_retunes_of_the_fuzz_are_placed_as_written_out(seed, waits, policy, fuse, request):
    # Rounds whose tone change is held by a branch's arms (seed 35), by a
    # tone carried through a loop inside a loop (seed 12), and by its line
    # and the next pulse in the first rounds (seed 12 with waits): kept as
    # written out (tests/_tone_placement.py).
    if (seed, waits) == (12, True) and policy.startswith("alap"):
        request.applymarker(
            pytest.mark.xfail(
                strict=True, reason="the last round's change is held by no pulse after it"
            )
        )
    kernel, target, system = _fuzz_kernel(seed, waits)
    tones = len(target.qudits) - 1
    passes = [p for p in DEFAULT_PASSES if fuse or p is not pulse.Pass.FUSE_PULSES]
    found = misplaced(
        pulse.kernel(kernel),
        policy,
        target,
        [target.qudits[: tones + 1]],
        control_system=system,
        passes=passes,
    )
    # A change a drive on another line holds before its own line is ready
    # is early by the order check in both forms alike: kept as written out.
    found = [
        f
        for f in found
        if not (f.startswith("kept: ") and "written out: " + f[len("kept: ") :] in found)
        and not (f.startswith("written out: ") and "kept: " + f[len("written out: ") :] in found)
    ]
    assert not found, found


# A kept loop that changes a tone's frequency first in each round, on a tone
# no op had before the loop: written out, the first round's change is made
# where its line is free, from cycle 0, so the first round is peeled off the
# rounds after it (main made it at the drive: 0.1 rad off in `readouts_then`).
def readouts_then_retuned_rounds(a, b):
    r = get_readout_line(a)
    d = get_drive_line(a)
    readout(r, square(40, 0.05))
    readout(r, square(40, 0.05))
    for _ in range(3):
        shift_frequency(d.tone, 1e6)
        drive(d, square(8, 0.0))
        drive(d, square(8, 0.01))


def other_line_then_retuned_rounds(a, b):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    wait(d0, 1)
    drive(d0, square(8, 0.0))
    drive(d0, square(8, 0.0))
    drive(d0, square(8, 0.0))
    for _ in range(3):
        wait(d0, 1)
        shift_frequency(d1.tone, 1e6)
        drive(d1, square(8, 0.01))


def changed_then_retuned_nested_rounds(a, b, c):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    d2 = get_drive_line(c)
    r0 = get_readout_line(a)
    r1 = get_readout_line(b)
    r2 = get_readout_line(c)
    wait(d0, 3)
    sync(r2, d2, r1)
    set_phase(d1.tone, 2.0)
    shift_phase(d1.tone, 0.65)
    for _ in range(3):
        readout(r0, square(40, 0.05))
        shift_frequency(d1.tone, 2e6)
        for _ in range(2):
            drive(d1, gaussian(32, 0.02, 8.0))
            wait(r1, 5)
            wait(r0, 11)
    wait(r2, 17)
    readout(r0, square(80, 0.05))


def retuned_in_a_loop_inside_rounds(a, b):
    # The retune is in a loop inside each round: the first round's change of
    # the fresh tone is made where its line is free, as written out (the
    # unrolling property found it at 0.03 off in the simulated state).
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    r0 = get_readout_line(a)
    r1 = get_readout_line(b)
    sync(d0, d1)
    for _ in range(3):
        for _ in range(1):
            readout(r0, square(40, 0.05))
            shift_phase(d0.tone, -0.45)
            shift_frequency(d1.tone, -2e6)
        drive(d1, gaussian(8, -0.01, 2.0))
        readout(r0, square(80, 0.05))
    wait(d1, 24)
    shift_frequency(d0.tone, -1e6)
    for _ in range(4):
        for _ in range(1):
            sync(d1, r1, r0)
            drive(d0, gaussian(32, 0.17, 8.0))
        sync(r0, d1)
    drive(d0, square(16, -0.4))
    sync(d1, d0, r1)


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    ("body", "qudits"),
    [
        (readouts_then_retuned_rounds, (0, 10)),
        (other_line_then_retuned_rounds, (0, 10)),
        (changed_then_retuned_nested_rounds, (5, 11, 7)),
        (retuned_in_a_loop_inside_rounds, (7, 12)),
    ],
    ids=["readouts_then", "other_line_then", "changed_then_nested", "in_a_loop_inside"],
)
def test_a_retune_first_in_kept_rounds_on_a_fresh_tone_is_made_where_written_out(
    body, qudits, policy
):
    system = pulse.quantum_system("transmon_surface17")
    found = misplaced(pulse.kernel(body), policy, system, [system.qudits[q] for q in qudits])
    assert not found, found


def _program_kernel(source: str):
    """The kernel of `source`, which defines `program(q)` on transmon_surface17
    ops (the property tests' way, so that its text is kept)."""
    from tests.test_property_programs import _kernel

    return _kernel(source)


def test_a_kept_retune_after_many_phase_only_branches_is_scheduled():
    # 40 measured ifs in a row, each shifting the phase in one arm, then a
    # synced kept loop that retunes the tone: where the loop is given the
    # tone is read through every branch once, not once per path (2**40).
    lines = [
        "def program(q):",
        "    d = get_drive_line(q)",
        "    r = get_readout_line(q)",
        "    m0 = readout(r, square(40, 0.05))",
        "    m1 = readout(r, square(40, 0.05))",
    ]
    for i in range(40):
        lines += [f"    if m{i % 2}:", "        shift_phase(d.tone, 0.1)"]
    lines += [
        "    sync(r, d)",
        "    for _ in range(1000):",
        "        shift_frequency(d.tone, 1e6)",
        "        drive(d, square(16, 0.1))",
    ]
    system = pulse.quantum_system("transmon_surface17")
    kernel = _program_kernel("\n".join(lines) + "\n")
    lowered = pulse.compile(kernel, unroll_threshold=0).lower(system.qudits[0])
    assert sum(e.kind == "drive" for e in lowered.schedule) == 1000


@pytest.mark.parametrize("policy", POLICIES)
def test_a_retune_after_a_synced_readout_keeps_every_round_in_its_loop(policy):
    # The tone's line is free after the sync, where the rounds' pattern puts
    # the first change too: no round is peeled (the loop keeps its 100).
    source = """\
def program(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    readout(r, square(80, 0.05))
    sync(r, d)
    for _ in range(100):
        shift_frequency(d.tone, 1e6)
        drive(d, square(16, 0.1))
"""
    system = pulse.quantum_system("transmon_surface17")
    kernel = _program_kernel(source)
    lowered = pulse.compile(kernel, unroll_threshold=0, schedule=policy).lower(system.qudits[0])
    nodes = lowered._module.site_tree()[1]
    assert [node[0] for node in nodes] == ["readout", "sync", "for"]
    assert nodes[2][1] == 100
    found = misplaced(kernel, policy, system, [system.qudits[0]])
    assert not found, found
