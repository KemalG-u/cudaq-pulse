# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A loop left at run time on a control system that can leave a counted loop
early: a plain ``break`` on a readout is kept. The loop is left where the
break is; what follows it is placed for the loop left in its first round and
moves later as more rounds run.
"""

from __future__ import annotations

import inspect

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.compiler import Leave, Pulse
from cudaq_pulse.controller import ControllerLimitError
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, sync

QS = pulse.quantum_system("transmon_surface17")
Q0 = QS.qudits[0]


@pulse.kernel
def reset_until_zero(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    flip = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    for _ in range(tries):
        m = readout(r, ro)
        sync(d, r)
        if not m:
            break
        drive(d, flip)
        sync(d, r)
    drive(d, flip)


def _controller(**fields):
    return pulse.Controller(drive_lines=[0], readout_lines=[0], **fields)


def _on(controller):
    return pulse.QuantumSystem.from_dict(
        {
            "name": "transmon_surface17",
            "control_system": pulse.ControlSystem(controllers=[controller]),
        }
    )


def test_the_loop_is_kept_and_left_where_the_break_is():
    program = pulse.compile(reset_until_zero, quantum_system=QS).lower(Q0, 8)
    (loop,) = program.timing.loops
    assert loop.trips == 8 and loop.leave_cycles == 600
    (left,) = program.timing.breaks
    assert left.cause == "loop_exit"
    # What follows is placed for the loop left in its first round, 600 cycles
    # in; at the latest the budget of 8 rounds of 680 cycles runs out.
    assert left.bounds_cycles == (600, 8 * 680)
    assert left.shift_cycles == (0, 8 * 680 - 600)
    assert "loop left at run time: 1 to 8 rounds" in str(program.timing)


def test_the_export_refuses_and_detail_lists_the_leave_point():
    program = pulse.compile(reset_until_zero, quantum_system=QS).lower(Q0, 8)
    for version in (1, 2):
        with pytest.raises(pulse.UnsupportedError, match="leaves a loop at run time"):
            program.export_to_controller(version=version)
    leaves = [event for event in program.detail().events if isinstance(event, Leave)]
    assert [event.start_cycles for event in leaves] == [600 + 680 * k for k in range(8)]
    assert all(not event.runs_out for event in leaves)


def test_a_run_stops_measuring_once_it_reads_zero():
    program = pulse.compile(reset_until_zero, quantum_system=QS).lower(Q0, 8)
    records = np.asarray(pulse.simulate(program, levels=2, shots_count=200, seed=7).records)
    for row in records.tolist():
        ran = [level for level in row if level != -1]
        assert row == ran + [-1] * (len(row) - len(ran))
        # Every round before the last read one; the last read zero, unless
        # the budget ran out.
        assert all(level == 1 for level in ran[:-1])


def test_a_controller_that_cannot_leave_a_loop_refuses_it_by_name():
    lacking = _controller(supports=[c for c in pulse.Capability if c != "loop_exit"])
    system = _on(lacking)
    with pytest.raises(ControllerLimitError, match="needs 'loop_exit'") as refused:
        pulse.compile(reset_until_zero, quantum_system=system).lower(system.qudits[0], 8)
    # Named once, not once per round.
    assert str(refused.value).count("needs 'loop_exit'") == 1
    # Said what to do instead, it compiles there.
    assert pulse.compile(reset_until_zero, quantum_system=system, loop_exit="run_out").lower(
        system.qudits[0], 8
    )


def test_loop_exit_cycles_delay_what_follows_the_loop():
    def lowered(controller):
        system = _on(controller)
        return pulse.compile(reset_until_zero, quantum_system=system).lower(system.qudits[0], 8)

    slow = _controller(loop_exit_cycles=8)
    assert slow.as_dict()["loop_exit_cycles"] == 8
    assert "loop_exit_cycles" not in _controller().as_dict()
    plain, later = lowered(_controller()), lowered(slow)
    assert later.timing.loops[0].leave_cycles == plain.timing.loops[0].leave_cycles
    # The drive after the loop: placed for the loop left in its first round.
    assert plain.schedule[-1].start_cycles == 600
    assert later.schedule[-1].start_cycles == 600 + 8
    # Run out, the loop ends where it ends either way.
    assert later.timing.breaks[0].shift_cycles[1] + 8 == plain.timing.breaks[0].shift_cycles[1]


@pytest.mark.parametrize("cycles", [-1, 1.5])
def test_loop_exit_cycles_are_whole_and_not_negative(cycles):
    with pytest.raises((ValueError, TypeError)):
        _controller(loop_exit_cycles=cycles)


@pytest.mark.parametrize("budget", [1, 2])
def test_a_short_loop_is_kept_one_loop(budget):
    program = pulse.compile(reset_until_zero, quantum_system=QS).lower(Q0, budget)
    assert [loop.trips for loop in program.timing.loops] == [budget]
    assert program.timing.breaks[0].cause == "loop_exit"


def test_the_program_tree_holds_the_leave_point():
    from cudaq_pulse.backends._walk_native import read

    program = pulse.compile(reset_until_zero, quantum_system=QS).lower(Q0, 8)
    (loop,) = [
        node for node in read(program._module).tree(program.arguments)[1] if node[0] == "for"
    ]
    leaves = [node for node in loop[2] if node[0] == "leave"]
    assert len(leaves) == 1
    _, _, start, shifts, lines, readouts, runs_out = leaves[0]
    assert (start, shifts, lines, runs_out) == (600, [680], (0, 1), False)
    assert len(readouts) == 1


def test_the_timing_names_the_line_of_the_break():
    program = pulse.compile(reset_until_zero, quantum_system=QS).lower(Q0, 8)
    (left,) = program.timing.breaks
    source, first = inspect.getsourcelines(reset_until_zero.__wrapped__)
    at = first + next(k for k, text in enumerate(source) if "if not m:" in text)
    assert (left.source_file, left.source_line) == (__file__, at)
    assert f"test_loop_exit_kept.py:{at}  loop left at run time" in str(program.timing)


def _run_out(tries=8, system=QS):
    compiled = pulse.compile(reset_until_zero, quantum_system=system, loop_exit="run_out")
    return compiled.lower(system.qudits[0], tries)


def test_a_loop_run_out_lists_its_leave_point_in_detail():
    program = _run_out()
    events = program.detail().events
    leaves = [event for event in events if isinstance(event, Leave)]
    # One per round, where the kept loop is left, and each runs out.
    assert [event.start_cycles for event in leaves] == [600 + 680 * k for k in range(8)]
    assert all(event.runs_out for event in leaves)
    assert [event.iteration for event in leaves] == [(k,) for k in range(8)]
    # The rest of each round follows its leave point, unconditional: the
    # flip of the round, and the drive after the loop where the budget ends.
    drives = [
        event for event in events if type(event).__name__ == "Pulse" and event.kind == "drive"
    ]
    assert [event.start_cycles for event in drives] == [600 + 680 * k for k in range(8)] + [8 * 680]
    assert all(not event.conditions for event in drives)


def test_the_export_refuses_a_loop_run_out_by_name():
    program = _run_out()
    for version in (1, 2):
        with pytest.raises(pulse.UnsupportedError, match="leaves a loop at run time"):
            program.export_to_controller(version=version)


def test_the_program_tree_holds_the_leave_point_of_a_loop_run_out():
    from cudaq_pulse.backends._walk_native import read

    program = _run_out()
    (loop,) = [
        node for node in read(program._module).tree(program.arguments)[1] if node[0] == "for"
    ]
    kinds = [node[0] for node in loop[2]]
    assert "if" not in kinds and kinds.count("leave") == 1
    _, _, start, shifts, lines, readouts, runs_out = loop[2][kinds.index("leave")]
    assert (start, shifts, lines, runs_out) == (600, [680], (0, 1), True)
    assert len(readouts) == 1
    # The rest of the round follows it.
    assert "drive" in kinds[kinds.index("leave") :]


def test_a_loop_run_out_needs_a_branch_not_a_loop_exit():
    lacking = _controller(supports=[c for c in pulse.Capability if c != "loop_exit"])
    assert _run_out(system=_on(lacking)).timing.loops[0].trips == 8
    no_branch = _controller(supports=[c for c in pulse.Capability if c != "branch"])
    with pytest.raises(ControllerLimitError, match="needs 'branch'"):
        _run_out(system=_on(no_branch))


@pulse.kernel
def flip_then_reset(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    flip = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    drive(d, flip)
    for _ in range(tries):
        m = readout(r, ro)
        sync(d, r)
        if not m:
            break
        drive(d, flip)
        sync(d, r)
    drive(d, flip)


def _drives_outside_the_loop(program):
    return [
        event.start_cycles
        for event in program.detail().events
        if isinstance(event, Pulse) and event.kind == "drive" and not event.iteration
    ]


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_what_follows_a_loop_left_at_run_time_stays_at_the_leave_point(schedule):
    compiled = pulse.compile(flip_then_reset, quantum_system=QS, schedule=schedule)
    program = compiled.lower(Q0, 8)
    (loop,) = program.timing.loops
    (left,) = program.timing.breaks
    before, after = _drives_outside_the_loop(program)
    # The drive after the loop starts where the loop is left in its first
    # round, under either schedule; at the latest the budget runs out.
    assert after == loop.leave_cycles == left.bounds_cycles[0]
    assert before < loop.leave_cycles < left.bounds_cycles[1]


def test_alap_places_what_comes_before_a_left_loop_late():
    def lowered(schedule):
        return pulse.compile(flip_then_reset, quantum_system=QS, schedule=schedule).lower(Q0, 8)

    asap, alap = lowered("asap"), lowered("alap")
    (early, _), (late, _) = _drives_outside_the_loop(asap), _drives_outside_the_loop(alap)
    flip = asap.schedule[0].duration_cycles
    # Under asap the first flip starts the program; under alap it ends
    # where the first round's sync needs its line, after the readout.
    assert early == 0
    assert late > early
    first_readout = min(
        event.start_cycles
        for event in alap.detail().events
        if isinstance(event, Pulse) and event.kind == "readout"
    )
    assert late + flip > first_readout
    # The leave point and the budget are the same under both.
    assert alap.timing.loops[0].leave_cycles == asap.timing.loops[0].leave_cycles
    assert alap.timing.breaks[0].bounds_cycles == asap.timing.breaks[0].bounds_cycles
