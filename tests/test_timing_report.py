# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``ScheduledKernel.timing``: where a compiled program's timing is exact and
where it can move, one row per kernel line however often the line runs.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import ControlSystem
from cudaq_pulse.compiler import ReservedAnswer, Timing, TimingBreak

from tests._handles import Q, ladder_target

SYSTEM = ControlSystem(links={"fb": pulse.Link(fixed_ns=4, feedback_ns=8)})
_SOURCE = Path(__file__).read_text(encoding="utf-8").splitlines()
_FILE = Path(__file__).name


def _line(mark: str) -> int:
    """The line of this file that ends with the comment *mark*."""
    (found,) = [n for n, text in enumerate(_SOURCE, start=1) if text.rstrip().endswith(f"# {mark}")]
    return found


@pulse.classical(link="fb", max_latency_ns=200)
def decide(bits: pulse.Bits) -> bool:
    return bool(bits[0])


@pulse.classical(link="fb", max_latency_ns=200, latency_mode="blocking")
def decide_blocking(bits: pulse.Bits) -> bool:
    return bool(bits[0])


@pulse.classical(link="fb", max_latency_ns=200)
def next_wait(bits: pulse.Bits) -> float:
    return 40.0 if bits[0] else 80.0


def _lowered(kernel, *values, **options):
    return pulse.compile(kernel, control_system=SYSTEM, **options).lower(Q[0], Q[1], *values)


# ── Programs whose timing cannot move ───────────────────────────────────────


@pulse.kernel
def fixed(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    drive(da, square(20 * pulse.ns, 0.2))
    wait(da, 100 * pulse.ns)
    sync(da, db)
    drive(db, square(40 * pulse.ns, 0.2))


def test_a_program_without_calls_is_exact():
    scheduled = _lowered(fixed)
    timing = scheduled.timing
    assert isinstance(timing, Timing)
    assert timing.exact and timing.breaks == () and timing.reserved == ()
    # Its lines are listed as for any program.
    assert timing.lines == (("drive", 0), ("drive", 1))
    assert timing.latest_end_cycles == round(float(scheduled.duration) * 2)
    assert str(timing) == "exact: no point where timing can move"
    assert repr(timing) == "<Timing exact>"


@pulse.kernel
def bounded(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    drive(da, square(20 * pulse.ns, 0.2))
    m = readout(rb, square(400 * pulse.ns, 0.05))
    flip = decide.submit([m]).result()
    sync(db, rb)
    if flip:
        drive(db, square(40 * pulse.ns, 0.2))


def test_an_answer_taken_by_its_budget_is_reserved_time_and_no_break():
    scheduled = _lowered(bounded)
    timing = scheduled.timing
    assert timing.exact and timing.breaks == ()
    assert timing.lines == (("drive", 0), ("drive", 1), ("readout", 1))
    # The request holds its link for 4 ns, the answer takes up to 200 ns and
    # the link's feedback 8 ns: 8 + 400 + 16 cycles at 2 GHz.
    (call,) = scheduled.classical_report()
    assert call.due_cycles - call.submit_cycles == 424
    assert timing.reserved == (ReservedAnswer("decide", 1, 424),)
    assert str(timing) == (
        "exact: no point where timing can move\n"
        "reserved for answers, part of the schedule:\n"
        "  decide: 424 cycles from submit to answer"
    )


# ── A wait whose length is an answer ────────────────────────────────────────


@pulse.kernel
def answer_wait(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    drive(da, square(20 * pulse.ns, 0.2))
    m = readout(rb, square(400 * pulse.ns, 0.05))
    t = next_wait.submit([m]).result()
    wait(db, t * pulse.ns, bounds=(20 * pulse.ns, 100 * pulse.ns))  # the wait
    drive(db, square(40 * pulse.ns, 0.2))
    sync(da, db)
    drive(da, square(20 * pulse.ns, 0.2))


def test_a_wait_whose_length_is_an_answer_is_one_break_at_its_kernel_line():
    scheduled = _lowered(answer_wait)
    timing = scheduled.timing
    assert not timing.exact
    (point,) = timing.breaks
    assert point == TimingBreak(
        cause="wait",
        source_file=__file__,
        source_line=_line("the wait"),
        function="next_wait",
        wait_line=1,
        bounds_cycles=(40, 200),
        shift_cycles=(0, 160),
        held_lines=(0, 1, 2),
        free_lines=(),
        trips=1,
        first_cycles=1224,
    )
    # The wait is scheduled at its lowest length, and can last 160 more.
    wait_event = next(e for e in scheduled.schedule if e.kind == "wait")
    assert (wait_event.start, wait_event.duration_cycles) == (1224, 40)
    assert timing.latest_end_cycles == round(float(scheduled.duration) * 2) + 160
    assert str(timing) == (
        "elastic: timing can move at 1 point; exact up to cycle 1224\n"
        f"  {_FILE}:{_line('the wait')}  wait on q1.drive, its length an answer of next_wait "
        "(40 to 200 cycles)\n"
        "      what follows starts 0 to 160 cycles later\n"
        "      held back, moving together: q0.drive, q1.drive, q1.readout\n"
        f"latest end: cycle {timing.latest_end_cycles}\n"
        "reserved for answers, part of the schedule:\n"
        "  next_wait: 424 cycles from submit to answer"
    )
    assert repr(timing) == "<Timing elastic: 1 break>"
    # The program's own repr reads nothing of this: it is what it was.
    assert repr(scheduled) == (
        "<ScheduledKernel answer_wait on ladder:256: 692 ns, 3 lines (0 1), 4 pulses>"
    )


@pulse.kernel
def unbounded_answer_wait(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400 * pulse.ns, 0.05))
    t = next_wait.submit([m]).result()
    wait(db, t * pulse.ns)
    drive(db, square(40 * pulse.ns, 0.2))


def test_a_wait_without_a_highest_length_moves_what_follows_without_limit():
    timing = _lowered(unbounded_answer_wait).timing
    (point,) = timing.breaks
    assert point.bounds_cycles == (0, None) and point.shift_cycles == (0, None)
    assert timing.latest_end_cycles is None
    assert "its length an answer of next_wait (0 cycles or more)\n" in str(timing)
    assert "      what follows starts later by any number of cycles (no upper bound)\n" in str(
        timing
    )
    assert "latest end: none" in str(timing)


# ── An answer waited for as long as it takes ────────────────────────────────


@pulse.kernel
def blocking_answer(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    drive(da, square(20 * pulse.ns, 0.2))
    m = readout(rb, square(400 * pulse.ns, 0.05))
    flip = decide_blocking.submit([m]).result()
    sync(db, rb)
    if flip:
        drive(db, square(40 * pulse.ns, 0.2))
    drive(da, square(20 * pulse.ns, 0.2))


def test_an_answer_waited_for_holds_its_lines_and_leaves_the_others_their_time():
    scheduled = _lowered(blocking_answer)
    timing = scheduled.timing
    (point,) = timing.breaks
    assert (point.cause, point.function) == ("answer", "decide_blocking")
    assert (point.wait_line, point.bounds_cycles) == (None, None)
    assert point.shift_cycles == (0, None) and point.trips == 1
    # The second drive on qudit 0's line is written after the answer, and
    # nothing ties that line to it.
    assert (point.held_lines, point.free_lines) == ((1, 2), (0,))
    answer = next(e for e in scheduled.schedule if e.kind == "answer")
    assert point.first_cycles == answer.start
    assert timing.latest_end_cycles is None
    text = str(timing)
    assert "an answer of decide_blocking, waited for as long as it takes" in text
    assert "      held back, moving together: q1.drive, q1.readout\n" in text
    assert "      not held, keeping their scheduled time: q0.drive\n" in text


@pulse.kernel
def a_wait_and_an_answer(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400 * pulse.ns, 0.05))
    t = next_wait.submit([m]).result()
    wait(db, t * pulse.ns, bounds=(20 * pulse.ns, 100 * pulse.ns))
    sync(db, rb)
    m2 = readout(rb, square(400 * pulse.ns, 0.05))
    flip = decide_blocking.submit([m2]).result()
    sync(da, db, rb)
    if flip:
        drive(da, square(20 * pulse.ns, 0.2))


def test_breaks_are_listed_in_program_order():
    scheduled = _lowered(a_wait_and_an_answer)
    first, second = scheduled.timing.breaks
    assert (first.cause, second.cause) == ("wait", "answer")
    assert first.first_cycles < second.first_cycles
    # The schedule is exact up to the first of them.
    assert f"; exact up to cycle {first.first_cycles}\n" in str(scheduled.timing)
    assert first.held_lines == second.held_lines == (0, 1, 2)
    assert repr(scheduled.timing) == "<Timing elastic: 2 breaks>"
    assert len(scheduled.segments()) == 3


# ── A loop is one row ───────────────────────────────────────────────────────


@pulse.kernel
def rounds(a, b, trips: int):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    for _ in range(trips):
        m = readout(rb, square(400 * pulse.ns, 0.05))
        t = next_wait.submit([m]).result()
        wait(db, t * pulse.ns, bounds=(20 * pulse.ns, 100 * pulse.ns))  # the wait of a round
        sync(db, rb)
        drive(da, square(20 * pulse.ns, 0.2))


@pytest.mark.parametrize("threshold", [0, 1000], ids=["rolled", "written out"])
def test_the_rounds_of_a_loop_are_one_break_with_their_trips(threshold):
    scheduled = _lowered(rounds, 3, unroll_threshold=threshold)
    (point,) = scheduled.timing.breaks
    assert (point.source_file, point.source_line) == (__file__, _line("the wait of a round"))
    assert (point.trips, point.shift_cycles) == (3, (0, 160))
    # Qudit 0's line is driven in every round and synced with nothing.
    assert (point.held_lines, point.free_lines) == ((1, 2), (0,))
    assert "      3 times: what follows starts 0 to 160 cycles later, 0 to 480 in all\n" in str(
        scheduled.timing
    )
    assert len(scheduled.segments()) == 4
    # The schedule keeps the same time for each round's answer: one row for
    # the function, with its calls and the longest of them.
    calls = scheduled.classical_report()
    longest = max(call.due_cycles - call.submit_cycles for call in calls)
    assert (len(calls), longest) == (3, 424)
    assert scheduled.timing.reserved == (ReservedAnswer("next_wait", 3, 424),)
    assert "  next_wait x 3: 424 cycles from submit to answer" in str(scheduled.timing)
    # The held lines end later by the three waits; qudit 0's line does not.
    assert scheduled.timing.latest_end_cycles == round(float(scheduled.duration) * 2) + 480


def test_a_long_loop_is_read_once():
    scheduled = _lowered(rounds, 1_000_000, unroll_threshold=0)
    timing = scheduled.timing
    (point,) = timing.breaks
    assert point.trips == 1_000_000
    assert point.shift_cycles == (0, 160)
    assert timing.latest_end_cycles == round(float(scheduled.duration) * 2) + 160 * 1_000_000
    # Printing it lists no call: the row of the function counts them.
    assert timing.reserved == (ReservedAnswer("next_wait", 1_000_000, 424),)
    assert "  next_wait x 1000000: 424 cycles from submit to answer" in str(timing)


@pytest.mark.parametrize("threshold", [0, 1000], ids=["rolled", "written out"])
def test_a_loop_of_no_rounds_has_no_break(threshold):
    scheduled = _lowered(rounds, 0, unroll_threshold=threshold)
    timing = scheduled.timing
    assert timing.exact and timing.breaks == () and timing.reserved == ()
    assert str(timing) == "exact: no point where timing can move"
    assert len(scheduled.segments()) == 1


@pulse.kernel
def blocking_rounds(a, b, trips: int):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    for _ in range(trips):
        m = readout(rb, square(400 * pulse.ns, 0.05))
        flip = decide_blocking.submit([m]).result()
        sync(db, rb)
        if flip:
            drive(db, square(40 * pulse.ns, 0.2))
        drive(da, square(20 * pulse.ns, 0.2))


@pytest.mark.parametrize("threshold", [0, 1000], ids=["rolled", "written out"])
def test_an_answer_waited_for_in_a_loop_is_one_break_with_its_trips(threshold):
    scheduled = _lowered(blocking_rounds, 5, unroll_threshold=threshold)
    (point,) = scheduled.timing.breaks
    assert (point.cause, point.function, point.trips) == ("answer", "decide_blocking", 5)
    assert (point.source_file, point.source_line) == (None, 0)
    assert (point.held_lines, point.free_lines) == ((1, 2), (0,))
    first = min(e.start for e in scheduled.schedule if e.kind == "answer")
    assert point.first_cycles == first
    assert scheduled.timing.reserved == (ReservedAnswer("decide_blocking", 5, 424),)
    assert (
        "      5 times: what follows starts later by any number of cycles (no upper bound)\n"
        in str(scheduled.timing)
    )
    assert len(scheduled.segments()) == 6


@pulse.kernel
def blocking_rounds_and_one_more(a, b, trips: int):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    for _ in range(trips):
        m = readout(rb, square(400 * pulse.ns, 0.05))
        flip = decide_blocking.submit([m]).result()
        sync(db, rb)
        if flip:
            drive(db, square(40 * pulse.ns, 0.2))
    m = readout(rb, square(400 * pulse.ns, 0.05))
    last = decide_blocking.submit([m]).result()
    sync(db, rb)
    if last:
        drive(db, square(40 * pulse.ns, 0.2))


@pytest.mark.parametrize("threshold", [0, 1000], ids=["rolled", "written out"])
def test_answers_waited_for_on_the_same_lines_are_counted_in_one_row(threshold):
    # No kernel line is recorded for such an answer, and nothing in the
    # program tells the rounds of a loop written out from an answer taken
    # after it: the row counts every answer of the function on those lines.
    scheduled = _lowered(blocking_rounds_and_one_more, 5, unroll_threshold=threshold)
    (point,) = scheduled.timing.breaks
    assert (point.function, point.trips, point.held_lines) == ("decide_blocking", 6, (0, 1))
    assert len(scheduled.segments()) == 7


@pulse.classical(max_latency_ns=200, link="decoder", latency_mode="blocking")
def own_decide(bits: pulse.Bits) -> bool:
    return bool(bits[0])


@pulse.kernel
def answers_waited_for_on_two_controllers(a, b):
    ra = get_readout_line(a)
    da = get_drive_line(a)
    rb = get_readout_line(b)
    db = get_drive_line(b)
    for _ in range(3):
        ma = readout(ra, square(400 * pulse.ns, 0.05))
        on_a = own_decide.submit([ma]).result()
        sync(da, ra)
        if on_a:
            drive(da, square(40 * pulse.ns, 0.2))
    mb = readout(rb, square(400 * pulse.ns, 0.05))
    on_b = own_decide.submit([mb]).result()
    sync(db, rb)
    if on_b:
        drive(db, square(40 * pulse.ns, 0.2))


@pytest.mark.parametrize("threshold", [0, 1000], ids=["rolled", "written out"])
def test_answers_waited_for_on_two_controllers_are_a_row_each_with_its_own_lines(threshold):
    qpu = _two_controllers()
    scheduled = pulse.compile(
        answers_waited_for_on_two_controllers, quantum_system=qpu, unroll_threshold=threshold
    ).lower(qpu.qudits[0], qpu.qudits[2])
    first, second = scheduled.timing.breaks
    assert (first.function, first.trips, first.held_lines) == ("own_decide", 3, (0, 1))
    assert (second.function, second.trips, second.held_lines) == ("own_decide", 1, (2, 3))
    # Each controller's lines wait for their own answer only.
    assert 2 not in first.held_lines and 0 not in second.held_lines
    assert first.first_cycles < second.first_cycles or first.first_cycles == second.first_cycles


def _two_controllers():
    system = ControlSystem(
        controllers=[
            pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1]),
            pulse.Controller(drive_lines=[2, 3], readout_lines=[2, 3]),
        ],
        links={"decoder": pulse.Link(fixed_ns=10, per_controller=True)},
    )
    return ladder_target(4, control_system=system)


# ── The latest end is the latest any line can end ───────────────────────────


@pulse.kernel
def free_line_ends_last(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400 * pulse.ns, 0.05))
    t = next_wait.submit([m]).result()
    wait(db, t * pulse.ns, bounds=(20 * pulse.ns, 100 * pulse.ns))
    drive(db, square(40 * pulse.ns, 0.2))
    wait(da, 5000 * pulse.ns)
    drive(da, square(20 * pulse.ns, 0.2))


def test_a_line_that_is_not_held_and_ends_last_ends_the_program():
    scheduled = _lowered(free_line_ends_last)
    timing = scheduled.timing
    (point,) = timing.breaks
    assert (point.held_lines, point.free_lines) == ((1, 2), (0,))
    # Qudit 1's lines end at cycle 1344 and can end 160 later; qudit 0's
    # line ends at 10040 whatever the wait takes.
    assert timing.latest_end_cycles == round(float(scheduled.duration) * 2) == 10040


@pulse.classical(max_latency_ns=200, link="decoder")
def own_wait(bits: pulse.Bits) -> float:
    return 40.0 if bits[0] else 80.0


@pulse.kernel
def rounds_on_two_controllers(a, b, trips: int):
    ra = get_readout_line(a)
    da = get_drive_line(a)
    rb = get_readout_line(b)
    db = get_drive_line(b)
    for _ in range(trips):
        ma = readout(ra, square(400 * pulse.ns, 0.05))
        ta = own_wait.submit([ma]).result()
        wait(da, ta * pulse.ns, bounds=(20 * pulse.ns, 100 * pulse.ns))
        sync(da, ra)
        mb = readout(rb, square(400 * pulse.ns, 0.05))
        tb = own_wait.submit([mb]).result()
        wait(db, tb * pulse.ns, bounds=(20 * pulse.ns, 300 * pulse.ns))
        sync(db, rb)


@pytest.mark.parametrize("threshold", [0, 1000], ids=["rolled", "written out"])
def test_lines_that_move_apart_end_each_by_its_own_breaks(threshold):
    qpu = _two_controllers()
    scheduled = pulse.compile(
        rounds_on_two_controllers, quantum_system=qpu, unroll_threshold=threshold
    ).lower(qpu.qudits[0], qpu.qudits[2], 40)
    timing = scheduled.timing
    first, second = timing.breaks
    # Each controller's wait holds its own lines and leaves the other's.
    assert (first.held_lines, first.free_lines) == ((0, 1), (2, 3))
    assert (second.held_lines, second.free_lines) == ((2, 3), (0, 1))
    assert (first.trips, first.shift_cycles) == (40, (0, 160))
    assert (second.trips, second.shift_cycles) == (40, (0, 560))
    ends = _line_ends(scheduled)
    # Not the program's length and both sums: the later of the two pairs.
    assert timing.latest_end_cycles == max(
        max(ends[0], ends[1]) + 40 * 160, max(ends[2], ends[3]) + 40 * 560
    )
    assert timing.reserved == (ReservedAnswer("own_wait", 80, 420),)


# ── The report travels with the program ─────────────────────────────────────


def test_a_pickled_program_keeps_its_kernel_lines():
    scheduled = _lowered(answer_wait)
    data = pickle.dumps(scheduled)
    again = pickle.loads(data)
    assert again.timing.breaks == scheduled.timing.breaks
    assert str(again.timing) == str(scheduled.timing)
    # The pickle names no type of this report, so another build reads it far
    # enough to say which build it needs.
    assert b"SitedRoutes" not in data and b"cudaq_pulse._timing" not in data
    assert type(again.classical.routes) is list


@pulse.kernel
def answer_wait_after_a_bound_wait(a, b, tau: float):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    wait(da, tau * pulse.ns)
    m = readout(rb, square(400 * pulse.ns, 0.05))
    t = next_wait.submit([m]).result()
    wait(db, t * pulse.ns, bounds=(20 * pulse.ns, 100 * pulse.ns))  # after a bound wait
    sync(da, db)
    drive(da, square(20 * pulse.ns, 0.2))


def _line_ends(scheduled) -> dict[int, int]:
    ends: dict[int, int] = {}
    for event in scheduled.schedule:
        if event.kind in ("drive", "readout", "wait"):
            ends[event.line] = max(ends.get(event.line, 0), event.start + event.duration_cycles)
    return ends


@pytest.mark.parametrize("tau", [100.0, 2500.0])
def test_a_call_of_a_kernel_with_float_arguments_reports_its_own_schedule(tau):
    compiled = pulse.compile(answer_wait_after_a_bound_wait, control_system=SYSTEM)
    scheduled = compiled.lower(Q[0], Q[1], tau)
    timing = scheduled.timing
    (point,) = timing.breaks
    assert (point.source_file, point.source_line) == (__file__, _line("after a bound wait"))
    assert point.held_lines == (0, 1, 2)
    # The wait a call binds is no break: it is part of the call's schedule,
    # and the break is where that schedule has it, not where the schedule
    # at the lowest lengths does.
    (answer_wait,) = [e for e in scheduled.schedule if e.kind == "wait" and e.line == 1]
    assert answer_wait.start >= round(tau * 2)
    assert point.first_cycles == answer_wait.start
    assert f"exact up to cycle {answer_wait.start}\n" in str(timing)
    # The drive after the sync and the wait's own line end 160 later at most.
    ends = _line_ends(scheduled)
    assert timing.latest_end_cycles == max(ends[0], ends[1]) + 160
    assert timing.latest_end_cycles == round(float(scheduled.duration) * 2) + 160


@pulse.kernel
def bound_wait_after_an_answer_wait(a, b, tau: float):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400 * pulse.ns, 0.05))
    t = next_wait.submit([m]).result()
    wait(db, t * pulse.ns, bounds=(20 * pulse.ns, 100 * pulse.ns))
    wait(db, tau * pulse.ns)
    sync(da, db)
    drive(da, square(20 * pulse.ns, 0.2))


def test_a_wait_a_call_binds_after_the_break_counts_in_the_latest_end():
    compiled = pulse.compile(bound_wait_after_an_answer_wait, control_system=SYSTEM)
    scheduled = compiled.lower(Q[0], Q[1], 2500.0)
    timing = scheduled.timing
    ends = _line_ends(scheduled)
    assert ends[1] >= 5000
    assert timing.latest_end_cycles == max(ends[0], ends[1]) + 160


# ── What the schedule reserves, per function ────────────────────────────────

SIZED = ControlSystem(
    links={
        "fb": pulse.Link(fixed_ns=4, feedback_ns=8),
        "sized": pulse.Link(fixed_ns=4, feedback_ns=8, bytes_per_ns=0.01),
    }
)


@pulse.classical(link="sized", max_latency_ns=200)
def tally(bits: pulse.Bits) -> float:
    return float(sum(bits))


@pulse.kernel
def shorter_version_first(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m1 = readout(rb, square(400 * pulse.ns, 0.05))
    first = tally.submit([m1]).result()
    m2 = readout(rb, square(400 * pulse.ns, 0.05))
    flip = decide.submit([m2]).result()
    # Nine bits take a byte more than one.
    more = [readout(rb, square(400 * pulse.ns, 0.05)) for _ in range(9)]
    second = tally.submit(more).result()
    third = tally.submit(more).result()
    sync(db, rb)
    if flip:
        drive(db, square(40 * pulse.ns, (first + second + third) / 100))


@pulse.kernel
def longer_version_first(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m2 = readout(rb, square(400 * pulse.ns, 0.05))
    flip = decide.submit([m2]).result()
    more = [readout(rb, square(400 * pulse.ns, 0.05)) for _ in range(9)]
    first = tally.submit(more).result()
    m1 = readout(rb, square(400 * pulse.ns, 0.05))
    second = tally.submit([m1]).result()
    third = tally.submit([m1]).result()
    sync(db, rb)
    if flip:
        drive(db, square(40 * pulse.ns, (first + second + third) / 100))


@pytest.mark.parametrize(
    ("kernel", "order"),
    [
        (shorter_version_first, ["tally", "decide", "tally", "tally"]),
        (longer_version_first, ["decide", "tally", "tally", "tally"]),
    ],
)
def test_the_versions_of_a_function_are_one_reserved_row_in_the_order_of_first_calls(kernel, order):
    scheduled = pulse.compile(kernel, control_system=SIZED).lower(Q[0], Q[1])
    calls = scheduled.classical_report()
    # Two versions of tally, by the length of its list, with different
    # times, and decide called before or between them.
    times = {c.compiled_name: c.due_cycles - c.submit_cycles for c in calls}
    assert [c.function for c in calls] == order
    assert len({name for name in times if name.startswith("tally")}) == 2
    shorter, longer = sorted(t for name, t in times.items() if name.startswith("tally"))
    assert shorter < longer
    # One row per function with all its calls and the longest of its
    # versions, whichever comes first; the rows in the order of first calls.
    rows = {
        "tally": ReservedAnswer("tally", 3, longer),
        "decide": ReservedAnswer("decide", 1, times["decide__1"]),
    }
    assert scheduled.timing.reserved == tuple(rows[name] for name in dict.fromkeys(order))


# ── A kernel of any qudits ──────────────────────────────────────────────────


@pulse.kernel
def on_any_qudits(a: pulse.Qudit, b: pulse.Qudit):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400 * pulse.ns, 0.05))
    t = next_wait.submit([m]).result()
    wait(db, t * pulse.ns, bounds=(20 * pulse.ns, 100 * pulse.ns))
    sync(da, db)
    drive(da, square(20 * pulse.ns, 0.2))


def test_a_call_on_given_qudits_reports_their_lines():
    compiled = pulse.compile(on_any_qudits, control_system=SYSTEM)
    scheduled = compiled.lower(Q[3], Q[5])
    # The program is compiled for any qudits and bound to these by the call:
    # the report is of the call.
    assert scheduled.carriers
    timing = scheduled.timing
    assert timing.lines == (("drive", 3), ("drive", 5), ("readout", 5))
    (point,) = timing.breaks
    assert "  wait on q5.drive, its length an answer of next_wait" in str(timing)
    assert "held back, moving together: q3.drive, q5.drive, q5.readout" in str(timing)
    assert timing.latest_end_cycles == max(_line_ends(scheduled).values()) + 160
    assert point.first_cycles == next(e.start for e in scheduled.schedule if e.kind == "wait")


def test_the_types_are_in_the_compiler_module():
    assert pulse.compiler.Timing is Timing
    assert pulse.compiler.TimingBreak is TimingBreak
    assert pulse.compiler.ReservedAnswer is ReservedAnswer


# ── The lines are those of the trace that compiled the program ──────────────

_MODE = 1
_CAL = {"echo": True, "amp": 0.1}
_SEEN: list[int] = []


def waits_by_a_mode(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400 * pulse.ns, 0.05))
    t = next_wait.submit([m]).result()
    if _MODE == 1:
        wait(db, t * pulse.ns, bounds=(20 * pulse.ns, 100 * pulse.ns))  # the wait of mode 1
    else:
        wait(db, t * pulse.ns, bounds=(20 * pulse.ns, 100 * pulse.ns))  # the wait of mode 2


def waits_by_a_table(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400 * pulse.ns, 0.05))
    t = next_wait.submit([m]).result()
    if _CAL["echo"]:
        wait(db, t * pulse.ns, bounds=(20 * pulse.ns, 100 * pulse.ns))  # the wait with an echo
    else:
        wait(db, t * pulse.ns, bounds=(20 * pulse.ns, 100 * pulse.ns))  # the wait without


def test_a_global_changed_after_the_compile_does_not_move_the_line(monkeypatch):
    import tests.test_timing_report as here

    scheduled = _lowered(pulse.kernel(waits_by_a_mode))
    monkeypatch.setattr(here, "_MODE", 2)
    (point,) = scheduled.timing.breaks
    assert (point.source_file, point.source_line) == (__file__, _line("the wait of mode 1"))
    scheduled = _lowered(pulse.kernel(waits_by_a_table))
    monkeypatch.setitem(_CAL, "echo", False)
    (point,) = scheduled.timing.breaks
    assert (point.source_file, point.source_line) == (__file__, _line("the wait with an echo"))


def swept(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    drive(db, square(40 * pulse.ns, _CAL["amp"]))
    m = readout(rb, square(400 * pulse.ns, 0.05))
    t = next_wait.submit([m]).result()
    wait(db, t * pulse.ns, bounds=(20 * pulse.ns, 100 * pulse.ns))  # the wait of the sweep


def test_every_program_of_a_sweep_reports_its_line(monkeypatch):
    programs = []
    for amplitude in (0.1, 0.2, 0.3):
        monkeypatch.setitem(_CAL, "amp", amplitude)
        programs.append(_lowered(pulse.kernel(swept)))
    lines = [point.source_line for program in programs for point in program.timing.breaks]
    assert lines == [_line("the wait of the sweep")] * 3


def waits_after_host_code(a, b, rounds: int):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    _SEEN.append(1)
    for _ in range(rounds):
        m = readout(rb, square(400 * pulse.ns, 0.05))
        t = next_wait.submit([m]).result()
        wait(db, t * pulse.ns, bounds=(20 * pulse.ns, 100 * pulse.ns))  # after host code
        sync(db, rb)


@pytest.mark.parametrize("threshold", [0, 1000], ids=["rolled", "written out"])
def test_a_kernel_that_calls_into_its_host_code_reports_its_lines_too(threshold):
    del _SEEN[:]
    kernel = pulse.kernel(waits_after_host_code)
    (point,) = _lowered(kernel, 3, unroll_threshold=threshold).timing.breaks
    assert (point.source_file, point.source_line) == (__file__, _line("after host code"))
    assert point.trips == 3
    # The line is that of the one trace: the host code ran once.
    assert _SEEN == [1]


def test_nothing_of_the_trace_stays_with_the_program():
    import copy

    scheduled = _lowered(answer_wait)
    held = vars(scheduled.classical)
    assert set(held) <= {"routes", "by_name"}
    assert held["routes"].sites == {(__file__, _line("the wait")): 0}
    assert copy.copy(scheduled) is scheduled and copy.deepcopy(scheduled) is scheduled
    assert scheduled.timing.breaks[0].source_line == _line("the wait")


def test_programs_compiled_in_threads_report_their_own_lines():
    import threading

    found: list[tuple[str, int]] = []
    failures: list[BaseException] = []

    def compiles(body, mark):
        try:
            for _ in range(10):
                (point,) = _lowered(pulse.kernel(body)).timing.breaks
                found.append((mark, point.source_line))
        except BaseException as error:
            failures.append(error)

    threads = [
        threading.Thread(target=compiles, args=(body, mark))
        for body, mark in (
            (waits_by_a_mode, "the wait of mode 1"),
            (waits_by_a_table, "the wait with an echo"),
            (swept, "the wait of the sweep"),
            (waits_by_a_mode, "the wait of mode 1"),
        )
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert failures == [] and len(found) == 40
    assert all(line == _line(mark) for mark, line in found)
