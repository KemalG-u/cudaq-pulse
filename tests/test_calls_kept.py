# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The schedule passes place a ``pulse.call`` and keep it: the schedule of a
program whose gates are calls is the schedule of the same program with each
gate written where it is applied.

Each generated program (``_calls_kept_programs``) is scheduled two ways
under each policy, and the drives, readouts, waits and frame updates of the
controller export are compared: its gates as calls, and each gate's
operations in place (scheduled with the program around them). A call is
placed as its operations written in place, so the two are the same, but
where a call in a loop is placed as one unit with its function's own
timing, because its operations written in place move by different periods.
"""

from __future__ import annotations

import dataclasses
import re

import cudaq_pulse as pulse
import pytest
from cudaq_pulse._call_schedule import CallSchedule
from cudaq_pulse._loops import schedule_of
from cudaq_pulse._native import _cudaq_pulse_native as native
from cudaq_pulse.compiler import ScheduledEvent
from cudaq_pulse.ops import (
    drive,
    get_drive_line,
    get_readout_line,
    readout,
    shift_phase,
    square,
    sync,
    wait,
)

from tests._calls_kept_programs import (
    Machine,
    Program,
    calls_in_rounds_of_rounds,
    generate,
    in_a_loop,
)

PROGRAMS = generate(150)
POLICIES = ("asap", "alap", "rcp", "alap_rcp")
# Lanes for the policies with resource limits: few enough that gates wait.
LIMITS = {"max_drives": 2, "max_readouts": 1}


@pytest.fixture(scope="module")
def system():
    return pulse.quantum_system("transmon_surface17")


def scheduled(text: str, policy: str) -> str:
    """The module *text* scheduled under *policy* and verified."""
    module = native.MLIRPipeline().parse_to_module(text)
    module.schedule(policy, **(LIMITS if "rcp" in policy else {}))
    module.run_passes(["pulse-verify"])
    return module.print()


def events(text: str, program: Program, system) -> list[tuple]:
    loaded = pulse.load(text, entry="kernel", qudits=system.qudits[: program.qudits])
    return sorted(
        (e["kind"], e["line"], e["start_cycles"], e["duration_cycles"], tuple(e["iteration"]))
        for e in loaded.export_to_controller()["events"]
        if e["kind"] in ("drive", "readout", "wait", "frame_update")
    )


def compare(program: Program, policy: str, system) -> str:
    """Compares *program* under *policy*; how closely it matched."""
    text = program.text("kept")
    kept = scheduled(text, policy)
    # The calls stay calls (a loop's first round may be scheduled apart, with
    # calls of its own): no operation of a gate is written where it is
    # applied.
    assert kept.count("pulse.call @") >= text.count("pulse.call @")
    for op in ("pulse.drive ", "pulse.readout ", "pulse.wait ", "pulse.schedule_block"):
        assert kept.count(op) == text.count(op)
    with_calls = events(kept, program, system)
    assert with_calls
    if with_calls == events(scheduled(program.text("in_place"), policy), program, system):
        return "equal"
    assert in_a_loop(kept)
    return "kept whole"


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("part", range(6))
def test_a_program_schedules_as_its_gates_written_out(policy, part, system):
    for index in range(part, len(PROGRAMS), 6):
        compare(PROGRAMS[index], policy, system)


def test_the_programs_cover_what_they_are_for():
    rolled = [p for p in PROGRAMS if any(trips for trips, _ in p.runs)]
    assert len(PROGRAMS) == 150
    assert 40 < sum(p.rigid for p in PROGRAMS) < 110
    assert len(rolled) > 50
    assert any(p.measured is not None for p in PROGRAMS)
    used = {key for p in PROGRAMS for _, steps in p.runs for key, _, _ in steps}
    assert used == {"x", "h", "y", "rz", "cx", "cx_tuned", "cz"}


def _nodes(nodes) -> int:
    return sum(_nodes(node[1]) if len(node) == 2 else 1 for node in nodes)


@pytest.mark.parametrize("policy", POLICIES)
def test_the_schedule_read_through_calls_is_the_written_out_schedule(policy, system):
    """The event tree of a module with calls holds each called function
    once, and its reader gives the events, in the order, that the program
    with every call written out gives. (The functions and the nodes of
    the tree against the module's text: test/Python/calls_kept_tree_counts.py.)"""
    for program in PROGRAMS[::5]:
        module = native.MLIRPipeline().parse_to_module(program.text("kept"))
        module.schedule(policy, **(LIMITS if "rcp" in policy else {}))
        _, _, qudits = tree = module.event_tree(10_000)
        text = module.print()
        kept = schedule_of(tree, ScheduledEvent)
        assert type(kept) is CallSchedule
        loaded = pulse.load(text, entry="kernel", qudits=system.qudits[: program.qudits])
        # The module as scheduled names no qudit of a system yet: its lines
        # are those of the entry's arguments.
        assert set(qudits) == {-1}
        written = [dataclasses.replace(event, qudit=-1) for event in loaded.schedule]
        assert len(kept) == len(written)
        assert list(kept) == written
        for index in (0, len(written) // 2, -1):
            assert kept[index] == written[index]
        assert kept[1:5] == written[1:5]
        assert kept.latest_end() == max(event.end for event in written)
        assert kept.latest_end(timed_only=True) == kept.latest_end()


# Rounds of a call of x and of rz, which tests/test_program_tree.py reads.
_D, _T = "!pulse.drive_line", "!pulse.tone"
_TIMED = "pulse.schedule_state = #pulse.schedule_state<timed>"
_DRIVES = f"{_D}, !pulse.waveform, {_T} -> {_D}, {_T}"
_SQUARE = "i64, f64, f64 -> !pulse.waveform"


def _square(name: str, cycles: int) -> str:
    return (
        f"    %n{name} = arith.constant {cycles} : i64\n"
        f"    %a{name} = arith.constant 0.25 : f64\n"
        f"    %z{name} = arith.constant 0.0 : f64\n"
        f"    %w{name} = pulse.square %n{name}, %a{name}, %z{name} : {_SQUARE}\n"
    )


def _at(start: int, cycles: int) -> str:
    return f"<{{duration_cycles = {cycles} : i64, start_cycles = {start} : i64}}>"


X40 = (
    f"  func.func private @x(%d: {_D}, %t: {_T}) -> ({_D}, {_T}) attributes"
    f" {{pulse.length_cycles = 40 : i64, {_TIMED}}} {{\n"
    + _square("", 40)
    + f"    %d1, %t1 = pulse.drive %d, %w, %t {_at(0, 40)} : {_DRIVES}\n"
    f"    return %d1, %t1 : {_D}, {_T}\n  }}\n"
)
# A function that only changes a tone: it lasts no time.
RZ = (
    f"  func.func private @rz(%d: {_D}, %t: {_T}) -> ({_D}, {_T}) attributes"
    f" {{pulse.length_cycles = 0 : i64, {_TIMED}}} {{\n"
    "    %p = arith.constant 0.5 : f64\n"
    f"    %t1 = pulse.shift_phase %t, %p {_at(0, 0)} : {_T}, f64 -> {_T}\n"
    f"    return %d, %t1 : {_D}, {_T}\n  }}\n"
)


def _rounds_of_x_and_rz(rounds: int) -> str:
    return (
        "module {\n" + X40 + RZ + "  func.func @kernel(%q: !pulse.qudit, %other: !pulse.qudit) {\n"
        f"    %a, %at = pulse.get_drive_line %q : (!pulse.qudit) -> ({_D}, {_T})\n"
        f"    %b, %bt = pulse.get_drive_line %other : (!pulse.qudit) -> ({_D}, {_T})\n"
        "    %c0 = arith.constant 0 : index\n    %c1 = arith.constant 1 : index\n"
        f"    %cn = arith.constant {rounds} : index\n"
        f"    %out:4 = scf.for %i = %c0 to %cn step %c1 iter_args(%l = %a, %lt = %at, %m = %b,"
        f" %mt = %bt) -> ({_D}, {_T}, {_D}, {_T}) {{\n"
        f"      %x:2 = pulse.call @x(%l, %lt) : ({_D}, {_T}) -> ({_D}, {_T})\n"
        f"      %z:2 = pulse.call @rz(%x#0, %x#1) : ({_D}, {_T}) -> ({_D}, {_T})\n"
        # A change on a tone whose line the loop leaves alone.
        f"      %y:2 = pulse.call @rz(%m, %mt) : ({_D}, {_T}) -> ({_D}, {_T})\n"
        f"      scf.yield %z#0, %z#1, %y#0, %y#1 : {_D}, {_T}, {_D}, {_T}\n"
        "    }\n    return\n  }\n}\n"
    )


def _most_at_once(module, kind: str) -> int:
    """The most operations of *kind* a scheduled module without calls has
    at one instant."""
    edges = []
    for name, _, _, start, cycles in module.events():
        if name == kind and cycles > 0:
            edges += [(start, 1), (start + cycles, -1)]
    most = now = 0
    for _, step in sorted(edges):
        now += step
        most = max(most, now)
    return most


@pytest.mark.parametrize("policy", ("rcp", "alap_rcp"))
@pytest.mark.parametrize("drives", (1, 2))
def test_kept_calls_keep_the_resource_limits(policy, drives):
    """No generated program has more drives or readouts at once than may
    run at once, with its gates as calls."""
    for program in PROGRAMS[::3]:
        module = native.MLIRPipeline().parse_to_module(program.text("kept"))
        module.schedule(policy, max_drives=drives, max_readouts=1)
        module.run_passes(["pulse-expand-calls"])
        assert _most_at_once(module, "drive") <= drives
        assert _most_at_once(module, "readout") <= 1


# Rounds of rounds with a call in each (calls_in_rounds_of_rounds): a line
# that goes through both loops untouched, so that both carry lines that do
# not move alike; an inner loop whose lines all move alike; three loops.
ROUNDS_OF_ROUNDS = {
    "a line idle through both": {},
    "inner lines move alike": {"idle_through_inner": False},
    "three loops": {"middle": 6},
    # The inner loop reads a value the round around it has before the loop,
    # so its first round is simulated apart from its last ones.
    "three loops, the inner reads from before it": {"middle": 6, "reads_before": True},
    "three loops, the inner reads from before it, lines alike": {
        "middle": 6,
        "reads_before": True,
        "idle_through_inner": False,
    },
}


@pytest.mark.pairwise
@pytest.mark.parametrize("drives", (2, 3))
@pytest.mark.parametrize("outer", (3, 4, 5, 1000))
@pytest.mark.parametrize("shape", ROUNDS_OF_ROUNDS)
def test_a_call_in_rounds_of_rounds_starts_no_earlier_than_time_zero(shape, outer, drives):
    """Placed from the end under resource limits, with calls in rounds of
    rounds and after them, no operation starts before time zero, and the
    lanes are used up to the limit. (A schedule from the end that would
    start the first round before time zero, and the pass's refusal to write
    it, are in schedule_rcp_alap_nested_loops_from_time_zero.mlir.)"""
    program = calls_in_rounds_of_rounds(outer, **ROUNDS_OF_ROUNDS[shape])
    module = native.MLIRPipeline().parse_to_module(program)
    module.schedule("alap_rcp", max_drives=drives, max_readouts=1)
    module.run_passes(["pulse-verify"])
    if outer <= 5:
        module.run_passes(["pulse-expand-calls"])
        assert _most_at_once(module, "drive") == drives
        assert min(start for _, _, _, start, _ in module.events()) >= 0


def _four_qudits(control_system):
    from cudaq_pulse.quantum_systems import PhysicalQudit

    qudits = {
        i: PhysicalQudit(i, 4.6e9 + 7.0e7 * i, 40.0, 20.0, anharmonicity_hz=-2.1e8)
        for i in range(4)
    }
    return pulse.quantum_system(
        name="four", qudits=qudits, clock_ghz=2.0, control_system=control_system
    )


def _controller(qudits, **options):
    return pulse.Controller(drive_lines=qudits, readout_lines=qudits, max_amplitude=1.0, **options)


@pulse.kernel
def loops_in_a_measured_arm(q0, q1, q2, q3):
    a, c, r = get_drive_line(q0), get_drive_line(q2), get_readout_line(q0)
    m = readout(r, square(16, 0.05))
    if m:
        for _ in range(3):
            for _ in range(4):
                drive(c, square(8, 0.1))
                drive(a, square(24, 0.2))


@pulse.kernel
def loops_in_an_arm_in_an_arm(q0, q1, q2, q3):
    a, d = get_drive_line(q0), get_drive_line(q3)
    r, s = get_readout_line(q0), get_readout_line(q2)
    m = readout(r, square(40, 0.05))
    if m:
        m2 = readout(s, square(24, 0.05))
        if m2:
            for _ in range(3):
                for _ in range(4):
                    readout(s, square(24, 0.05))
                sync(r, a)
    drive(d, square(24, 0.15))


def _two_controllers():
    return pulse.ControlSystem(
        controllers=[
            _controller([1, 3], feedback_latency_cycles=12),
            _controller([0, 2], peer_latency_cycles=24, clock_ghz=1.0),
        ],
        reference_clock_ghz=1.0,
    )


def _three_controllers():
    return pulse.ControlSystem(
        controllers=[
            _controller([0], feedback_latency_cycles=8, peer_latency_cycles={1: 20, 2: 60}),
            _controller(
                [1, 2], cycles_per_timestep=2, feedback_latency_cycles=0, peer_latency_cycles=36
            ),
            _controller([3], cycles_per_timestep=4, feedback_latency_cycles=24),
        ],
        reference_clock_ghz=2.0,
    )


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    "kernel, machine, late",
    [
        (loops_in_a_measured_arm, _two_controllers, ("drive", 1, 208, 8)),
        (loops_in_an_arm_in_an_arm, _three_controllers, ("drive", 1, 356, 24)),
    ],
    ids=["two controllers", "three controllers"],
)
def test_loops_in_a_measured_arm_on_several_controllers_are_scheduled_as_written_out(
    kernel, machine, late, policy
):
    """A loop in a kept loop in an arm that waits for a readout, on several
    controllers: kept, its operations start where the same rounds written
    out start. Under ``alap`` the operations of the controller that the
    answer reaches late start late, not at their earliest cycles."""
    system = _four_qudits(machine())
    events = []
    for threshold in (0, 10**6):
        lowered = pulse.compile(
            kernel, quantum_system=system, schedule=policy, passes=(), unroll_threshold=threshold
        ).lower(*system.qudits[:4])
        events.append(
            sorted((e.kind, e.line, e.start_cycles, e.duration_cycles) for e in lowered.schedule)
        )
    assert events[0] == events[1]
    if policy == "alap":
        assert late in events[0]


@pulse.kernel
def rounds_of_rounds_in_a_measured_arm(q0, q1, q2, q3):
    c, d, r = get_drive_line(q2), get_drive_line(q3), get_readout_line(q0)
    m = readout(r, square(16, 0.05))
    if m:
        for _ in range(3):
            for _ in range(3):
                drive(d, square(8, 0.15))
            wait(c, 4)


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    "machine",
    [
        lambda: None,
        lambda: pulse.ControlSystem(controllers=[_controller([0, 1, 2, 3])]),
        lambda: pulse.ControlSystem(
            controllers=[
                _controller([0, 1, 2, 3], feedback_latency_cycles=20, cycles_per_timestep=4)
            ],
            reference_clock_ghz=2.0,
        ),
    ],
    ids=["no controller", "one controller", "one controller with a feedback latency"],
)
def test_rounds_of_rounds_in_a_measured_arm_are_scheduled_as_written_out(machine, policy):
    """A loop of loops in an arm that waits for a readout, its outer round
    also on a line the inner loop leaves alone, on one controller or none:
    kept, it is scheduled as its rounds written out. Under ``alap`` the
    readout starts at 0 and the drives as late as the rounds allow; with a
    feedback latency every drive comes after the answer."""
    from cudaq_pulse.quantum_systems import PhysicalQudit

    qudits = {
        i: PhysicalQudit(i, 4.6e9 + 7.0e7 * i, 40.0, 20.0, anharmonicity_hz=-2.1e8)
        for i in range(4)
    }
    control_system = machine()
    options = {} if control_system is None else {"control_system": control_system}
    system = pulse.quantum_system(name="four", qudits=qudits, clock_ghz=2.0, **options)
    events = []
    for threshold in (0, 10**6):
        lowered = pulse.compile(
            rounds_of_rounds_in_a_measured_arm,
            quantum_system=system,
            schedule=policy,
            passes=(),
            unroll_threshold=threshold,
        ).lower(*system.qudits[:4])
        events.append(
            sorted((e.kind, e.line, e.start_cycles, e.duration_cycles) for e in lowered.schedule)
        )
    assert events[0] == events[1]
    readouts = [e for e in events[0] if e[0] == "readout"]
    assert len(readouts) == 1 and len(events[0]) == 1 + 9 + 3
    if policy in ("alap", "alap_rcp"):
        assert readouts[0][2] == 0


@pulse.kernel
def syncs_in_rounds_of_rounds_in_an_arm(q0, q1, q2, q3):
    a, b = get_drive_line(q0), get_drive_line(q1)
    c, d = get_drive_line(q2), get_drive_line(q3)
    r = get_readout_line(q0)
    drive(b, square(4, 0.15))
    m = readout(r, square(48, 0.05))
    if m:
        for _ in range(7):
            drive(d, square(4, 0.1))
            for _ in range(4):
                sync(c, r, a)
                sync(c, a)
                drive(a, square(8, 0.2))
            drive(b, square(12, 0.2))
            wait(a, 12)


@pulse.kernel
def a_loop_of_loops_whose_rounds_sync_a_line_after(q0, q1, q2, q3):
    b, c, d = get_drive_line(q1), get_drive_line(q2), get_drive_line(q3)
    r, s = get_readout_line(q0), get_readout_line(q2)
    drive(b, square(4, 0.15))
    drive(b, square(4, 0.1))
    m = readout(r, square(16, 0.05))
    if m:
        for _ in range(5):
            for _ in range(4):
                drive(d, square(8, 0.15))
            sync(s, c)
    drive(c, square(12, 0.1))


@pulse.kernel
def three_loops_deep_in_an_arm(q0, q1, q2, q3):
    b, d = get_drive_line(q1), get_drive_line(q3)
    r, s = get_readout_line(q0), get_readout_line(q2)
    m = readout(r, square(40, 0.05))
    if m:
        for _ in range(13):
            for _ in range(3):
                shift_phase(b.tone, 1.0)
                drive(d, square(12, 0.1))
                for _ in range(3):
                    readout(s, square(24, 0.05))
                    shift_phase(d.tone, 0.25)
                    drive(d, square(16, 0.2))


def _two_plain_controllers():
    return pulse.ControlSystem(controllers=[_controller([0, 1]), _controller([2, 3])])


@pytest.mark.parametrize(
    "kernel, machine",
    [
        (syncs_in_rounds_of_rounds_in_an_arm, _two_plain_controllers),
        (syncs_in_rounds_of_rounds_in_an_arm, _three_controllers),
        (a_loop_of_loops_whose_rounds_sync_a_line_after, _two_plain_controllers),
        (a_loop_of_loops_whose_rounds_sync_a_line_after, _three_controllers),
        (three_loops_deep_in_an_arm, _two_controllers),
        (three_loops_deep_in_an_arm, _three_controllers),
    ],
    ids=[
        "syncs in rounds of rounds, two controllers",
        "syncs in rounds of rounds, three controllers",
        "a sync after an inner loop, two controllers",
        "a sync after an inner loop, three controllers",
        "three loops deep, two controllers",
        "three loops deep, three controllers",
    ],
)
def test_rounds_an_inner_loop_leaves_out_start_each_controller_in_the_arm(kernel, machine):
    """Under ``alap`` on several controllers, a loop in a kept loop in a
    measured arm: the rounds the inner loop leaves out, their operations and
    their syncs, start each controller's part of the arm where the rounds
    written out start it, also two loops deep."""
    system = _four_qudits(machine())
    events = []
    for threshold in (0, 10**6):
        lowered = pulse.compile(
            kernel, quantum_system=system, schedule="alap", passes=(), unroll_threshold=threshold
        ).lower(*system.qudits[:4])
        events.append(
            sorted((e.kind, e.line, e.start_cycles, e.duration_cycles) for e in lowered.schedule)
        )
    assert events[0] == events[1]


@pulse.kernel
def loops_that_read_a_measurement_from_before_them(q0, q1, q2, q3):
    a, b = get_drive_line(q0), get_drive_line(q1)
    r, s = get_readout_line(q0), get_readout_line(q2)
    m0 = readout(r, square(16, 0.05))
    if m0:
        for _ in range(5):
            n = readout(s, square(16, 0.05))
            if n:
                wait(s, 4)
            for _ in range(5):
                for _ in range(4):
                    if n:
                        drive(a, square(4, 0.1))
            drive(b, square(12, 0.2))


def test_the_first_round_of_a_loop_simulated_apart_starts_its_controller_in_the_arm():
    """Under ``alap`` on two controllers, in a measured arm: the two inner
    loops read ``n``, measured before them, and so simulate their first round
    apart from the rest. The starts of that first round in the rounds they
    leave out keep their controller for the loop around, so each round's
    readout starts where the rounds written out start it."""
    system = _four_qudits(_two_controllers())
    events = []
    for threshold in (0, 10**6):
        lowered = pulse.compile(
            loops_that_read_a_measurement_from_before_them,
            quantum_system=system,
            schedule="alap",
            passes=(),
            unroll_threshold=threshold,
        ).lower(*system.qudits[:4])
        events.append(
            sorted((e.kind, e.line, e.start_cycles, e.duration_cycles) for e in lowered.schedule)
        )
    readouts = sorted(start for kind, _, start, _ in events[0] if kind == "readout")
    assert readouts[:5] == [0, 16, 96, 176, 256]
    assert events[0] == events[1]


def _loops_in_an_arm_after_a_wait(unroll_threshold: int):
    from tests.test_run_time_waits_across_controllers import when_it_comes

    @pulse.kernel(unroll_threshold=unroll_threshold)
    def loops_in_an_arm_after_a_wait(a, b):
        ra, da = get_readout_line(a), get_drive_line(a)
        rb, db = get_readout_line(b), get_drive_line(b)
        m = readout(ra, square(40, 0.1))
        if when_it_comes.submit([m]).result()[0]:
            drive(da, square(8, 0.1))
        n = readout(rb, square(40, 0.1))
        if n:
            for _ in range(3):
                for _ in range(4):
                    drive(db, square(8, 0.1))
                drive(da, square(8, 0.1))

    return loops_in_an_arm_after_a_wait


@pytest.mark.parametrize("policy", POLICIES)
def test_loops_in_an_arm_after_a_run_time_wait_on_another_controller_are_scheduled_as_written_out(
    policy,
):
    """An answer taken when it comes on the first of two controllers, then a
    loop of loops in an arm on the second controller's readout that drives on
    both: kept, its rounds start where the same rounds written out start, and
    the second controller's pulses start once it can know the wait ended
    (its peer latency and both start uncertainties: 11 cycles)."""
    from tests.test_run_time_waits_across_controllers import _SLOW, _device

    qpu = _device(False, **_SLOW)
    schedules = []
    for threshold in (0, 10**6):
        lowered = pulse.compile(
            _loops_in_an_arm_after_a_wait(threshold), quantum_system=qpu, schedule=policy, passes=()
        ).lower(qpu.qudits[0], qpu.qudits[2])
        schedules.append(lowered.schedule)
    assert schedules[0] == schedules[1]
    (answer,) = [e for e in schedules[0] if e.kind == "answer"]
    other = [e.start_cycles for e in schedules[0] if e.kind in ("drive", "readout") and e.line >= 2]
    assert len(other) == 1 + 12
    assert min(other) - (answer.start_cycles + answer.duration_cycles) >= 11


_TYPES = """!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
"""


def _waveform(name: str, cycles: int, amplitude: float = 0.2) -> str:
    return (
        f"%n{name} = arith.constant {cycles} : i64\n"
        f"%a{name} = arith.constant {amplitude} : f64\n"
        f"%z{name} = arith.constant 0.0 : f64\n"
        f"%w{name} = pulse.square %n{name}, %a{name}, %z{name} : i64, f64, f64 -> !w\n"
    )


def _ops(text: str) -> list[str]:
    """The kernel's operations, without value names, constants, shapes and
    the marks of the pass that places tone changes."""
    out = []
    for line in text[text.index("func.func @kernel(") :].splitlines():
        line = re.sub(r" \{pulse\.(unconsumed|carried|carried_in|exit_updates)[^}]*\}", "", line)
        line = re.sub(r"%[A-Za-z0-9_]+(#\d+)?(:\d+)?", "%", line).strip()
        if not re.match(r"% = (arith\.constant|pulse\.square|pulse\.duration_from_int)", line):
            out.append(line)
    return out


def _as_calls_and_in_place(kept: str, in_place: str, policy: str) -> tuple[str, list, list]:
    """*kept* (gates as calls) scheduled under *policy*, and the operations of
    it written out and of *in_place* (each gate written where it is applied)
    scheduled alike."""
    calls = scheduled(kept, policy)
    written = native.MLIRPipeline().parse_to_module(calls)
    written.run_passes(["pulse-expand-calls", "pulse-verify"])
    return calls, _ops(written.print()), _ops(scheduled(in_place, policy))


def _gate_loop_program(in_place: bool) -> str:
    """Three rounds of g1(q0, q2) and g1(q1, q0), then g1(q2, q1) and
    g0(q2, q1): g1 shifts the phase of its second qudit's tone and drives its
    first qudit for 24 cycles; g0 waits 32 cycles."""
    g1 = (
        "%p = arith.constant 0.5 : f64\n"
        "%u1 = pulse.shift_phase %u, %p{timing} : !t, f64 -> !t\n"
        + _waveform("g", 24)
        + "%d1, %t1 = pulse.drive %d, %wg, %t{drive} : !d, !w, !t -> !d, !t\n"
    )
    defs = ""
    if not in_place:
        defs = (
            "func.func private @g0(%d: !d, %t: !t, %e: !d, %u: !t) -> (!d, !t, !d, !t) "
            f"attributes {{pulse.length_cycles = 32 : i64, {_TIMED}}} {{\n"
            "%n = arith.constant 32 : i64\n"
            "%l = pulse.duration_from_int %n : (i64) -> !pulse.duration\n"
            "%d1 = pulse.wait %d, %l <{duration_cycles = 32 : i64, start_cycles = 0 : i64}>"
            " : (!d, !pulse.duration) -> !d\n"
            "return %d1, %t, %e, %u : !d, !t, !d, !t\n}\n"
            "func.func private @g1(%d: !d, %t: !t, %e: !d, %u: !t) -> (!d, !t, !d, !t) "
            f"attributes {{pulse.length_cycles = 24 : i64, {_TIMED}}} {{\n"
            + g1.format(
                timing=" <{duration_cycles = 0 : i64, start_cycles = 0 : i64}>",
                drive=" <{duration_cycles = 24 : i64, start_cycles = 0 : i64}>",
            )
            + "return %d1, %t1, %e, %u1 : !d, !t, !d, !t\n}\n"
        )
    names = iter(range(100))

    def gate(name: str, d: str, t: str, e: str, u: str) -> tuple[str, list[str]]:
        k = next(names)
        if not in_place:
            return (
                f"%c{k}:4 = pulse.call @{name}({d}, {t}, {e}, {u})"
                " : (!d, !t, !d, !t) -> (!d, !t, !d, !t)\n",
                [f"%c{k}#{i}" for i in range(4)],
            )
        if name == "g0":
            return (
                f"%n{k} = arith.constant 32 : i64\n"
                f"%l{k} = pulse.duration_from_int %n{k} : (i64) -> !pulse.duration\n"
                f"%x{k} = pulse.wait {d}, %l{k} : (!d, !pulse.duration) -> !d\n",
                [f"%x{k}", t, e, u],
            )
        return (
            f"%p{k} = arith.constant 0.5 : f64\n"
            f"%u{k} = pulse.shift_phase {u}, %p{k} : !t, f64 -> !t\n"
            + _waveform(str(k), 24)
            + f"%d{k}, %t{k} = pulse.drive {d}, %w{k}, {t} : !d, !w, !t -> !d, !t\n",
            [f"%d{k}", f"%t{k}", e, f"%u{k}"],
        )

    first, a = gate("g1", "%l0", "%s0", "%l2", "%s2")
    second, b = gate("g1", "%l1", "%s1", a[0], a[1])
    after, c = gate("g1", "%r#4", "%r#5", "%r#2", "%r#3")
    last, _ = gate("g0", *c)
    body = (
        "%r:6 = scf.for %i = %lo to %hi step %one iter_args("
        "%l0 = %q0d, %s0 = %q0t, %l1 = %q1d, %s1 = %q1t, %l2 = %q2d, %s2 = %q2t)"
        " -> (!d, !t, !d, !t, !d, !t) {\n"
        + first
        + second
        + f"scf.yield {b[2]}, {b[3]}, {b[0]}, {b[1]}, {a[2]}, {a[3]} : !d, !t, !d, !t, !d, !t\n}}\n"
    )
    return (
        _TYPES
        + defs
        + "func.func @kernel(%q0: !pulse.qudit, %q1: !pulse.qudit, %q2: !pulse.qudit) {\n"
        + "".join(
            f"%q{q}d, %q{q}t = pulse.get_drive_line %q{q} : (!pulse.qudit) -> (!d, !t)\n"
            for q in range(3)
        )
        + "%lo = arith.constant 0 : index\n%one = arith.constant 1 : index\n"
        + "%hi = arith.constant 3 : index\n"
        + body
        + after
        + last
        + "return\n}\n"
    )


@pytest.mark.parametrize("policy", POLICIES)
def test_a_call_whose_tone_change_a_loop_moves_apart_leaves_the_other_calls_in_place(policy):
    """Under "alap_rcp" the second call in the loop has its drive move by 48
    cycles a round and its phase change, written in place, by 32: that call's
    change keeps the place the schedule gave it beside its drive. The changes
    of every other call, in the loop's first round taken out of it and after
    the loop, are placed as written in place (at 0, 48 and 128 cycles), not
    beside their calls' drives. Under the other policies the program is the
    one written in place. (The changes under "alap_rcp":
    test/Python/calls_kept_in_place.py.)"""
    calls, written, in_place = _as_calls_and_in_place(
        _gate_loop_program(False), _gate_loop_program(True), policy
    )
    if policy != "alap_rcp":
        assert written == in_place


def _hands_on_program(in_place: bool) -> str:
    """Five rounds of: two rounds of an 8-cycle drive on q2 and g1, which
    waits 16 cycles on q2's readout line, syncs it with the drive line, and
    hands both tones on untouched; then g3, a 40-cycle drive on q2."""
    defs = ""
    if not in_place:
        defs = (
            "func.func private @g1(%d: !d, %t: !t, %r: !r, %u: !t) -> (!d, !t, !r, !t) "
            f"attributes {{pulse.length_cycles = 16 : i64, {_TIMED}}} {{\n"
            "%n = arith.constant 16 : i64\n"
            "%l = pulse.duration_from_int %n : (i64) -> !pulse.duration\n"
            "%r1 = pulse.wait %r, %l <{duration_cycles = 16 : i64, start_cycles = 0 : i64}>"
            " : (!r, !pulse.duration) -> !r\n"
            "%s:2 = pulse.sync %d, %r1 : !d, !r -> !d, !r\n"
            "return %s#0, %t, %s#1, %u : !d, !t, !r, !t\n}\n"
            "func.func private @g3(%d: !d, %t: !t) -> (!d, !t) "
            f"attributes {{pulse.length_cycles = 40 : i64, {_TIMED}}} {{\n"
            + _waveform("g", 40, 0.3)
            + "%d1, %t1 = pulse.drive %d, %wg, %t"
            " <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>"
            " : !d, !w, !t -> !d, !t\n"
            "return %d1, %t1 : !d, !t\n}\n"
        )
        g1 = (
            "%c:4 = pulse.call @g1(%d1, %t1, %ir, %iu) : (!d, !t, !r, !t) -> (!d, !t, !r, !t)\n"
            "scf.yield %c#0, %c#1, %c#2, %c#3 : !d, !t, !r, !t\n"
        )
        g3 = "%e:2 = pulse.call @g3(%in#0, %in#1) : (!d, !t) -> (!d, !t)\n"
    else:
        g1 = (
            "%n = arith.constant 16 : i64\n"
            "%l = pulse.duration_from_int %n : (i64) -> !pulse.duration\n"
            "%r1 = pulse.wait %ir, %l : (!r, !pulse.duration) -> !r\n"
            "%s:2 = pulse.sync %d1, %r1 : !d, !r -> !d, !r\n"
            "scf.yield %s#0, %t1, %s#1, %iu : !d, !t, !r, !t\n"
        )
        g3 = (
            _waveform("g", 40, 0.3)
            + "%e:2 = pulse.drive %in#0, %wg, %in#1 : !d, !w, !t -> !d, !t\n"
        )
    return (
        _TYPES + defs + "func.func @kernel(%q2: !pulse.qudit) {\n"
        "%d, %t = pulse.get_drive_line %q2 : (!pulse.qudit) -> (!d, !t)\n"
        "%r, %u = pulse.get_readout_line %q2 : (!pulse.qudit) -> (!r, !t)\n"
        "%lo = arith.constant 0 : index\n%one = arith.constant 1 : index\n"
        "%two = arith.constant 2 : index\n%five = arith.constant 5 : index\n"
        "%out:4 = scf.for %i = %lo to %five step %one iter_args("
        "%od = %d, %ot = %t, %or = %r, %ou = %u) -> (!d, !t, !r, !t) {\n"
        "%in:4 = scf.for %j = %lo to %two step %one iter_args("
        "%id = %od, %it = %ot, %ir = %or, %iu = %ou) -> (!d, !t, !r, !t) {\n"
        + _waveform("k", 8, 0.15)
        + "%d1, %t1 = pulse.drive %id, %wk, %it : !d, !w, !t -> !d, !t\n"
        + g1
        + "}\n"
        + g3
        + "scf.yield %e#0, %e#1, %in#2, %in#3 : !d, !t, !r, !t\n}\n"
        "return\n}\n"
    )


@pytest.mark.parametrize("policy", POLICIES)
def test_a_call_that_hands_tones_on_through_rounds_written_out_is_placed_in_place(policy):
    """g1 hands both tones on untouched, to the next round of the inner loop
    and through it to the outer loop. The schedule passes write the inner
    loop's rounds out and take the outer loop's first round out of it: each
    call still finds the tones it takes there and is placed as written in
    place (its wait at 32 cycles into the outer loop's round), not as one
    unit at its function's timing."""
    calls, written, in_place = _as_calls_and_in_place(
        _hands_on_program(False), _hands_on_program(True), policy
    )
    assert written == in_place


def _wait_length_program(in_place: bool, cycles: int) -> str:
    """A 24-cycle drive on q1, then g(cycles): g waits the cycles it takes on
    q0 and drives q0 and q1 for 40 cycles, timed for a 16-cycle wait."""
    if in_place:
        return (
            _TYPES + "func.func @kernel(%q0: !pulse.qudit, %q1: !pulse.qudit) {\n"
            "%d, %t = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)\n"
            "%e, %u = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)\n"
            + _waveform("0", 24)
            + "%e1, %u1 = pulse.drive %e, %w0, %u : !d, !w, !t -> !d, !t\n"
            f"%k = arith.constant {cycles} : i64\n"
            "%l = pulse.duration_from_int %k : (i64) -> !pulse.duration\n"
            "%d1 = pulse.wait %d, %l : (!d, !pulse.duration) -> !d\n"
            + _waveform("1", 40)
            + "%d2, %t2 = pulse.drive %d1, %w1, %t : !d, !w, !t -> !d, !t\n"
            "%e2, %u2 = pulse.drive %e1, %w1, %u1 : !d, !w, !t -> !d, !t\n"
            "return\n}\n"
        )
    return (
        _TYPES
        + "func.func private @g(%n: i64, %d: !d, %t: !t, %e: !d, %u: !t) -> (!d, !t, !d, !t) "
        f"attributes {{pulse.length_cycles = 56 : i64, {_TIMED}}} {{\n"
        "%l = pulse.duration_from_int %n : (i64) -> !pulse.duration\n"
        "%d1 = pulse.wait %d, %l <{duration_cycles = 16 : i64, start_cycles = 0 : i64}>"
        " : (!d, !pulse.duration) -> !d\n"
        + _waveform("1", 40)
        + "%d2, %t2 = pulse.drive %d1, %w1, %t"
        " <{duration_cycles = 40 : i64, start_cycles = 16 : i64}>"
        " : !d, !w, !t -> !d, !t\n"
        "%e1, %u1 = pulse.drive %e, %w1, %u <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>"
        " : !d, !w, !t -> !d, !t\n"
        "return %d2, %t2, %e1, %u1 : !d, !t, !d, !t\n}\n"
        "func.func @kernel(%q0: !pulse.qudit, %q1: !pulse.qudit) {\n"
        "%d, %t = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)\n"
        "%e, %u = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)\n"
        + _waveform("0", 24)
        + "%e1, %u1 = pulse.drive %e, %w0, %u : !d, !w, !t -> !d, !t\n"
        f"%k = arith.constant {cycles} : i64\n"
        "%c:4 = pulse.call @g(%k, %d, %t, %e1, %u1) : (i64, !d, !t, !d, !t) -> (!d, !t, !d, !t)\n"
        "return\n}\n"
    )


@pytest.mark.parametrize("policy", POLICIES)
def test_a_call_that_passes_the_length_its_function_is_timed_at_is_placed_in_place(policy):
    """g waits as long as the number it takes, and is timed for 16 cycles. A
    call that passes 16 is placed as g written in place: under "asap" its
    wait and drive on q0 start while q1's drive before the call runs, and
    its drive on q1 after that one."""
    calls, written, in_place = _as_calls_and_in_place(
        _wait_length_program(False, 16), _wait_length_program(True, 16), policy
    )
    assert written == in_place
    assert "op_starts" in calls or policy != "asap"


def test_a_call_whose_function_starts_after_a_gap_starts_at_its_first_operation():
    """g's only drive starts at its cycle 8 (a gap its writer left without a
    wait). The call follows a 40-cycle drive on the same line: written in
    place, g's drive starts at 40, and so does the call, which lasts 40
    cycles and gives the drive its start (0) rather than reaching back over
    the drive before it. (The call's numbers:
    test/Python/calls_kept_in_place.py.)"""
    kept = (
        _TYPES + "func.func private @g(%d: !d, %t: !t) -> (!d, !t) "
        f"attributes {{pulse.length_cycles = 48 : i64, {_TIMED}}} {{\n"
        + _waveform("1", 40)
        + "%d1, %t1 = pulse.drive %d, %w1, %t"
        " <{duration_cycles = 40 : i64, start_cycles = 8 : i64}>"
        " : !d, !w, !t -> !d, !t\n"
        "return %d1, %t1 : !d, !t\n}\n"
        "func.func @kernel(%q0: !pulse.qudit) {\n"
        "%d, %t = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)\n"
        + _waveform("0", 40)
        + "%d1, %t1 = pulse.drive %d, %w0, %t : !d, !w, !t -> !d, !t\n"
        "%c:2 = pulse.call @g(%d1, %t1) : (!d, !t) -> (!d, !t)\n"
        "return\n}\n"
    )
    for policy in POLICIES:
        calls = scheduled(kept, policy)
        # Loaded as written, the call lasts until its operation ends, less
        # than its function's own length (48).
        program = pulse.load(
            calls, entry="kernel", qudits=pulse.quantum_system("transmon_surface17").qudits[:1]
        )
        assert sorted(e.start_cycles for e in program.schedule if e.kind == "drive") == [0, 40]


_TONES_APART_CALLEE = """!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform
func.func private @g(%a: f64, %d0: !d, %t0: !t, %d1: !d, %t1: !t) -> (!d, !t, !d, !t)
    attributes {pulse.length_cycles = 72 : i64,
                pulse.schedule_state = #pulse.schedule_state<timed>} {
  %z = arith.constant 0.0 : f64
  %p = arith.constant 0.1 : f64
  %f = arith.constant 2.0e6 : f64
  %c24 = arith.constant 24 : i64
  %c8 = arith.constant 8 : i64
  %c16 = arith.constant 16 : i64
  %l24 = pulse.duration_from_int %c24 : (i64) -> !pulse.duration
  %l8 = pulse.duration_from_int %c8 : (i64) -> !pulse.duration
  %t0a = pulse.set_phase %t0, %p <{duration_cycles = 0 : i64, start_cycles = 0 : i64}>
      : !t, f64 -> !t
  %d1a = pulse.wait %d1, %l24 <{duration_cycles = 24 : i64, start_cycles = 0 : i64}>
      : (!d, !pulse.duration) -> !d
  %t0b = pulse.shift_frequency %t0a, %f <{duration_cycles = 0 : i64, start_cycles = 0 : i64}>
      : !t, f64 -> !t
  %d1b = pulse.wait %d1a, %l8 <{duration_cycles = 8 : i64, start_cycles = 24 : i64}>
      : (!d, !pulse.duration) -> !d
  %w16 = pulse.square %c16, %a, %z : i64, f64, f64 -> !w
  %d1c, %t1a = pulse.drive %d1b, %w16, %t1
      <{duration_cycles = 16 : i64, start_cycles = 32 : i64}> : !d, !w, !t -> !d, !t
  %w24 = pulse.square %c24, %a, %z : i64, f64, f64 -> !w
  %d1d, %t1b = pulse.drive %d1c, %w24, %t1a
      <{duration_cycles = 24 : i64, start_cycles = 48 : i64}> : !d, !w, !t -> !d, !t
  return %d0, %t0b, %d1d, %t1b : !d, !t, !d, !t
}
"""

_TONES_APART_ROUND = """
      %w8 = pulse.square %c8, %a, %z : i64, f64, f64 -> !w
      %dd, %td = pulse.drive %r#0, %w8, %r#1 : !d, !w, !t -> !d, !t
      %s = arith.constant 0.3 : f64
      %ts = pulse.shift_phase %td, %s : !t, f64 -> !t
      scf.yield %dd, %ts, %r#2, %r#3 : !d, !t, !d, !t
"""


def _tones_apart(in_place: bool) -> str:
    """A loop of 3 rounds of a call of @g, which changes the tone of a line
    it plays nothing on (t0), and a drive on that line with the tone the
    call returns; `in_place`: @g's operations written in the round. The
    drive's line repeats every 8 cycles, @g's other line every 72: the
    call's operations move apart."""
    if in_place:
        head = "!d = !pulse.drive_line\n!t = !pulse.tone\n!w = !pulse.waveform\n"
        round_ = """      %p = arith.constant 0.1 : f64
      %f = arith.constant 2.0e6 : f64
      %c24 = arith.constant 24 : i64
      %c16 = arith.constant 16 : i64
      %l24 = pulse.duration_from_int %c24 : (i64) -> !pulse.duration
      %l8 = pulse.duration_from_int %c8 : (i64) -> !pulse.duration
      %t0a = pulse.set_phase %t0, %p : !t, f64 -> !t
      %d1a = pulse.wait %d1, %l24 : (!d, !pulse.duration) -> !d
      %t0b = pulse.shift_frequency %t0a, %f : !t, f64 -> !t
      %d1b = pulse.wait %d1a, %l8 : (!d, !pulse.duration) -> !d
      %w16 = pulse.square %c16, %a, %z : i64, f64, f64 -> !w
      %d1c, %t1a = pulse.drive %d1b, %w16, %t1 : !d, !w, !t -> !d, !t
      %w24 = pulse.square %c24, %a, %z : i64, f64, f64 -> !w
      %d1d, %t1b = pulse.drive %d1c, %w24, %t1a : !d, !w, !t -> !d, !t
"""
        results = ("%d0", "%t0b", "%d1d", "%t1b")
    else:
        head = _TONES_APART_CALLEE
        round_ = (
            "      %r:4 = pulse.call @g(%a, %d0, %t0, %d1, %t1)"
            " : (f64, !d, !t, !d, !t) -> (!d, !t, !d, !t)\n"
        )
        results = ("%r#0", "%r#1", "%r#2", "%r#3")
    after = _TONES_APART_ROUND
    for k, value in enumerate(results):
        after = after.replace(f"%r#{k}", value)
    return (
        head
        + """func.func @kernel(%q0: !pulse.qudit, %q1: !pulse.qudit) {
  %e0, %u0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
  %e1, %u1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %a = arith.constant 0.1 : f64
  %z = arith.constant 0.0 : f64
  %c8 = arith.constant 8 : i64
  %lo = arith.constant 0 : index
  %one = arith.constant 1 : index
  %hi = arith.constant 3 : index
  %L:4 = scf.for %i = %lo to %hi step %one
      iter_args(%d0 = %e0, %t0 = %u0, %d1 = %e1, %t1 = %u1) -> (!d, !t, !d, !t) {
"""
        + round_
        + after
        + """  }
  return
}
"""
    )


@pytest.mark.parametrize("policy", POLICIES)
def test_a_call_in_a_loop_that_changes_a_tone_it_plays_nothing_on_plays_as_written_out(
    system, policy
):
    # The call's operations move apart (its drive line every 72 cycles, the
    # caller's drive on the tone's line every 8): it is written out, so its
    # tone changes are placed before that drive, as in place, and not where
    # the call would start (72 cycles a round later).
    def drives(text):
        program = pulse.load(text, entry="kernel", qudits=system.qudits[:2], schedule=policy)
        return sorted(
            (e["line"], e["start_cycles"], round(e["phase_rad"], 9), e["frequency_hz"])
            for e in program.export_to_controller()["events"]
            if e["kind"] == "drive"
        )

    kept, in_place = drives(_tones_apart(False)), drives(_tones_apart(True))
    assert kept == in_place
    if policy == "asap":
        # Placed whole, the call changed the tone at its own start, after
        # the drive that reads it: the drives on line 0 played other phases.
        assert [phase for line, _, phase, _ in kept if line == 0] == [0.1, 0.1, 0.1]


def test_loop_timings_take_a_kept_calls_start_less_its_lines_delay():
    # A call placed as written in place, on a line with a delay, starts where
    # its first operation is placed, the delay late: the loop's first round
    # starts the delay earlier, as written out.
    import random

    from tests._calls_kept_programs import Machine, machines

    base = machines(10, 2)[6]
    rng = random.Random(1006)
    machine = Machine(
        base.grids,
        base.owners,
        tuple(rng.choice([0, 0, 1, 2]) for _ in base.grids),
        tuple(rng.choice([0, 3, 5, 8, 12]) for _ in range(4)),
    )
    text = generate(10, 1)[6].text("kept", machine)
    for policy in POLICIES:
        kept = native.MLIRPipeline().parse_to_module(text)
        kept.schedule(policy)
        written = native.MLIRPipeline().parse_to_module(kept.print())
        written.run_passes(["pulse-expand-calls"])
        assert [r[:3] for r in kept.loop_timings()] == [r[:3] for r in written.loop_timings()]
    assert [r[2] for r in kept.loop_timings()] == [66]


def _stated(op_starts: str, duration: int = 32, after: int = 64) -> str:
    """@g drives d at 0 and 16 (16 cycles each) with a phase shift between,
    and e at 0; the kernel calls it at 0 with `op_starts` and drives d
    again at `after`."""
    return f"""!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform
func.func private @g(%d: !d, %t: !t, %e: !d, %u: !t) -> (!d, !t, !d, !t)
    attributes {{pulse.length_cycles = 32 : i64,
                pulse.schedule_state = #pulse.schedule_state<timed>}} {{
  %c16 = arith.constant 16 : i64
  %a = arith.constant 0.2 : f64
  %z = arith.constant 0.0 : f64
  %ph = arith.constant 0.5 : f64
  %w = pulse.square %c16, %a, %z : i64, f64, f64 -> !w
  %d1, %t1 = pulse.drive %d, %w, %t <{{duration_cycles = 16 : i64, start_cycles = 0 : i64}}>
      : !d, !w, !t -> !d, !t
  %t2 = pulse.shift_phase %t1, %ph <{{duration_cycles = 0 : i64, start_cycles = 16 : i64}}>
      : !t, f64 -> !t
  %d2, %t3 = pulse.drive %d1, %w, %t2 <{{duration_cycles = 16 : i64, start_cycles = 16 : i64}}>
      : !d, !w, !t -> !d, !t
  %e1, %u1 = pulse.drive %e, %w, %u <{{duration_cycles = 16 : i64, start_cycles = 0 : i64}}>
      : !d, !w, !t -> !d, !t
  return %d2, %t3, %e1, %u1 : !d, !t, !d, !t
}}
func.func @kernel(%q0: !pulse.qudit, %q1: !pulse.qudit)
    attributes {{pulse.schedule_state = #pulse.schedule_state<timed>}} {{
  %d, %t = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
  %e, %u = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %c:4 = pulse.call @g(%d, %t, %e, %u)
      <{{duration_cycles = {duration} : i64, op_starts = array<i64: {op_starts}>,
        start_cycles = 0 : i64}}> : (!d, !t, !d, !t) -> (!d, !t, !d, !t)
  %c16 = arith.constant 16 : i64
  %a = arith.constant 0.1 : f64
  %z = arith.constant 0.0 : f64
  %w = pulse.square %c16, %a, %z : i64, f64, f64 -> !w
  %d9, %t9 = pulse.drive %c#0, %w, %c#1
      <{{duration_cycles = 16 : i64, start_cycles = {after} : i64}}>
      : !d, !w, !t -> !d, !t
  return
}}
"""


@pytest.mark.parametrize(
    ("op_starts", "duration", "after", "message"),
    [
        ("0, 16, 16", 32, 64, "kernel calls g with 3 op_starts, and g places 4 operations"),
        ("0, 16, 16, 0, 0", 32, 64, "kernel calls g with 5 op_starts, and g places 4 operations"),
        (
            "-8, 16, 16, 0",
            32,
            64,
            "kernel calls g with an op_start of -8 cycles, outside the call's 32 cycles",
        ),
        (
            "0, 8, 8, 0",
            32,
            64,
            "kernel calls g with op_starts that start its pulse.drive at cycle 8, before the"
            " operation before it on its line ends at cycle 16",
        ),
        (
            "40, 0, 0, 0",
            56,
            80,
            "kernel calls g with op_starts that start its pulse.drive at cycle 0, before the"
            " operation before it on its line ends at cycle 56",
        ),
        (
            "0, 16, 16, 0",
            32,
            20,
            "in kernel, the pulse.drive at cycle 20 after the call of g starts before that"
            " call's operations on its line end at cycle 32",
        ),
    ],
    ids=["too_few", "too_many", "negative", "overlap", "reversed", "follower_inside"],
)
def test_a_load_names_the_call_whose_op_starts_it_refuses(
    system, op_starts, duration, after, message
):
    with pytest.raises(pulse.CompilationError) as refused:
        pulse.load(_stated(op_starts, duration, after), entry="kernel", qudits=system.qudits[:2])
    assert str(refused.value).splitlines()[0].startswith("load: " + message)


def _kept_and_in_place(program: Program, policy: str, machine=None) -> tuple:
    """*program* kept and written in place, each scheduled under *policy*."""
    out = []
    for form in ("kept", "in_place"):
        module = native.MLIRPipeline().parse_to_module(program.text(form, machine))
        module.schedule(policy, **(LIMITS if "rcp" in policy else {}))
        module.run_passes(["pulse-verify"])
        out.append(module)
    return tuple(out)


# Nine rounds of y on q2, x on q0 and dz2 on q1 and q0, then h on q1, with
# q0's lines 3 cycles late.
_DELAYED_DZ2 = Program(
    3, [(9, [("y", (2,), 2), ("x", (0,), 2), ("dz2", (1, 0), 0)]), (None, [("h", (1,), 0)])]
)
# One control system: q0's lines start 3 cycles late.
DELAYED_DZ2_MACHINE = Machine((1, 1), (1, 0, 1, 0), (), (3, 0, 0, 0))


@pytest.mark.parametrize("policy", POLICIES)
def test_a_call_on_delayed_lines_lasts_until_its_operations_placed_end(policy, system):
    # The copy of dz2 for q0's delay lasts 43 cycles, its change at the end;
    # placed as written in place, the change is made as soon as q0's x is
    # done, and the call ends with its drive: h on q1 then follows the call
    # where the schedule placed it, as it follows dz2 written in place.
    from cudaq_pulse import Controller, ControlSystem
    from cudaq_pulse.controller import DriveLine

    # (The length of each call of dz2: test/Python/calls_kept_in_place.py.)
    kept, in_place = _kept_and_in_place(_DELAYED_DZ2, policy, DELAYED_DZ2_MACHINE)
    assert [r[:6] for r in kept.loop_timings()] == [r[:6] for r in in_place.loop_timings()]
    clock = system.clock_ghz
    control = ControlSystem(
        controllers=[
            Controller(
                clock_ghz=clock,
                drive_lines=[DriveLine(q, delay_ns=3 / clock if q == 0 else 0) for q in range(17)],
                readout_lines=list(range(17)),
            )
        ],
        max_concurrent_drives=2,
        max_concurrent_readouts=1,
    )
    loaded = {}
    for form in ("kept", "in_place"):
        program = pulse.load(
            _DELAYED_DZ2.text(form),
            entry="kernel",
            qudits=system.qudits[:3],
            schedule=policy,
            control_system=control,
        )
        loaded[form] = sorted(
            (e["kind"], e["qudit"], e["start_cycles"], e["duration_cycles"])
            for e in program.export_to_controller()["events"]
        )
    assert loaded["kept"] == loaded["in_place"]


# A loop of calls that only change tones, after gates that leave those tones
# busy: each call starts where its change is placed.
_TONES_ONLY = Program(
    3,
    [
        (None, [("pz2", (2, 1), 0), ("cx", (0, 2), 0), ("pz2", (0, 2), 0)]),
        (None, [("h", (1,), 0), ("zc", (1,), 2), ("pz2", (2, 1), 0)]),
        (3, [("fc", (0,), 0), ("pz2", (1, 0), 0), ("fc", (1,), 0)]),
    ],
)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_call_that_only_changes_tones_starts_at_its_change(policy):
    # Its loops are timed as written in place. (Each such call lasts no time
    # and states no op_starts: test/Python/calls_kept_in_place.py.)
    kept, in_place = _kept_and_in_place(_TONES_ONLY, policy)
    assert [r[:6] for r in kept.loop_timings()] == [r[:6] for r in in_place.loop_timings()]


@pytest.mark.parametrize("policy", POLICIES)
def test_a_tone_change_on_a_delayed_line_is_read_as_written_in_place(policy):
    # Two rounds of zc on q1 and on q2, whose lines are 3 cycles late: no
    # pulse moves, so the changes are read where they are placed, in the
    # loop's timings, kept as written in place.
    from tests._calls_kept_programs import Machine

    machine = Machine((1, 4), (1, 0, 0, 1), (), (5, 3, 3, 0))
    program = Program(3, [(2, [("zc", (1,), 2), ("zc", (2,), 2)])])
    kept, in_place = _kept_and_in_place(program, policy, machine)
    assert [r[:6] for r in kept.loop_timings()] == [r[:6] for r in in_place.loop_timings()]
