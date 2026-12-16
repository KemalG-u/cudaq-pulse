# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A branch on what an earlier branch gave, simulated against the same
source run as plain Python.

``if m: m = readout(...)`` makes the second ``m`` a result of the ``if``.
The simulation follows a program one measurement at a time, so it meets a
later ``if m:`` before the first ``m`` has an outcome: that branch waits
for the outcome too. The same holds for the bit a loop that runs out its
budget keeps (whether it has been left) once the loop is written out, which
the simulation does to a loop whose round holds a classical call.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.classical import Link, emulation
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, sync
from cudaq_pulse.quantum_systems import MicrowaveDrive, PhysicalQudit

# 40 virtual units at 2 GHz is 20 ns; with H = amp X / 2 this amplitude
# rotates by pi / 2, so every readout that follows it has both outcomes.
_HALF_PI = math.pi / 40.0
_NS = 20.0

_TARGET = pulse.quantum_system(
    name="branch-results",
    qudits={
        0: PhysicalQudit(
            index=0,
            frequency_hz=5.0e9,
            anharmonicity_hz=-200.0e6,
            t1_us=0.0,
            t2_star_us=0.0,
            drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
        )
    },
)

_HEAD = "def k(q):\n    d = get_drive_line(q)\n    r = get_readout_line(q)\n"
_READ = "readout(r, square(200, 0.05))"
_TURN = f"drive(d, square(40, {_HALF_PI!r}))"
_MARK = "drive(d, square(40, 0.03))"

# Each kernel tests a result that an earlier `if` on a result gave. A
# quarter turn before a readout makes both of its outcomes reachable; the
# small drive at the end shows in the state which arm ran.
KERNELS = {
    "read again in one arm": f"""
    m = {_READ}
    sync(d, r)
    if m:
        {_TURN}
        sync(d, r)
        m = {_READ}
    sync(d, r)
    if m:
        {_MARK}
""",
    "read again in both arms": f"""
    m = {_READ}
    sync(d, r)
    if m:
        {_TURN}
        sync(d, r)
        m = {_READ}
    else:
        {_MARK}
        sync(d, r)
        m = {_READ}
    sync(d, r)
    if not m:
        {_MARK}
""",
    "one of two results picked": f"""
    m = {_READ}
    sync(d, r)
    {_TURN}
    sync(d, r)
    n = {_READ}
    sync(d, r)
    c = n
    if m:
        c = m
    if c:
        {_MARK}
""",
    "read by a loop in an arm": f"""
    m = {_READ}
    sync(d, r)
    {_TURN}
    sync(d, r)
    f = {_READ}
    sync(d, r)
    if f:
        for i in range(2):
            {_TURN}
            sync(d, r)
            m = {_READ}
            sync(d, r)
    sync(d, r)
    if m:
        {_MARK}
""",
    "read again in an arm, every round": f"""
    m = {_READ}
    for i in range(3):
        sync(d, r)
        if m:
            {_TURN}
            sync(d, r)
            m = {_READ}
    sync(d, r)
    if m:
        {_MARK}
""",
    "read again twice": f"""
    m = {_READ}
    sync(d, r)
    if m:
        {_TURN}
        sync(d, r)
        m = {_READ}
    sync(d, r)
    if m:
        {_TURN}
        sync(d, r)
        m = {_READ}
    sync(d, r)
    if not m:
        {_MARK}
""",
    "two loops, the second reads what the first gave in an arm": f"""
    m = {_READ}
    n = {_READ}
    for i in range(2):
        sync(d, r)
        if m:
            {_TURN}
            sync(d, r)
            n = {_READ}
    for j in range(2):
        sync(d, r)
        if n:
            {_TURN}
            sync(d, r)
            m = {_READ}
    sync(d, r)
    if m and not n:
        {_MARK}
""",
    "another result decides whether it is read again, every round": f"""
    m = {_READ}
    sync(d, r)
    {_TURN}
    sync(d, r)
    n = {_READ}
    for i in range(3):
        sync(d, r)
        if n:
            {_TURN}
            sync(d, r)
            m = {_READ}
        sync(d, r)
        if m:
            {_MARK}
        sync(d, r)
        {_TURN}
        sync(d, r)
        n = {_READ}
        sync(d, r)
""",
    "handed to the next round by an arm": f"""
    {_TURN}
    sync(d, r)
    n = {_READ}
    for i in range(3):
        sync(d, r)
        if n:
            {_MARK}
        sync(d, r)
        {_TURN}
        sync(d, r)
        x = {_READ}
        sync(d, r)
        if x:
            {_TURN}
            sync(d, r)
            n = {_READ}
""",
}

_AT_LEVEL_0 = {"read again in one arm", "read by a loop in an arm"}
_PLUS = np.array([1.0, 1.0]) / math.sqrt(2.0)


class _MoreError(Exception):
    """The run needs a result its sequence does not hold yet."""


def _as_python(source: str) -> dict[str, list[tuple[str, float]]]:
    """*source* run as plain Python once for every sequence of readout
    results: by sequence, its drives and readouts in the order they ran."""
    runs: dict[str, list[tuple[str, float]]] = {}
    stack: list[tuple[int, ...]] = [()]
    while stack:
        bits = stack.pop()
        ran: list[tuple[str, float]] = []

        def read(*_, bits=bits, ran=ran):
            at = sum(kind == "readout" for kind, _ in ran)
            if at == len(bits):
                raise _MoreError
            ran.append(("readout", bits[at]))
            return bool(bits[at])

        scope = {
            "get_drive_line": lambda q: "d",
            "get_readout_line": lambda q: "r",
            "readout": read,
            "drive": lambda line, amplitude, ran=ran: ran.append(("drive", amplitude)),
            "square": lambda cycles, amplitude: amplitude,
            "sync": lambda *lines: None,
        }
        exec(_HEAD + source, scope)
        try:
            scope["k"](0)
        except _MoreError:
            stack += [(*bits, 0), (*bits, 1)]
            continue
        runs["".join(map(str, bits))] = ran
    return runs


def _expected(source: str) -> tuple[dict[str, float], np.ndarray]:
    """The probability of each sequence of results and the state they add
    up to, from |+>: a drive turns about X by its amplitude times its
    length, a readout projects."""
    probabilities: dict[str, float] = {}
    total = np.zeros((2, 2), dtype=complex)
    for results, ran in _as_python(source).items():
        rho = np.outer(_PLUS, _PLUS).astype(complex)
        for kind, value in ran:
            if kind == "drive":
                half = value * _NS / 2.0
                turn = np.array(
                    [[math.cos(half), -1j * math.sin(half)], [-1j * math.sin(half), math.cos(half)]]
                )
                rho = turn @ rho @ turn.conj().T
            else:
                projector = np.zeros((2, 2))
                projector[int(value), int(value)] = 1.0
                rho = projector @ rho @ projector
        probabilities[results] = float(rho.trace().real)
        total += rho
    return {k: p for k, p in probabilities.items() if p > 1e-12}, total


def _lowered(source: str, unroll_threshold: int):
    scope = dict(vars(pulse.ops))
    exec(_HEAD + source, scope)
    compiled = pulse.compile(
        pulse.kernel(scope["k"]), quantum_system=_TARGET, unroll_threshold=unroll_threshold
    )
    return compiled.lower(_TARGET.qudits[0])


def _results(levels) -> str:
    return "".join(str(level) for level in levels if level >= 0)


@pytest.mark.parametrize(
    "name",
    [pytest.param(n, marks=pytest.mark.level0) if n in _AT_LEVEL_0 else n for n in KERNELS],
)
def test_a_test_of_a_result_an_earlier_if_gave_reads_what_python_reads(name):
    """Kept as a loop and written out: the branches, the state and every
    seeded shot are those of the source run as Python."""
    source = KERNELS[name]
    probabilities, state = _expected(source)
    assert len(probabilities) > 2
    seen = {}
    for form, threshold in (("kept", 0), ("written out", 10**6)):
        program = _lowered(source, threshold)
        result = pulse.simulate(program, initial_state=_PLUS, levels=2)
        got: Counter[str] = Counter()
        for branch in result.branches:
            got[_results(branch.levels)] += branch.probability
        got = Counter({k: p for k, p in got.items() if p > 1e-12})
        assert got.keys() == probabilities.keys(), form
        for results, probability in probabilities.items():
            assert got[results] == pytest.approx(probability, abs=1e-7), (form, results)
        np.testing.assert_allclose(result.density_matrix, state, atol=1e-7, err_msg=form)
        shots = pulse.simulate(program, initial_state=_PLUS, levels=2, shots_count=64, seed=7)
        rows = [_results(row) for row in np.asarray(shots.records).tolist()]
        assert set(rows) <= probabilities.keys(), form
        seen[form] = (
            sorted((_results(b.levels), round(b.probability, 9)) for b in result.branches),
            rows,
        )
    assert seen["kept"] == seen["written out"]


def test_a_branch_skipped_in_a_round_gives_nothing_an_earlier_round_gave():
    """Along a path that ends in round 0, the branch of round 1 on that
    round's pending result is skipped, and so is the branch on what it
    gives: the walk lists the drive of round 0 only, though round 0's run
    of the first branch gave a 1."""
    program = _lowered(KERNELS["another result decides whether it is read again, every round"], 0)
    module = program._concrete()
    path: list[list[int]] = []
    # m = 0, n = 1, then round 0 reads m again as 1; its n has no outcome.
    for outcome in (0, 1, 1):
        index, iteration = module.next_measurement(path)[:2]
        path.append([index, *iteration, outcome])
    assert tuple(module.next_measurement(path)[1]) == (0,)
    listed = [(index, tuple(iteration)) for index, iteration, *_ in module.drive_frames(path)[0]]
    # The drives in program order: the turn before the loop; in the round
    # the turn of the first branch, the small drive of the second, the turn
    # before the round's last readout, which runs in every round.
    assert listed == [(0, ()), (1, (0,)), (2, (0,)), (3, (0,)), (3, (1,)), (3, (2,))]


def _listed(module, path) -> list[tuple[int, tuple[int, ...]]]:
    """The drives the walk lists along *path*: (drive, round)."""
    return [(index, tuple(iteration)) for index, iteration, *_ in module.drive_frames(path)[0]]


def test_a_carried_result_a_skipped_branch_gave_is_not_the_one_of_the_round_before():
    """Along a path that ends in round 0, the arm that reads ``n`` again
    has no outcome to run on: the ``n`` the loop hands to round 1 waits,
    and the walk does not list round 1's drive on the ``n`` round 0 read."""
    program = _lowered(KERNELS["handed to the next round by an arm"], 0)
    module = program._concrete()
    index, iteration = module.next_measurement([])[:2]
    path = [[index, *iteration, 1]]
    assert tuple(module.next_measurement(path)[1]) == (0,)
    # The turn before the loop; in round 0 the small drive on n = 1 and
    # the turn before x, which runs in every round.
    assert _listed(module, path) == [(0, ()), (1, (0,)), (2, (0,)), (2, (1,)), (2, (2,))]
    # x = 1 and n read again as 0 in round 0: round 1 has no small drive,
    # and its arm on x waits again.
    for outcome in (1, 0):
        index, iteration = module.next_measurement(path)[:2]
        path.append([index, *iteration, outcome])
    assert _listed(module, path) == [
        (0, ()),
        (1, (0,)),
        (2, (0,)),
        (3, (0,)),
        (2, (1,)),
        (2, (2,)),
    ]


# A loop that is left when the program runs, with a classical call in its
# round. The simulation writes such a loop out, round by round.

QS = pulse.quantum_system("transmon_surface17")
Q0 = QS.qudits[0]
CS = pulse.ControlSystem(links={"controller": Link(fixed_ns=4, feedback_ns=8, slots=4)})


@pulse.classical(max_latency_ns=200, link="controller")
def tally(syndrome: pulse.Bits) -> bool:
    return bool(syndrome[0])


@pulse.classical(max_latency_ns=200, link="controller")
def stop(syndrome: pulse.Bits) -> bool:
    return not syndrome[0]


@pulse.kernel(loop_exit="run_out")
def a_call_in_the_round(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    half = d.get_calibration(pulse.gates.X90)
    ro = r.get_calibration(pulse.gates.READOUT)
    for _ in range(tries):
        drive(d, half)
        sync(d, r)
        m = readout(r, ro)
        sync(d, r)
        tally.submit([m])
        if not m:
            break


@pulse.kernel(loop_exit="run_out")
def left_on_an_answer(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    half = d.get_calibration(pulse.gates.X90)
    ro = r.get_calibration(pulse.gates.READOUT)
    for _ in range(tries):
        drive(d, half)
        sync(d, r)
        s = readout(r, ro)
        sync(d, r)
        if stop.submit([s]).result():
            break


def _rounds_in_python(kernel, levels: list[int], tries: int, handler) -> list[tuple[int, ...]]:
    """The requests the kernel's source makes, run as plain Python on the
    levels a shot read, with *handler* answering: one per round the shot
    started. Every level is read, and no more."""
    read = iter(levels)
    requests: list[tuple[int, ...]] = []
    for _ in range(tries):
        level = next(read)
        requests.append((level,))
        answer = handler([level])
        if kernel is a_call_in_the_round:
            if not level:
                break
        elif answer:
            break
    assert next(read, None) is None
    return requests


def _sent(call) -> tuple[int, ...]:
    (syndrome,) = call.inputs
    return tuple(int(bit) for bit in syndrome)


@pytest.mark.parametrize(
    "kernel", [a_call_in_the_round, left_on_an_answer], ids=lambda k: k.__name__
)
@pytest.mark.parametrize("tries", [pytest.param(2, marks=pytest.mark.level0), 5])
def test_a_left_loop_with_a_call_in_its_round_simulates(kernel, tries):
    """Every branch, and every shot, made one call per round it started,
    with that round's result: what the source does run as Python."""
    program = pulse.compile(kernel, control_system=CS).lower(Q0, tries)
    function = tally if kernel is a_call_in_the_round else stop
    handler = function.implementation

    exact = pulse.simulate(program, levels=2)
    assert sum(b.probability for b in exact.branches) == pytest.approx(1.0, abs=1e-9)
    started = Counter()
    for branch in exact.branches:
        levels = [level for level in branch.levels if level >= 0]
        requests = _rounds_in_python(kernel, levels, tries, handler)
        assert [_sent(call) for call in branch.calls] == requests
        # A round that did not start read nothing: its level is -1.
        assert list(branch.levels) == levels + [-1] * (tries - len(levels))
        started[len(requests)] += branch.probability
    # Every number of rounds is reached: the quarter turn before each
    # readout gives both results.
    assert set(started) == set(range(1, tries + 1))
    assert all(p > 0.01 for rounds, p in started.items() if rounds < 4)

    shots = pulse.simulate(program, levels=2, shots_count=200, seed=11)
    by_levels = {tuple(b.levels): b for b in shots.branches}
    rounds = Counter()
    for row in np.asarray(shots.records).tolist():
        levels = [level for level in row if level >= 0]
        requests = _rounds_in_python(kernel, levels, tries, handler)
        assert [_sent(call) for call in by_levels[tuple(row)].calls] == requests
        rounds[len(requests)] += 1
    assert rounds[1] > 50 and rounds[2] > 20


@pytest.mark.parametrize(
    "kernel", [a_call_in_the_round, left_on_an_answer], ids=lambda k: k.__name__
)
@pytest.mark.parametrize("tries", [pytest.param(2, marks=pytest.mark.level0), 5])
def test_a_left_loop_with_a_call_in_its_round_is_emulated(kernel, tries):
    """The handler is called once per round a shot started, with that
    round's result."""
    program = pulse.compile(kernel, control_system=CS).lower(Q0, tries)
    function = tally if kernel is a_call_in_the_round else stop
    body = function.implementation
    received: list[tuple[int, ...]] = []

    def handler(syndrome):
        received.append(tuple(int(bit) for bit in syndrome))
        return body(syndrome)

    run = emulation.emulate(
        program,
        shots_count=60,
        seed=5,
        service_time="none",
        handlers={function.base_name: handler},
    )
    expected: list[tuple[int, ...]] = []
    rounds = Counter()
    for levels, calls in zip(run.outcomes, run.calls, strict=True):
        requests = _rounds_in_python(kernel, list(levels), tries, body)
        assert len(calls) == len(requests)
        expected += requests
        rounds[len(requests)] += 1
    assert received == expected
    assert rounds[1] > 10 and rounds[2] > 5


@pulse.classical(max_latency_ns=200, link="controller")
def seen(syndrome: pulse.Bits) -> bool:
    return bool(syndrome[0])


@pulse.kernel
def a_call_reads_what_an_if_gave(qudit):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    half = d.get_calibration(pulse.gates.X90)
    ro = r.get_calibration(pulse.gates.READOUT)
    drive(d, half)
    sync(d, r)
    m = readout(r, ro)
    sync(d, r)
    if m:
        drive(d, half)
        sync(d, r)
        m = readout(r, ro)
    sync(d, r)
    if seen.submit([m]).result():
        drive(d, half)


def test_a_call_that_reads_what_an_if_gave_is_made_with_that_result():
    """The request holds the second result where the first was 1, and the
    first where it was 0."""
    program = pulse.compile(a_call_reads_what_an_if_gave, control_system=CS).lower(Q0)
    result = pulse.simulate(program, levels=2)
    assert sorted(b.levels for b in result.branches) == [(0, -1), (1, 0), (1, 1)]
    for branch in result.branches:
        (call,) = branch.calls
        assert _sent(call) == (branch.levels[1] if branch.levels[0] else 0,)
    assert sum(b.probability for b in result.branches) == pytest.approx(1.0, abs=1e-9)

    received: list[int] = []

    def handler(syndrome):
        received.append(int(syndrome[0]))
        return bool(syndrome[0])

    run = emulation.emulate(
        program, shots_count=40, seed=3, service_time="none", handlers={"seen": handler}
    )
    assert {tuple(levels) for levels in run.outcomes} == {(0,), (1, 0), (1, 1)}
    assert received == [levels[-1] for levels in run.outcomes]


@pulse.kernel(loop_exit="run_out")
def left_on_a_result(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    half = d.get_calibration(pulse.gates.X90)
    ro = r.get_calibration(pulse.gates.READOUT)
    for _ in range(tries):
        drive(d, half)
        sync(d, r)
        m = readout(r, ro)
        sync(d, r)
        if not m:
            break


def test_a_round_behind_a_pending_result_of_a_left_loop_is_not_listed():
    """Whether the loop has been left is not decided while the round's
    result has no outcome: the walk lists no drive of the next round, and
    lists it once the result is 1."""
    program = pulse.compile(left_on_a_result, control_system=CS).lower(Q0, 4)
    module = program._concrete()
    assert tuple(module.next_measurement([])[1]) == (0,)
    assert _listed(module, []) == [(0, (0,))]
    assert _listed(module, [[0, 0, 1]]) == [(0, (0,)), (0, (1,))]
    assert tuple(module.next_measurement([[0, 0, 1]])[1]) == (1,)
    assert _listed(module, [[0, 0, 0]]) == [(0, (0,))]
    assert module.next_measurement([[0, 0, 0]]) is None


@pulse.classical(max_latency_ns=200, link="controller")
def weight(syndrome: pulse.Bits) -> float:
    return 0.3 + 0.4 * syndrome[0]


@pulse.classical(max_latency_ns=200, link="controller")
def over(x: float) -> bool:
    return x > 0.4


@pulse.kernel
def an_answer_sent_on(qudit):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    half = d.get_calibration(pulse.gates.X90)
    ro = r.get_calibration(pulse.gates.READOUT)
    drive(d, half)
    sync(d, r)
    m = readout(r, ro)
    sync(d, r)
    if m:
        drive(d, half)
        sync(d, r)
        m = readout(r, ro)
    sync(d, r)
    w = weight.submit([m]).result()
    if over.submit(w).result():
        drive(d, half)


def test_a_call_that_takes_the_answer_of_a_call_that_waits_is_made_after_it():
    """The first call takes what the ``if`` gave, the second the first's
    answer: both are made once that result has an outcome, in order, with
    what the source run as Python sends."""
    program = pulse.compile(an_answer_sent_on, control_system=CS).lower(Q0)
    result = pulse.simulate(program, levels=2)
    assert sorted(b.levels for b in result.branches) == [(0, -1), (1, 0), (1, 1)]
    for branch in result.branches:
        last = branch.levels[1] if branch.levels[0] else 0
        first, second = branch.calls
        assert _sent(first) == (last,)
        assert second.inputs == (pytest.approx(weight.implementation([last])),)
    assert sum(b.probability for b in result.branches) == pytest.approx(1.0, abs=1e-9)

    received: list[tuple[str, float]] = []

    def weigh(syndrome):
        received.append(("weight", int(syndrome[0])))
        return weight.implementation(syndrome)

    def decide(x):
        received.append(("over", round(float(x), 9)))
        return over.implementation(x)

    run = emulation.emulate(
        program,
        shots_count=40,
        seed=3,
        service_time="none",
        handlers={"weight": weigh, "over": decide},
    )
    assert {tuple(levels) for levels in run.outcomes} == {(0,), (1, 0), (1, 1)}
    expected: list[tuple[str, float]] = []
    for levels in run.outcomes:
        expected += [("weight", levels[-1]), ("over", round(0.3 + 0.4 * levels[-1], 9))]
    assert received == expected


@pulse.classical(max_latency_ns=200, link="controller")
def count(syndrome: pulse.Bits) -> int:
    return int(syndrome[0])


@pulse.kernel
def a_division_by_an_answer(qudit):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    half = d.get_calibration(pulse.gates.X90)
    ro = r.get_calibration(pulse.gates.READOUT)
    drive(d, half)
    sync(d, r)
    m = readout(r, ro)
    sync(d, r)
    a = count.submit([m]).result()
    b = count.submit([m]).result()
    if a // b > 0:
        drive(d, half)


def test_a_condition_that_divides_by_zero_is_an_execution_error_in_every_run():
    """Where the result is 0 both answers are 0 and the condition divides
    by zero (Python raises there too): ``simulate``, which meets the
    division while it lowers the program along a path, and ``emulate``
    raise the library's error and name the operation. A shot that reads 1
    is emulated."""
    program = pulse.compile(a_division_by_an_answer, control_system=CS).lower(Q0)
    with pytest.raises(pulse.ExecutionError, match="cannot evaluate this branch condition") as e:
        pulse.simulate(program, levels=2)
    assert isinstance(e.value, RuntimeError)
    assert "pulse-to-qop" not in str(e.value)
    with pytest.raises(pulse.ExecutionError, match="`arith.floordivsi` divides by zero"):
        emulation.emulate(program, shots_count=8, seed=1, service_time="none")
    run = emulation.emulate(program, shots_count=1, seed=4, service_time="none")
    assert [list(levels) for levels in run.outcomes] == [[1]]


# Functions read from text. `%even` is computed with an operation the
# simulation does not compute (a shift); it is true, so a branch on it
# drives.
_TEXT_HEAD = """
module {
  func.func private @odd(%q: !pulse.qudit) attributes {pulse.schedule_state =
        #pulse.schedule_state<timed>} {
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %n = arith.constant 16 : i64
    %amp = arith.constant 0.5 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %one = arith.constant 1 : i64
    %two = arith.constant 2 : i64
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %yes = arith.constant true
    %no = arith.constant false
    %shifted = arith.shli %one, %one : i64
    %even = arith.cmpi eq, %shifted, %two : i64
"""
_TEXT_DRIVE = """\
      %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 16 : i64, start_cycles = 0 : i64}> :
            !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
"""
_TEXT_TAIL = "    return\n  }\n}\n"
_GIVEN_BY_A_BRANCH = """    %b = scf.if %yes -> (i1) {
      scf.yield %even : i1
    } else {
      scf.yield %no : i1
    }
"""
# By name: the lines after the head, and the line of the branch that tests
# the bit in the whole text.
_NOT_COMPUTED_AND_GIVEN = {
    "tested where it is computed": ("    scf.if %even {\n" + _TEXT_DRIVE + "    }\n", 19),
    "given by a branch that runs": (
        _GIVEN_BY_A_BRANCH + "    scf.if %b {\n" + _TEXT_DRIVE + "    }\n",
        24,
    ),
    "given by a branch that runs, tested negated with a drive in both arms": (
        _GIVEN_BY_A_BRANCH
        + "    %nb = arith.xori %b, %yes : i1\n    scf.if %nb {\n"
        + _TEXT_DRIVE
        + "    } else {\n"
        + _TEXT_DRIVE
        + "    }\n",
        25,
    ),
    "handed on by a second branch": (
        _GIVEN_BY_A_BRANCH
        + "    %c = scf.if %yes -> (i1) {\n      scf.yield %b : i1\n    } else {\n"
        + "      scf.yield %no : i1\n    }\n    scf.if %c {\n"
        + _TEXT_DRIVE
        + "    }\n",
        29,
    ),
    "given by a loop": (
        "    %b = scf.for %i = %c0 to %c3 step %c1 iter_args(%x = %no) -> (i1) {\n"
        "      scf.yield %even : i1\n    }\n    scf.if %b {\n" + _TEXT_DRIVE + "    }\n",
        22,
    ),
}


def _excited(body: str) -> float:
    program = pulse.load(_TEXT_HEAD + body + _TEXT_TAIL, entry="odd", qudits=[Q0])
    return float(pulse.simulate(program, levels=2).density_matrix[1, 1].real)


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(n, marks=pytest.mark.level0) if n == "given by a branch that runs" else n
        for n in _NOT_COMPUTED_AND_GIVEN
    ],
)
def test_a_bit_the_simulation_cannot_compute_stops_it_wherever_it_is_tested(name):
    """A bit the simulation cannot compute is not one that waits for an
    outcome: a branch that tests it, also after a branch or a loop gave
    it, stops the simulation; it is not skipped with its drive."""
    body, line = _NOT_COMPUTED_AND_GIVEN[name]
    with pytest.raises(pulse.ExecutionError, match="cannot evaluate this branch condition") as e:
        _excited(body)
    assert isinstance(e.value, RuntimeError)
    assert f"line {line}, column 5 of the module's text" in str(e.value)


def test_a_bit_the_simulation_cannot_compute_is_named_by_its_operation():
    body, _ = _NOT_COMPUTED_AND_GIVEN["tested where it is computed"]
    with pytest.raises(pulse.ExecutionError, match="reads a result of `arith.shli`"):
        _excited(body)


@pytest.mark.parametrize(
    ("name", "hands_on"),
    [
        ("given by a branch that runs", "scf.if"),
        ("handed on by a second branch", "scf.if"),
        ("given by a loop", "scf.for"),
    ],
)
def test_a_bit_handed_on_is_named_by_what_hands_it_on(name, hands_on):
    """The loop or the branch computes nothing: the message says that it
    hands the bit on."""
    body, _ = _NOT_COMPUTED_AND_GIVEN[name]
    with pytest.raises(pulse.ExecutionError) as e:
        _excited(body)
    said = f"(it reads a bit that `{hands_on}` hands on and the simulation could not compute)"
    assert said in str(e.value)
    assert "reads a result of" not in str(e.value)


def test_a_number_a_branch_gives_is_a_result_the_simulation_does_not_compute():
    """A number (not a bit) that a branch gives is not followed, on any
    path: the branch is the operation the message names."""
    body = (
        "    %v = scf.if %yes -> (i64) {\n      scf.yield %one : i64\n    } else {\n"
        "      scf.yield %two : i64\n    }\n    %is = arith.cmpi eq, %v, %one : i64\n"
        "    scf.if %is {\n" + _TEXT_DRIVE + "    }\n"
    )
    with pytest.raises(pulse.ExecutionError):
        _excited(body)


def test_a_bit_a_loop_carries_into_its_rounds_is_named_by_the_loop():
    """A bit carried into a loop's rounds and tested there: the loop hands
    it on, and the message names the branch inside the loop."""
    body = (
        "    %b = scf.for %i = %c0 to %c3 step %c1 iter_args(%x = %even) -> (i1) {\n"
        "      scf.if %x {\n      }\n"
        "      scf.yield %x : i1\n    }\n"
    )
    with pytest.raises(pulse.ExecutionError, match="cannot evaluate this branch condition") as e:
        _excited(body)
    said = "(it reads a bit that `scf.for` hands on and the simulation could not compute)"
    assert said in str(e.value)
    assert "line 20, column 7 of the module's text" in str(e.value)


@pytest.mark.parametrize(
    ("loop", "said"),
    [
        (
            "    scf.for %i = %c0 to %c3 step %c1 {\n"
            "      %ii = arith.index_cast %i : index to i64\n"
            "      %is = arith.cmpi eq, %ii, %one : i64\n",
            "(it reads the counter of `scf.for`, which the simulation does not compute)",
        ),
        (
            "    %v = scf.for %i = %c0 to %c3 step %c1 iter_args(%x = %one) -> (i64) {\n"
            "      %is = arith.cmpi eq, %x, %one : i64\n",
            "(it reads a number that `scf.for` carries from round to round, which the"
            " simulation does not compute)",
        ),
    ],
    ids=["the counter", "a number carried"],
)
def test_a_number_of_a_loop_is_named_for_what_it_is(loop, said):
    """A test of the loop's counter, or of a number the loop carries from
    round to round, read from text: neither is a result of the loop."""
    yields = "      scf.yield %x : i64\n" if "iter_args" in loop else ""
    body = loop + "      scf.if %is {\n      }\n" + yields + "    }\n"
    with pytest.raises(pulse.ExecutionError, match="cannot evaluate this branch condition") as e:
        _excited(body)
    assert said in str(e.value)
    assert "result of" not in str(e.value)


@pytest.mark.parametrize("division", ["divsi", "remsi"])
def test_a_division_by_a_constant_zero_says_nothing_of_answers(division):
    """No classical call is in the program: the message names the division
    and stops there."""
    body = (
        f"    %none = arith.constant 0 : i64\n    %quotient = arith.{division} %one, %none : i64\n"
        "    %more = arith.cmpi sgt, %quotient, %none : i64\n"
        "    scf.if %more {\n" + _TEXT_DRIVE + "    }\n"
    )
    with pytest.raises(pulse.ExecutionError, match="cannot evaluate this branch condition") as e:
        _excited(body)
    assert f"(`arith.{division}` divides by zero)" in str(e.value)
    assert "answer" not in str(e.value)


def test_a_bit_no_branch_tests_stops_nothing():
    """The same bit given by a branch and tested by none: the program
    simulates, with the drive of a branch on a constant."""
    driven = _excited("    scf.if %yes {\n" + _TEXT_DRIVE + "    }\n")
    idle = _excited("    scf.if %no {\n" + _TEXT_DRIVE + "    }\n")
    assert driven - idle > 0.5
    carried = _excited(_GIVEN_BY_A_BRANCH + "    scf.if %yes {\n" + _TEXT_DRIVE + "    }\n")
    assert carried == pytest.approx(driven, abs=1e-12)


# A readout and the test of its result; a drive that starts where the
# readout ends.
_TEXT_READ = """\
    %r, %rt = pulse.get_readout_line %q : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %n200 = arith.constant 200 : i64
    %small = arith.constant 0.05 : f64
    %rw = pulse.square %n200, %small, %zero : i64, f64, f64 -> !pulse.waveform
    %r1, %rt1, %m = pulse.readout %r, %rw, %rt, iq <{duration_cycles = 200 : i64,
          start_cycles = 0 : i64}> : !pulse.readout_line, !pulse.waveform, !pulse.tone ->
          !pulse.readout_line, !pulse.tone, !pulse.measurement
    %set = pulse.is_set %m : !pulse.measurement -> i1
"""
_TEXT_DRIVE_AFTER = """\
      %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 16 : i64, start_cycles = 200 : i64}> :
            !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
"""
# A branch that runs hands on the test of a result.
_GIVEN_FROM_A_RESULT = (
    _TEXT_READ
    + """\
    %b = scf.if %yes -> (i1) {
      scf.yield %set : i1
    } else {
      scf.yield %no : i1
    }
    scf.if %b {
"""
    + _TEXT_DRIVE_AFTER
    + "    }\n"
)


def test_a_bit_given_from_a_result_without_an_outcome_waits_for_it():
    """The bit is computed once the result has its outcome: it is not one
    the simulation cannot compute. The branch on it runs where the result
    is 1."""
    program = pulse.load(_TEXT_HEAD + _GIVEN_FROM_A_RESULT + _TEXT_TAIL, entry="odd", qudits=[Q0])
    result = pulse.simulate(program, initial_state=_PLUS, levels=2)
    probability = {branch.levels: branch.probability for branch in result.branches}
    assert set(probability) == {(0,), (1,)}
    assert probability[(1,)] == pytest.approx(0.5, abs=0.05)
    # Where the result is 0 nothing is driven and the qudit stays in |0>;
    # where it is 1 the drive takes most of it out of |1>.
    assert float(result.density_matrix[1, 1].real) < 0.5 * probability[(1,)]


def test_a_term_many_terms_share_is_followed_once_where_a_bit_waits():
    """The condition reads a bit that waits and a chain of 28 terms, each
    used twice by the next: the simulation follows each term once (two to
    the 28th paths lead through them)."""
    chain = "    %y0 = arith.xori %yes, %no : i1\n"
    for k in range(28):
        chain += f"    %y{k + 1} = arith.xori %y{k}, %y{k} : i1\n"
    body = (
        _TEXT_READ
        + "    %b = scf.if %set -> (i1) {\n      scf.yield %yes : i1\n    } else {\n"
        + "      scf.yield %no : i1\n    }\n"
        + chain
        + "    %top = arith.ori %y28, %yes : i1\n    %both = arith.andi %top, %b : i1\n"
        + "    scf.if %both {\n"
        + _TEXT_DRIVE_AFTER
        + "    }\n"
    )
    program = pulse.load(_TEXT_HEAD + body + _TEXT_TAIL, entry="odd", qudits=[Q0])
    start = time.perf_counter()
    result = pulse.simulate(program, initial_state=_PLUS, levels=2)
    assert time.perf_counter() - start < 10.0
    assert sorted(branch.levels for branch in result.branches) == [(0,), (1,)]
    # The drive runs where the result is 1, as in the program above.
    assert float(result.density_matrix[1, 1].real) < 0.25


# Modules with classical calls, read from text: the lowered text of a
# kernel, as a function of one qudit, with one edit.


@pulse.classical(max_latency_ns=200, link="controller")
def one_more(syndrome: pulse.Bits) -> int:
    return 1 + int(syndrome[0])


@pulse.kernel
def an_answer_tested(qudit):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    half = d.get_calibration(pulse.gates.X90)
    ro = r.get_calibration(pulse.gates.READOUT)
    drive(d, half)
    sync(d, r)
    m = readout(r, ro)
    sync(d, r)
    a = one_more.submit([m]).result()
    if a > 1:
        drive(d, half)


@pulse.kernel
def a_number_divided_by_an_answer(qudit):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    half = d.get_calibration(pulse.gates.X90)
    ro = r.get_calibration(pulse.gates.READOUT)
    drive(d, half)
    sync(d, r)
    m = readout(r, ro)
    sync(d, r)
    a = count.submit([m]).result()
    if 7 // a > 2:
        drive(d, half)


@pulse.kernel
def an_answer_sent_straight_on(qudit):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    half = d.get_calibration(pulse.gates.X90)
    ro = r.get_calibration(pulse.gates.READOUT)
    drive(d, half)
    sync(d, r)
    m = readout(r, ro)
    sync(d, r)
    w = weight.submit([m]).result()
    if over.submit(w).result():
        drive(d, half)


def _text_of(kernel) -> str:
    """The lowered program as the text of a function of one qudit."""
    text = pulse.compile(kernel, control_system=CS).lower(Q0).mlir()
    alloc = re.search(r"\n +(%\d+) = pulse\.qudit_alloc [^\n]*", text)
    assert alloc is not None
    text = text[: alloc.start()] + text[alloc.end() :]
    text = text.replace("func.func @main()", "func.func private @main(%kq: !pulse.qudit)")
    return re.sub(re.escape(alloc.group(1)) + r"(?=[ ,)])", "%kq", text)


def _read(text: str, functions):
    return pulse.load(
        text,
        entry="main",
        qudits=[Q0],
        control_system=CS,
        classical=functions,
        links={0: "controller"},
    )


def _line_of(text: str, needle: str) -> int:
    return 1 + text[: text.index(needle)].count("\n")


def test_a_program_with_calls_read_back_from_its_text_simulates_as_traced():
    traced = pulse.simulate(pulse.compile(an_answer_tested, control_system=CS).lower(Q0), levels=2)
    read = pulse.simulate(_read(_text_of(an_answer_tested), [one_more]), levels=2)
    assert read.density_matrix == pytest.approx(traced.density_matrix, abs=1e-12)


def _with_the_bit_handed_on(text: str) -> str:
    """*text* with the bit its comparison makes handed on by an ``scf.if``,
    and the branch that tested the bit testing what is handed on."""
    m = re.search(r"\n( +)(%\d+) = arith\.cmpi sgt, (%\d+), (%\S+) : i64\n", text)
    assert m is not None
    pad, bit = m.group(1), m.group(2)
    give = (
        f"{pad}%kyes = arith.constant true\n{pad}%kfalse = arith.constant false\n"
        f"{pad}%kb = scf.if %kyes -> (i1) {{\n{pad}  scf.yield {bit} : i1\n"
        f"{pad}}} else {{\n{pad}  scf.yield %kfalse : i1\n{pad}}}\n"
    )
    text = text[: m.end()] + give + text[m.end() :]
    assert text.count(f"scf.if {bit} ") == 1
    return text.replace(f"scf.if {bit} ", "scf.if %kb ")


def test_a_bit_of_an_answer_that_a_branch_hands_on_waits_for_the_answer():
    """A bit computed from an answer that is not given yet is not one the
    simulation cannot compute: the branch that tests it runs once the
    answer is there."""
    program = _read(_with_the_bit_handed_on(_text_of(an_answer_tested)), [one_more])
    result = pulse.simulate(program, levels=2)
    answers = sorted((b.levels, [c.answer for c in b.calls]) for b in result.branches)
    assert answers == [((0,), [1]), ((1,), [2])]
    same = pulse.simulate(pulse.compile(an_answer_tested, control_system=CS).lower(Q0), levels=2)
    assert result.density_matrix == pytest.approx(same.density_matrix, abs=1e-12)
    run = emulation.emulate(program, shots_count=16, seed=1, service_time="none")
    assert {tuple(levels) for levels in run.outcomes} == {(0,), (1,)}


def _line_of_the_branch(text: str) -> int:
    """The line of *text* of its branch that yields values."""
    branch = re.search(r"\n +(%\d+):\d+ = scf\.if (%\d+) ", text)
    assert branch is not None
    return _line_of(text, branch.group(0).lstrip("\n"))


def test_a_lowering_failure_names_the_place_of_the_branch_in_the_text():
    """``simulate`` meets the division while it lowers the program along a
    path: that error too names the line of the branch in the text."""
    text = _text_of(a_number_divided_by_an_answer)
    line = _line_of_the_branch(text)
    with pytest.raises(pulse.ExecutionError, match="`arith.floordivsi` divides by zero") as e:
        pulse.simulate(_read(text, [count]), levels=2)
    assert f"(the operation at line {line}, column " in str(e.value)


def _with_a_shifted_argument(text: str) -> tuple[str, int]:
    """*text* with the argument of its call of ``over`` made by a shift, and
    the line of that call."""
    m = re.search(r"\n( +)(%\S+), (%\S+) = classical\.submit (%\S+), @over\w*\((%\w+)\)", text)
    assert m is not None
    pad = m.group(1)
    shifted = (
        f"\n{pad}%kq1 = arith.constant 1 : i64\n{pad}%kq2 = arith.shli %kq1, %kq1 : i64"
        f"\n{pad}%kq3 = arith.sitofp %kq2 : i64 to f64"
    )
    call = text[m.start() : m.end()].replace(f"({m.group(5)})", "(%kq3)")
    text = text[: m.start()] + shifted + call + text[m.end() :]
    return text, _line_of(text, call.lstrip("\n"))


def test_a_call_argument_the_simulation_cannot_compute_names_the_place_of_the_call():
    text, line = _with_a_shifted_argument(_text_of(an_answer_sent_straight_on))
    runs = (
        lambda p: pulse.simulate(p, levels=2),
        lambda p: emulation.emulate(p, shots_count=4, seed=1, service_time="none"),
    )
    for run in runs:
        with pytest.raises(pulse.ExecutionError, match="an argument of a classical call is") as e:
            run(_read(text, [weight, over]))
        assert f"(the operation at line {line}, column " in str(e.value)


# A function read from text whose branch tests a number computed with an
# operation the simulation does not compute (a shift).
_NOT_COMPUTED = """
module {
  func.func private @odd(%q: !pulse.qudit) attributes {pulse.schedule_state =
        #pulse.schedule_state<timed>} {
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %n = arith.constant 16 : i64
    %amp = arith.constant 0.5 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %one = arith.constant 1 : i64
    %shifted = arith.shli %one, %one : i64
    %odd = arith.cmpi eq, %shifted, %one : i64
    scf.if %odd {
      %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 16 : i64, start_cycles = 0 : i64}> :
            !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    }
    return
  }
}
"""


def test_a_condition_the_simulation_cannot_compute_is_an_execution_error():
    """An error of the library (a ``RuntimeError`` too), with the place of
    the branch in the text the program was read from."""
    program = pulse.load(_NOT_COMPUTED, entry="odd", qudits=[Q0])
    with pytest.raises(pulse.ExecutionError, match="cannot evaluate this branch condition") as e:
        pulse.simulate(program, levels=2)
    assert isinstance(e.value, RuntimeError)
    assert "line 13, column 5 of the module's text" in str(e.value)
