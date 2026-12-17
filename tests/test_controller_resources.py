# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What classical functions cost a controller, and the limits on it."""

from __future__ import annotations

import math
import re

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import Controller, ControlSystem, Processor, _controller_cost
from cudaq_pulse.classical import Link
from cudaq_pulse.classical import calibration as cal
from cudaq_pulse.controller import ControllerLimitError, OpClass, OpCounts, OpCycles

from tests import _seeds
from tests._handles import Q, ladder_target

_CYCLES = {"div": 8, "sqrt": 8, "exp": 12, "log": 12, "trig": 12}
_ALONE = Processor()
N = 4
_SCALE = 2.0


@pulse.classical(max_latency_ns=100)
def _arithmetic(x: float, y: float, z: float) -> float:
    return x * y + z / y - math.sqrt(x)


@pulse.classical(max_latency_ns=100)
def _by_constants(x: float, y: float) -> float:
    return x / _SCALE + y / (2.0 * math.pi * 1e-9) + x / y


@pulse.classical(max_latency_ns=100)
def _looped(values: list[float]) -> float:
    total = 0.0
    for i in range(N):
        total += values[i] * _SCALE
    return total


@pulse.classical(max_latency_ns=100)
def _branched(x: float) -> float:
    if x > 0:
        y = math.exp(x) * 2.0
    else:
        y = x
    return y


def _square(x):
    return x * x


@pulse.classical(max_latency_ns=100)
def _with_helper(x: float) -> float:
    return _square(x) + _square(x + 1.0)


@pulse.classical(max_latency_ns=100)
def _counted(bits: pulse.Length[pulse.Bits, 50]) -> float:
    return cal.count_ones(bits[0:50]) / 50.0


def test_operations_are_counted_by_class():
    cost = _ALONE.usage(_arithmetic).cost
    assert cost.ops == OpCounts(add=2, div=1, mul=1, sqrt=1)
    assert cost.runs_on_processor and cost.size == cost.total == 5


def test_constants_fold_and_dividing_by_a_constant_is_a_multiply():
    cost = _ALONE.usage(_by_constants).cost
    # 2 pi 1e-9 folds; dividing by it or by _SCALE multiplies by a reciprocal.
    assert cost.ops == OpCounts(add=2, mul=2, div=1)


def test_a_loop_multiplies_its_body_by_its_trip_count():
    cost = _ALONE.usage(_looped.specialize(values=N)).cost
    # Per trip: a load and a multiply, the accumulation, the counter and
    # the branch back.
    assert cost.ops["mul"] == N and cost.ops["load"] == N
    assert cost.ops["branch"] == N and cost.ops["add"] == 2 * N
    assert cost.loop_count == 1 and cost.runs_on_processor


@pulse.classical(max_latency_ns=100)
def _sliced(bits: pulse.Length[pulse.Bits, 8]) -> float:
    total = 0.0
    for b in bits[:-1]:
        total += b
    for b in bits[-2:]:
        total += b
    for b in bits[::2]:
        total += b
    for _ in range(len(bits[5::-2])):
        total += 1.0
    return total


def test_a_loop_over_a_slice_takes_its_length_as_python_does():
    cost = _ALONE.usage(_sliced).cost
    # bits[:-1], bits[-2:] and bits[::2] load 7, 2 and 4 bits; bits[5::-2]
    # is 3 long. Each trip adds once and counts once.
    assert cost.ops["load"] == 7 + 2 + 4
    assert cost.ops["branch"] == 7 + 2 + 4 + 3
    assert cost.ops["add"] == 2 * (7 + 2 + 4 + 3)


@pulse.classical(max_latency_ns=100)
def _chosen_in_a_branch(x: float) -> float:
    k = 8
    if x > 0:
        k = 2
    total = 0.0
    for _ in range(k):
        total += x
    return total


@pulse.classical(max_latency_ns=100)
def _grown_in_a_loop(x: float) -> float:
    k = 2
    for _ in range(3):
        k = k + 2
    total = 0.0
    for _ in range(k):
        total += x
    return total


@pulse.classical(max_latency_ns=100)
def _same_in_both_arms(x: float) -> float:
    k = 4
    if x > 0:
        k = 4
    total = 0.0
    for _ in range(k):
        total += x
    return total


@pulse.classical(max_latency_ns=100)
def _first_bound_in_the_arms(x: float) -> float:
    if x > 0:
        k = 2
    else:
        k = 8
    total = 0.0
    for _ in range(k):
        total += x
    return total


@pulse.classical(max_latency_ns=100)
def _first_bound_in_the_else_arm(x: float) -> float:
    total = 0.0
    if x > 0:
        total = 1.0
    else:
        k = 3
        total = 2.0
    if x <= 0:
        for _ in range(k):
            total += x
    return total


@pulse.classical(max_latency_ns=100)
def _first_bound_alike_in_the_arms(x: float) -> float:
    if x > 0:
        k = 4
    else:
        k = 4
    total = 0.0
    for _ in range(k):
        total += x
    return total


@pytest.mark.parametrize(
    "fn",
    [
        _chosen_in_a_branch,
        _grown_in_a_loop,
        _first_bound_in_the_arms,
        _first_bound_in_the_else_arm,
    ],
)
def test_a_loop_bound_rebound_on_one_path_is_not_known(fn):
    cost = _ALONE.usage(fn).cost
    assert not cost.runs_on_processor
    assert any("trip count is not known" in v for v in cost.violations)


@pytest.mark.parametrize("fn", [_same_in_both_arms, _first_bound_alike_in_the_arms])
def test_a_loop_bound_both_arms_leave_alike_is_known(fn):
    cost = _ALONE.usage(fn).cost
    assert cost.runs_on_processor and cost.iteration_count == 4


def test_a_branch_costs_its_longer_arm_and_holds_both():
    cost = _ALONE.usage(_branched).cost
    assert cost.ops == OpCounts(branch=1, compare=1, exp=1, mul=1)
    assert cost.size == cost.total


def test_helpers_are_inlined():
    cost = _ALONE.usage(_with_helper).cost
    assert cost.ops["mul"] == 2 and cost.ops["add"] == 2
    assert any(h.endswith("_square") for h in cost.helpers)


def test_counting_measurement_bits_is_by_word():
    cost = _ALONE.usage(_counted).cost
    assert cost.ops["popcount"] == 2 and cost.runs_on_processor


def test_a_function_of_call_lengths_is_analyzed_per_version():
    @pulse.classical(max_latency_ns=100)
    def flip(outcomes: pulse.Bits) -> pulse.Bits:
        return [1 - b for b in outcomes]

    message = (
        "flip's list lengths come from its calls (outcomes), so it has no single cost; ask for"
        " one version's, e.g. processor.usage(flip.specialize(outcomes=3))"
    )
    with pytest.raises(TypeError, match=re.escape(message)):
        _ALONE.usage(flip)
    assert _ALONE.usage(flip.specialize(outcomes=3)).function == "flip__3"
    assert _ALONE.usage(_counted).function == "_counted"


def _bad(source_kind):
    if source_kind == "while":

        @pulse.classical(max_latency_ns=10)
        def f(bits: pulse.Bits) -> pulse.Bits:
            i = 0
            while i < 4:
                i += 1
            return (i > 2,)

    elif source_kind == "list":

        @pulse.classical(max_latency_ns=10)
        def f(bits: pulse.Bits) -> float:
            kept = [bits[0], bits[1]]
            return kept[0]

    elif source_kind == "comprehension":

        @pulse.classical(max_latency_ns=10)
        def f(bits: pulse.Bits) -> float:
            return max([b for b in bits])

    elif source_kind == "raise":

        @pulse.classical(max_latency_ns=10)
        def f(x: float) -> float:
            if x < 0:
                raise ValueError("negative")
            return x

    elif source_kind == "unknown call":

        @pulse.classical(max_latency_ns=10)
        def f(bits: pulse.Bits) -> float:
            return sum(bits)

    elif source_kind == "unbounded loop":

        @pulse.classical(max_latency_ns=10)
        def f(x: float) -> float:
            total = 0.0
            for _ in range(int(x)):
                total += 1.0
            return total

    else:

        def recurse(x):
            return x if x < 1 else recurse(x / 2)

        @pulse.classical(max_latency_ns=10)
        def f(x: float) -> float:
            return recurse(x)

    # A function of call lengths is analyzed one version at a time.
    return (
        f.specialize(bits=4)
        if source_kind in ("while", "list", "comprehension", "unknown call")
        else f
    )


@pytest.mark.parametrize(
    ("kind", "message"),
    [
        ("while", "while loop"),
        ("list", "allocation"),
        ("comprehension", "comprehension"),
        ("raise", "exception"),
        ("unknown call", "cannot be followed"),
        ("unbounded loop", "trip count"),
        ("recursion", "recursion"),
    ],
)
def test_what_keeps_a_body_off_a_processor_is_named(kind, message):
    cost = _ALONE.usage(_bad(kind)).cost
    assert not cost.runs_on_processor
    assert any(message in v for v in cost.violations), cost.violations


def test_the_protocol_estimators_run_on_a_processor():
    for helper in (
        cal.adaptive_t1_update,
        cal.adaptive_t1_wait,
        cal.binary_search_update,
        cal.binary_search_wait,
        cal.binary_search_phase,
        cal.decay_time,
        cal.sparse_phase,
        cal.pi_train_amplitude,
        cal.ramsey_detuning,
    ):
        cost = _controller_cost.analyze_callable(helper, {})
        assert cost.runs_on_processor, (helper.__name__, cost.violations)
    # The estimators of the previous release raise on bad input.
    assert not _controller_cost.analyze_callable(cal.t1_update, {}).runs_on_processor


def test_a_processor_reports_a_function_in_cycles_and_at_its_own_clock():
    row = Processor(cycles_per_op=OpCycles(**_CYCLES)).usage(_arithmetic)
    # mul 1 + add 2 at one cycle, div 8, sqrt 8: 19 cycles; no clock, no time.
    assert row.compute_cycles == 19 and row.compute_ns is None and row.slack_ns is None
    assert row.calls_per_shot is None
    assert row.state_bytes == 3 * 8 + 8  # three arguments, one result
    assert row.request_bytes == 24 + 24 and row.answer_bytes == 24 + 8
    timed = Processor(cycles_per_op=OpCycles(**_CYCLES), clock_ghz=0.5).usage(_arithmetic)
    assert timed.compute_ns == pytest.approx(38.0) and timed.slack_ns == pytest.approx(62.0)


def test_unknown_operation_classes_are_rejected():
    with pytest.raises(TypeError, match="fma"):
        OpCycles(fma=1)  # type: ignore[call-arg]
    assert set(OpClass) >= set(_CYCLES)
    a = Processor(cycles_per_op=OpCycles(div=8))
    assert a == Processor(cycles_per_op=OpCycles(div=8)) and hash(a) == hash(
        Processor(cycles_per_op=OpCycles(div=8))
    )
    assert a != Processor(cycles_per_op=OpCycles(div=9))
    assert a.as_dict()["cycles_per_op"] == {"div": 8}


@pulse.classical(max_latency_ns=40, link="controller")
def _update(bit: pulse.Bits, x: float) -> float:
    return math.exp(x) * 0.5 + bit[0]


@pulse.classical(max_latency_ns=40, link="gpu")
def _remote(bit: pulse.Bits, x: float) -> float:
    total = 0.0
    while total < x:
        total += 1.0
    return total + bit[0]


@pulse.kernel
def _rounds(q, n: int):
    d = get_drive_line(q)
    r = get_readout_line(q)
    x = 0.1
    for _ in range(n):
        drive(d, square(40, x))
        sync(d, r)
        m = readout(r, square(200, 0.05))
        x = _update.submit([m], x).result()
        y = _remote.submit([m], x).result()
        sync(d, r)
        drive(d, square(40, y * 0.0))


def _machine(processor=None, **limits):
    links = {"controller": Link(fixed_ns=4, feedback_ns=8), "gpu": Link(fixed_ns=500)}
    if processor is not None:
        controller = Controller(processors=[Processor(**processor)], **limits)
        return pulse.ControlSystem(controllers=[controller], links=links)
    return ControlSystem(controllers=[Controller(**limits)] if limits else [], links=links)


def _lower(machine, n=3):
    return pulse.compile(_rounds, control_system=machine).lower(Q[0], n)


def test_a_function_that_computes_past_its_budget_fails_to_compile():
    # exp at 12 cycles, a multiply, a load and an add, at 4 ns per cycle.
    with pytest.raises(ControllerLimitError, match="_update__1 computes for about 60 ns"):
        _lower(_machine({"cycles_per_op": OpCycles(**_CYCLES), "clock_ghz": 0.25}))
    _lower(_machine({"cycles_per_op": OpCycles(**_CYCLES), "clock_ghz": 1.0}))


def test_only_functions_on_a_processor_are_checked():
    # _remote's while loop runs on the GPU link: reported, not checked.
    lowered = _lower(_machine({"fixed_cost_only": True}))
    report = lowered.controller_usage
    assert report.off_board == ("_remote__1",)
    remote = next(fn for fn in lowered.classical if fn.name == "_remote__1")
    assert not _ALONE.usage(remote).cost.runs_on_processor
    assert report.violations == ()
    with pytest.raises(ControllerLimitError, match="_remote__1 is not fixed-cost"):
        _lower(_machine({"fixed_cost_only": True, "links": ("controller", "gpu")}))


def test_per_shot_limits_count_calls_and_bytes():
    report = _lower(_machine(), n=5).controller_usage
    assert sum(link.calls_per_shot for link in report.links) == 10
    controller_link = next(link for link in report.links if link.link == "controller")
    per_call = 24 + 9 + 24 + 8  # _update's request and answer
    assert controller_link.calls_per_shot == 5
    assert controller_link.bytes_per_shot == 5 * per_call
    with pytest.raises(ControllerLimitError, match="makes 5 calls to it; it takes 4"):
        _lower(_machine({"max_calls_per_shot": 4}), n=5)
    with pytest.raises(ControllerLimitError, match=f"take {5 * per_call} bytes"):
        _lower(_machine({"max_bytes_per_shot": 5 * per_call - 1}), n=5)
    with pytest.raises(ControllerLimitError, match="bytes of state"):
        _lower(_machine({"max_state_bytes_per_function": 16}))
    with pytest.raises(ControllerLimitError, match="holds 4 operations"):
        _lower(_machine({"max_ops_per_function": 3}))


def test_the_report_is_a_table_of_functions_and_links():
    report = _lower(
        _machine({"cycles_per_op": OpCycles(**_CYCLES), "clock_ghz": 1.0})
    ).controller_usage
    text = str(report)
    assert "_update" in text and "_remote" in text and "controller" in text
    assert "Links, per shot" in text
    controller_link = next(u for u in report.links if u.link == "controller")
    assert controller_link.calls_per_shot == 3
    assert 1 <= controller_link.peak_slots_used <= controller_link.slots
    (update,) = report.controllers[0].processors[0].functions
    # exp 12, a multiply, a load and an add, at 1 ns per cycle.
    assert update.function == "_update__1" and update.compute_ns == pytest.approx(15.0)


def test_without_compute_limits_bodies_are_not_read(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("a body was read")

    monkeypatch.setattr(_controller_cost, "analyze_callable", fail)
    _lower(_machine(max_pulses=10_000))
    _lower(_machine())


@pulse.classical(max_latency_ns=50, link="service")
def _decide(outcome: pulse.Bits) -> bool:
    return bool(outcome[0])


@pulse.kernel
def _answers_taken_late(a, b, c, second: int, third: int, hold: int):
    lines = [(get_drive_line(q), get_readout_line(q)) for q in (a, b, c)]
    wait(lines[1][1], second)
    wait(lines[2][1], third)
    answers = [_decide.submit([readout(r, square(40, 0.05))]) for _, r in lines]
    sync(*[line for pair in lines for line in pair])
    wait(lines[0][0], hold)
    for (d, _), answer in zip(lines, answers, strict=True):
        if answer.result():
            drive(d, square(40, 0.2))


def _late(slots, policy, second=400, third=800, hold=2000):
    machine = ControlSystem(
        controllers=[Controller()], links={"service": Link(fixed_ns=4, slots=slots)}
    )
    return pulse.compile(_answers_taken_late, control_system=machine, schedule=policy).lower(
        Q[0], Q[1], Q[2], second, third, hold
    )


_POLICIES = ("asap", "alap", "rcp", "alap_rcp")


@pytest.mark.level0
@pytest.mark.parametrize("policy", _POLICIES)
def test_a_link_slot_is_counted_until_its_answer_is_due(policy):
    # Three requests one after the other on a link of one slot; under the
    # late schedules each answer is taken long after it is due.
    lowered = _late(1, policy)
    calls = lowered.classical_report()
    assert [(call.submit_cycles, call.due_cycles) for call in calls] == [
        (40, 148),
        (440, 548),
        (840, 948),
    ]
    late = policy.startswith("alap")
    assert all((call.taken_cycles > call.due_cycles) == late for call in calls)
    report = lowered.controller_usage
    (link,) = report.links
    assert (link.link, link.calls_per_shot) == ("service", 3)
    assert (link.peak_slots_used, link.slots) == (1, 1)
    assert report.within_limits and report.violations == ()
    assert str(report).splitlines()[0] == "Controller usage: within limits"


def _in_flight(calls):
    """The most requests between their submission and the cycle their
    answer is due, counted cycle by cycle."""
    last = max(call.due_cycles for call in calls)
    return max(
        sum(call.submit_cycles <= cycle < call.due_cycles for call in calls)
        for cycle in range(last + 1)
    )


@pytest.mark.pairwise
@pytest.mark.parametrize("policy", _POLICIES)
@pytest.mark.parametrize("slots", [1, 2, 3])
@pytest.mark.parametrize(
    "second, third", [(0, 0), (0, 400), (40, 80), (100, 100), (104, 216), (400, 800)]
)
def test_the_link_rows_of_a_program_that_compiles_are_within_its_slots(
    policy, slots, second, third
):
    # The schedule holds a request back until a slot is free, so no program
    # that compiles holds more requests than its link has slots.
    lowered = _late(slots, policy, second, third, hold=600)
    report = lowered.controller_usage
    (link,) = report.links
    assert link.peak_slots_used == _in_flight(lowered.classical_report()) <= slots
    assert report.within_limits


_REQUEST_SEEDS = list(range(20))


@pytest.mark.level2
@pytest.mark.parametrize("seed", _REQUEST_SEEDS)
def test_generated_requests_never_report_more_than_their_slots(seed):
    import random

    rng = random.Random(seed)
    for policy in _POLICIES:
        slots = rng.randint(1, 3)
        second, third = rng.randrange(0, 300, 4), rng.randrange(0, 600, 4)
        lowered = _late(slots, policy, second, third, hold=rng.choice([0, 200, 1000]))
        report = lowered.controller_usage
        (link,) = report.links
        assert link.peak_slots_used == _in_flight(lowered.classical_report()) <= slots, (
            policy,
            slots,
            second,
            third,
        )
        assert report.within_limits


@pytest.mark.level3
def test_generated_requests_never_report_more_than_their_slots_at_every_seed():
    _seeds.every_seed(
        test_generated_requests_never_report_more_than_their_slots,
        range(40),
        keep="_REQUEST_SEEDS",
    )


@pytest.mark.level0
@pytest.mark.parametrize("policy", _POLICIES)
def test_a_request_submitted_the_cycle_before_another_is_due_holds_a_second_slot(policy):
    # The second request is submitted on cycle 147, the last cycle before the
    # first answer is due: both hold a slot on that cycle, under every
    # schedule. A slot is held for at least one cycle too, but that bound
    # never decides the count: a request holds its link for at least one
    # cycle, so no answer is due on the cycle of its submission.
    lowered = _late(2, policy, 107, 800, hold=600)
    calls = lowered.classical_report()
    assert [(call.submit_cycles, call.due_cycles) for call in calls[:2]] == [
        (40, 148),
        (147, 255),
    ]
    (link,) = lowered.controller_usage.links
    assert (link.peak_slots_used, link.slots) == (2, 2)


@pulse.classical(max_latency_ns=50, link="service", latency_mode="blocking")
def _decide_blocking(outcome: pulse.Bits) -> bool:
    return bool(outcome[0])


@pulse.kernel
def _blocking_wait_first(a, b):
    ra, rb, da, db = get_readout_line(a), get_readout_line(b), get_drive_line(a), get_drive_line(b)
    first = _decide.submit([readout(ra, square(40, 0.05))])
    wait(rb, 400)
    second = readout(rb, square(40, 0.05))
    sync(ra, da, rb, db)
    if _decide_blocking.submit([second]).result():
        drive(db, square(40, 0.2))
    if first.result():
        drive(da, square(40, 0.2))


def _two_controllers(**processor):
    return ladder_target(
        4,
        control_system=ControlSystem(
            controllers=[
                Controller(drive_lines=[0, 1], readout_lines=[0, 1], **processor),
                Controller(drive_lines=[2, 3], readout_lines=[2, 3]),
            ],
            links={"service": Link(fixed_ns=4, slots=1)},
        ),
    )


@pytest.mark.level0
@pytest.mark.parametrize("policy", _POLICIES)
def test_a_processor_of_the_link_compiles_a_request_submitted_once_the_other_is_due(policy):
    # On two controllers with a processor, compiling checks the link rows.
    # The blocking wait on the second line comes before the first answer's
    # use, so every schedule takes that answer at cycle 548, when the second
    # request is due; the second request is submitted at cycle 440, after the
    # first is due, and the one slot holds one request at a time (counted
    # until each answer is taken, both would hold it from cycle 440).
    target = _two_controllers(processors=[Processor(links=["service"], max_concurrent_calls=2)])
    lowered = pulse.compile(_blocking_wait_first, quantum_system=target, schedule=policy).lower(
        target.qudits[0], target.qudits[1]
    )
    assert lowered.options.schedule == policy
    calls = [(c.submit_cycles, c.due_cycles, c.taken_cycles) for c in lowered.classical_report()]
    assert calls == [(40, 148, 548), (440, 548, 548)]
    report = lowered.controller_usage
    (link,) = report.links
    assert (link.peak_slots_used, link.slots) == (1, 1)
    assert report.within_limits


@pytest.mark.level0
@pytest.mark.parametrize("policy", _POLICIES)
def test_compiling_for_one_controller_that_drives_every_line_does_not_read_the_link_rows(
    policy, monkeypatch
):
    # One controller that drives and reads every line, with a processor of
    # the link, is checked as that controller with its processors: compiling
    # reads no link row. On two controllers it reads them.
    real = _controller_cost._link_usage
    read = []

    def counted(*args):
        read.append(args)
        return real(*args)

    monkeypatch.setattr(_controller_cost, "_link_usage", counted)
    processor = Processor(links=["service"], max_concurrent_calls=3)
    machine = ControlSystem(
        controllers=[Controller(processors=[processor])],
        links={"service": Link(fixed_ns=4, slots=1)},
    )
    lowered = pulse.compile(_answers_taken_late, control_system=machine, schedule=policy).lower(
        Q[0], Q[1], Q[2], 400, 800, 2000
    )
    assert read == []
    (link,) = lowered.controller_usage.links
    assert (link.peak_slots_used, link.slots) == (1, 1)
    read.clear()
    target = _two_controllers(processors=[Processor(links=["service"], max_concurrent_calls=2)])
    pulse.compile(_blocking_wait_first, quantum_system=target, schedule=policy).lower(
        target.qudits[0], target.qudits[1]
    )
    assert read
