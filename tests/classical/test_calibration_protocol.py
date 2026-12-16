# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The calibration protocol of examples/21 as programs: its steps simulated
end to end with their estimators on the controller link, and the
controller's limits on the whole chain. benchmarks/classical/
calibration_protocol.py runs the same steps over many more seeds."""

from __future__ import annotations

import dataclasses
import math
import runpy
from pathlib import Path

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse import controller
from cudaq_pulse.classical import calibration as cal
from cudaq_pulse.systems import transmon_surface17

_EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "21_calibration_protocol.py"
if not _EXAMPLE.exists():
    pytest.skip("needs the source tree's examples/", allow_module_level=True)
P = runpy.run_path(str(_EXAMPLE), run_name="calibration_protocol")
PI_AMP, CLOCK = P["nominal_pi_amplitude"], P["clock_ghz"]
amplitude, tracked_t1, TRAIN = P["amplitude"], P["tracked_t1"], P["pulses_per_train"]
# The pulse shape the example's kernels take.
PULSE_TIME, READOUT_TIME, READOUT_AMP = P["pulse_time"], P["readout_time"], P["readout_amplitude"]


@pulse.kernel
def _pi_step(q):
    amplitude(q, PI_AMP, TRAIN, PI_AMP, PULSE_TIME, READOUT_TIME, READOUT_AMP)


@pulse.kernel
def _adaptive_t1(q):
    tracked_t1(
        q,
        PI_AMP,
        3.0,
        450_000.0 * CLOCK,
        0.11,
        0.14,
        PULSE_TIME,
        READOUT_TIME,
        READOUT_AMP,
        1_600_000,
    )


_calibration_chain = P["calibration_chain"]
_decay = P["decay"]


@pulse.kernel
def _decay_then_track(q, t1_guess_cycles: float):
    t1, _ = _decay(q, PI_AMP, t1_guess_cycles, PULSE_TIME, READOUT_TIME, READOUT_AMP)
    tracked_t1(q, PI_AMP, 3.0, 3.0 * t1, 0.03, 0.02, PULSE_TIME, READOUT_TIME, READOUT_AMP)


@pulse.kernel
def _two_chains(q, p, t1_guess_cycles: float):
    _calibration_chain(q, t1_guess_cycles, PULSE_TIME, READOUT_TIME, READOUT_AMP)
    _calibration_chain(p, t1_guess_cycles, PULSE_TIME, READOUT_TIME, READOUT_AMP)


def _device(quantum_system):
    return quantum_system, quantum_system.qudits[0]


@pytest.mark.slow
def test_the_pi_train_corrects_a_drive_amplitude_error():
    target = transmon_surface17()
    dev, q = _device(target)
    lowered = pulse.compile(_pi_step, quantum_system=dev, control_system=P["control_system"]).lower(
        q
    )
    true_system = P["chain_system"](target, amplitude_scale=1.02)
    result = pulse.simulate(
        lowered,
        quantum_system=true_system,
        shots_count=2,
        seed=3,
        branches="sampled",
        readout="model",
    )
    for branch in result.branches:
        corrected, relative_sigma = branch.calls[-1].answer
        # 21 pulses amplify a 2% error to 0.84 rad; 50 shots per point.
        assert corrected == pytest.approx(PI_AMP / 1.02, rel=0.01)
        assert relative_sigma < 0.01


@pytest.mark.slow
def test_adaptive_t1_tracks_the_papers_device_on_the_controller():
    base = transmon_surface17()
    qudit = base.physical_qudits[0]
    device_qudit = qudit.replace(
        frequency_hz=4.13e9,
        anharmonicity_hz=-210e6,
        t1_us=160.0,
        t2_star_us=100.0,
        thermal_population=0.0,
        readout=qudit.readout.replace(confusion=[[0.86, 0.14], [0.11, 0.89]]),
    )
    target = base.replace(qudits={**base.physical_qudits, 0: device_qudit})
    dev, q = _device(target)
    lowered = pulse.compile(
        _adaptive_t1, quantum_system=dev, control_system=P["control_system"]
    ).lower(q)
    shots_count = 32
    result = pulse.simulate(
        lowered, shots_count=shots_count, seed=4, branches="sampled", readout="model"
    )
    estimates = []
    for branch in result.branches:
        assert len(branch.answers("adaptive_t1")) == P["tracker_shots"]
        compiled = {c.compiled_name for c in branch.calls if c.function == "adaptive_t1"}
        assert compiled == {"adaptive_t1__1"}
        shape, rate, _ = branch.calls[-1].answer
        estimates += [rate / shape / CLOCK / 1e3] * round(branch.probability * shots_count)
    # The paper: 159 us, 68% interval [131, 202] us; the benchmark's 400
    # seeds give a median near 151 us at a true 160 us.
    assert 125 < np.median(estimates) < 190


def test_the_binary_search_narrows_on_the_controller():
    target = transmon_surface17()
    dev, q = _device(target)
    lowered = pulse.compile(
        P["binary_search"], quantum_system=dev, control_system=P["control_system"]
    ).lower(q, 15, PULSE_TIME, READOUT_TIME, READOUT_AMP)
    for seed, offset in enumerate((-200e3, 120e3)):
        result = pulse.simulate(
            lowered,
            quantum_system=P["search_system"](target, offset),
            shots_count=1,
            seed=seed,
            branches="sampled",
            readout="model",
        )
        mean, sigma, _, _ = result.branches[0].calls[-1].answer
        assert 330e3 < sigma < 400e3
        assert abs(mean - offset) < 4 * sigma


def _chain():
    target = transmon_surface17()
    dev, q = _device(target)
    return (
        pulse.compile(
            P["calibration_chain"], quantum_system=dev, control_system=P["control_system"]
        ),
        dev,
        q,
    )


def test_the_chain_fits_the_declared_controller():
    compiled, _, q = _chain()
    lowered = compiled.lower(q, 20_000.0 * CLOCK, PULSE_TIME, READOUT_TIME, READOUT_AMP)
    report = lowered.controller_usage
    assert report.violations == () and report.off_board == ()
    rows = [f for c in report.controllers for p in c.processors for f in p.functions]
    assert all(row.cost.runs_on_processor for row in rows)
    by_name = {row.function: row for row in rows}
    assert by_name["adaptive_t1__1"].calls_per_shot == P["tracker_shots"]
    assert sum(link.calls_per_shot for link in report.links) == 7 + P["tracker_shots"]
    assert all(row.slack_ns > 0 for row in rows)


def test_a_slower_controller_rejects_the_chain_at_compile_time():
    _, dev, q = _chain()
    processor = P["processor"]
    slow = dataclasses.replace(processor, cycles_per_op=processor.cycles_per_op.replace(exp=400))
    system = pulse.ControlSystem(
        controllers=[pulse.Controller(processors=[slow])], links=P["control_system"].links
    )
    slow = pulse.compile(P["calibration_chain"], quantum_system=dev, control_system=system)
    with pytest.raises(controller.ControllerLimitError, match="adaptive_t1__1 computes for about"):
        slow.lower(q, 20_000.0 * CLOCK, PULSE_TIME, READOUT_TIME, READOUT_AMP)


def test_two_qudits_calibrate_side_by_side():
    chain, dev, _ = _chain()
    q, p = dev.qudits[:2]
    one = chain.lower(q, 20_000.0 * CLOCK, PULSE_TIME, READOUT_TIME, READOUT_AMP)
    two = pulse.compile(_two_chains, quantum_system=dev, control_system=P["control_system"]).lower(
        q, p, 20_000.0 * CLOCK
    )
    # Each chain waits only on its own answers, so two take about as long as
    # one: only their requests on the shared link go out one after the other.
    alone, side_by_side = (max(e.end for e in low.schedule) for low in (one, two))
    assert alone <= side_by_side < alone * 1.01
    assert two.controller_usage.violations == ()


# ── On a controller of coarser timesteps ────────────────────────────────────

_EXAMPLES = _EXAMPLE.parent
_CALLS = runpy.run_path(str(_EXAMPLES / "19_classical_calls.py"), run_name="classical_calls")
_ADAPTIVE = runpy.run_path(
    str(_EXAMPLES / "20_adaptive_calibration.py"), run_name="adaptive_calibration"
)


def _coarse(system, cycles_per_timestep):
    """*system* with controllers that start and time operations only every
    *cycles_per_timestep* cycles; one such controller when it lists none."""
    controllers = [
        dataclasses.replace(c, cycles_per_timestep=cycles_per_timestep) for c in system.controllers
    ] or [pulse.Controller(cycles_per_timestep=cycles_per_timestep)]
    return dataclasses.replace(system, controllers=controllers)


def _waits_on_the_controller(lowered, branch):
    """The length of each wait a classical answer sets, as the controller
    computes it from the answers of *branch*: it fails the run
    (``ExecutionError``) on a length that is not whole timesteps."""
    program = controller.export(lowered)
    answered = [e["index"] for e in program["events"] if e["kind"] == "answer"]
    answers = {
        index: call.answer if isinstance(call.answer, tuple) else (call.answer,)
        for index, call in zip(answered, branch.calls, strict=True)
    }
    return [
        controller.evaluate_expression(e["length"], answers=answers)
        for e in program["events"]
        if e["kind"] == "wait" and "length" in e
    ]


def _sampled(lowered, quantum_system, seed):
    result = pulse.simulate(
        lowered,
        quantum_system=quantum_system,
        shots_count=1,
        seed=seed,
        branches="sampled",
        readout="model",
    )
    return result.branches[0]


@pytest.mark.parametrize("cycles_per_timestep", [2, 4, 8])
def test_the_example_compiles_for_a_controller_of_coarser_timesteps(cycles_per_timestep):
    dev, q = _device(transmon_surface17())
    system = _coarse(P["control_system"], cycles_per_timestep)
    chain = pulse.compile(P["calibration_chain"], quantum_system=dev, control_system=system).lower(
        q, 20_000.0 * CLOCK, PULSE_TIME, READOUT_TIME, READOUT_AMP
    )
    search = pulse.compile(P["binary_search"], quantum_system=dev, control_system=system).lower(
        q, 15, PULSE_TIME, READOUT_TIME, READOUT_AMP
    )
    # The first wait of the search is a constant: 275.8 cycles, on the line's timesteps.
    first = next(e for e in search.schedule if e.kind == "wait")
    assert first.duration_cycles == (276 if cycles_per_timestep < 8 else 272)
    for lowered in (chain, search):
        timed = [e for e in lowered.schedule if e.kind in ("drive", "readout", "wait")]
        assert timed and all(
            e.start % cycles_per_timestep == 0 and e.duration_cycles % cycles_per_timestep == 0
            for e in timed
        )


@pytest.mark.parametrize("cycles_per_timestep", [1, 4])
def test_the_binary_search_waits_whole_timesteps_of_its_line(cycles_per_timestep):
    target = transmon_surface17()
    dev, q = _device(target)
    lowered = pulse.compile(
        P["binary_search"],
        quantum_system=dev,
        control_system=_coarse(P["control_system"], cycles_per_timestep),
    ).lower(q, 15, PULSE_TIME, READOUT_TIME, READOUT_AMP)
    for seed, offset in enumerate((-200e3, 120e3)):
        branch = _sampled(lowered, P["search_system"](target, offset), seed)
        waits = _waits_on_the_controller(lowered, branch)
        assert len(waits) == 14 and all(wait % cycles_per_timestep == 0 for wait in waits)
        # The estimator rounds the wait itself, so the phase it returns is
        # for the wait played.
        assert waits == [answer[2] for answer in branch.answers("search_step")[:-1]]
        # The waits grow as the posterior narrows, so they are not all one length.
        assert len(set(waits)) > 5


@pytest.mark.slow
def test_the_decay_and_tracker_waits_are_whole_timesteps_of_a_coarser_controller():
    target = transmon_surface17()
    dev, q = _device(target)
    # A T1 guess off the timesteps: the delays are spaced by it, rounded.
    lowered = pulse.compile(
        _decay_then_track, quantum_system=dev, control_system=_coarse(P["control_system"], 4)
    ).lower(q, 20_000.0 * CLOCK + 3.0)
    branch = _sampled(lowered, P["chain_system"](target), 5)
    waits = _waits_on_the_controller(lowered, branch)
    assert len(waits) == 2 * P["shots_per_setting"] + P["tracker_shots"]
    assert all(wait % 4 == 0 for wait in waits)
    assert branch.answers("decay_spacing")[-1] == 40_003.0
    assert waits[:2] == [32 + 40_004, 32 + 3 * 40_004]
    # The tracker's waits follow its estimate: more than a few lengths.
    assert len(set(waits)) > 10


def _played(lowered, results):
    """What a controller does with the answers *results(function, k)* gives
    the k-th call of *function*, in order: ("call", function, operands), the
    operands as the controller computes them (None for a readout), and
    ("wait", cycles) for each wait, of a fixed length or computed."""
    program = controller.export(lowered)
    answers, calls, rows = {}, {}, []
    for event in program["events"]:
        if event["kind"] == "submit":
            operands = [
                None if "readout" in o else controller.evaluate_expression(o, answers=answers)
                for o in event["operands"]
            ]
            rows.append(("call", event["function"].partition("__")[0], operands))
        elif event["kind"] == "answer":
            name = event["function"].partition("__")[0]
            answers[event["index"]] = results(name, calls.get(name, 0))
            calls[name] = calls.get(name, 0) + 1
        elif event["kind"] == "wait":
            length = event.get("length")
            cycles = (
                event["duration_cycles"]
                if length is None
                else controller.evaluate_expression(length, answers=answers)
            )
            rows.append(("wait", cycles))
    return rows


def _nearest(cycles, timestep):
    """*cycles* to the nearest whole timestep, ties up."""
    return timestep * math.floor(cycles / timestep + 0.5)


# Answers in ns whose whole ns are, at 2 cycles per ns, a whole 4-cycle
# timestep (the first, fourth and sixth) or 2 cycles past one (the second,
# third and fifth), where nearest, ties up, and round-down differ.
_ANSWERS_NS = [114.3, 113.9, 115.2, 116.6, 3333.3, 250.0]
_NEAREST_4 = [228, 228, 232, 232, 6668, 500]


@pytest.mark.parametrize("cycles_per_timestep", [1, 4])
def test_the_classical_calls_tracker_waits_the_nearest_timestep_and_says_so(cycles_per_timestep):
    dev, q = _device(transmon_surface17())
    system = _coarse(_CALLS["control_system"], cycles_per_timestep)
    lowered = pulse.compile(_CALLS["track_t1"], quantum_system=dev, control_system=system).lower(
        q, 6, 1.0, 5000.0, 5 * pulse.us, 20 * pulse.ns, PI_AMP, readout_duration=200 * pulse.ns
    )
    rows = _played(lowered, lambda name, k: (1.0 + k, 5000.0, _ANSWERS_NS[k]))
    waits = [row[1] for row in rows if row[0] == "wait"]
    # 2 cycles per ns: the first wait, then each answer's whole ns in cycles.
    whole = [2 * int(ns) for ns in _ANSWERS_NS]
    assert waits == [10_000, *(_nearest(c, cycles_per_timestep) for c in whole)]
    if cycles_per_timestep == 4:
        assert waits[1:] == _NEAREST_4
    # Each update is given, in ns, the wait driven before its readout.
    given = [row[2][-1] for row in rows if row[0] == "call"]
    assert given == [cycles / 2 for cycles in waits[:-1]]


@pytest.mark.parametrize("cycles_per_timestep", [1, 4])
def test_the_adaptive_search_waits_the_nearest_timestep_and_says_so(
    cycles_per_timestep, monkeypatch
):
    # A first wait of 53.3 ns: a gap of 33.3 ns between the 20 ns pulses,
    # 66.6 cycles, which is not whole timesteps of either line.
    module = _ADAPTIVE["binary_search"].__wrapped__.__globals__
    monkeypatch.setitem(module, "initial_wait_ns", 53.3)
    dev, q = _device(transmon_surface17())
    system = _coarse(_ADAPTIVE["control_system"], cycles_per_timestep)
    lowered = pulse.compile(
        _ADAPTIVE["binary_search"], quantum_system=dev, control_system=system
    ).lower(q, 6, 20 * pulse.ns, PI_AMP, readout_duration=200 * pulse.ns)
    rows = _played(lowered, lambda name, k: (1e5, 1e6, _ANSWERS_NS[k], 0.25))
    waits = [row[1] for row in rows if row[0] == "wait"]
    whole = [2 * int(ns) for ns in _ANSWERS_NS]
    first = 66 if cycles_per_timestep == 1 else 64  # rounded down
    assert waits == [first, *(_nearest(c, cycles_per_timestep) for c in whole)]
    if cycles_per_timestep == 4:
        assert waits[1:] == _NEAREST_4
    # The estimator is given, in ns, the gap driven before its readout: the
    # first one too.
    given = [row[2][3] for row in rows if row[0] == "call"]
    assert given == [cycles / 2 for cycles in waits[:-1]]


def test_the_adaptive_search_waits_whole_timesteps_over_many_rounds():
    dev, q = _device(transmon_surface17())
    lowered = pulse.compile(
        _ADAPTIVE["binary_search"],
        quantum_system=dev,
        control_system=_coarse(_ADAPTIVE["control_system"], 4),
    ).lower(q, 18, 20 * pulse.ns, PI_AMP, readout_duration=200 * pulse.ns)
    for seed in range(2):
        branch = _sampled(lowered, dev, seed)
        waits = _waits_on_the_controller(lowered, branch)
        assert len(waits) == 18 and all(wait % 4 == 0 for wait in waits)
        # The answers themselves are not whole timesteps: the kernel rounds.
        gaps = [2 * int(answer[2]) for answer in branch.answers("frequency_estimator")]
        assert sum(1 for gap in gaps if gap % 4) > 4


# Waits in cycles that are 1, 2 and 3 cycles past a whole 4-cycle timestep,
# and whole.
_ANSWERS_CYCLES = [1001.3, 1002.7, 1003.0, 1005.9, 1008.2]


@pytest.mark.parametrize("cycles_per_timestep", [1, 4])
def test_the_chains_tracker_waits_the_nearest_timestep_and_says_so(cycles_per_timestep):
    dev, q = _device(transmon_surface17())
    lowered = pulse.compile(
        tracked_t1,
        quantum_system=dev,
        control_system=_coarse(P["control_system"], cycles_per_timestep),
    ).lower(q, PI_AMP, 3.0, 9e5, 0.03, 0.02, PULSE_TIME, READOUT_TIME, READOUT_AMP)

    def results(name, k):
        if name == "first_wait":
            return (_ANSWERS_CYCLES[0],)
        return (3.0 + k, 9e5, _ANSWERS_CYCLES[(k + 1) % len(_ANSWERS_CYCLES)])

    rows = _played(lowered, results)
    waits = [row[1] for row in rows if row[0] == "wait"]
    shots = P["tracker_shots"]
    asked = [int(_ANSWERS_CYCLES[k % len(_ANSWERS_CYCLES)]) for k in range(shots)]
    assert waits == [_nearest(cycles, cycles_per_timestep) for cycles in asked]
    if cycles_per_timestep == 4:
        assert waits[:5] == [1000, 1004, 1004, 1004, 1008]
    # Each update is given the wait driven before its readout.
    given = [row[2][3] for row in rows if row[0] == "call" and row[1] == "adaptive_t1"]
    assert given == waits


@pytest.mark.parametrize("cycles_per_timestep", [1, 4])
def test_the_chains_decay_estimator_is_given_the_spacing_driven(cycles_per_timestep):
    dev, q = _device(transmon_surface17())
    lowered = pulse.compile(
        _decay,
        quantum_system=dev,
        control_system=_coarse(P["control_system"], cycles_per_timestep),
    ).lower(q, PI_AMP, 20_000.0 * CLOCK, PULSE_TIME, READOUT_TIME, READOUT_AMP)
    # A spacing of 40002.9 cycles: 40002 whole, 40004 on 4-cycle timesteps.
    rows = _played(lowered, lambda name, k: (40_002.9,) if name == "decay_spacing" else (1.0, 1.0))
    spacing = 40_002 if cycles_per_timestep == 1 else 40_004
    waits = [row[1] for row in rows if row[0] == "wait"]
    assert waits == [32, 32 + spacing, 32 + 3 * spacing] * P["shots_per_setting"]
    (estimate,) = [row[2] for row in rows if row[0] == "call" and row[1] == "decay_estimator"]
    assert estimate[-2:] == [spacing, 20_000.0 * CLOCK]


@pytest.mark.parametrize("cycles_per_timestep", [1, 4, 8])
def test_the_chains_search_setting_is_the_phase_of_the_wait_on_the_timestep(cycles_per_timestep):
    setting = P["_search_setting"]
    seen = 0
    for sigma in (1e6, 8.3e5, 5.1e5, 3.7e5, 2.2e5, 9.9e4):
        for mean in (0.0, 2.3e5, -6.1e5):
            wait, phase = setting(mean, sigma, cycles_per_timestep)
            asked = cal.binary_search_wait(sigma, 10_000.0) * CLOCK - P["pulse_cycles"]
            assert wait == _nearest(asked, cycles_per_timestep)
            assert phase == cal.binary_search_phase(mean, (wait + P["pulse_cycles"]) / CLOCK)
            seen += phase != cal.binary_search_phase(mean, (asked + P["pulse_cycles"]) / CLOCK)
    # The phase of the wait asked for is another one nearly every time.
    assert seen > 9
    # The kernel passes its line's timestep to the estimator, and waits what
    # the estimator returns.
    dev, q = _device(transmon_surface17())
    lowered = pulse.compile(
        P["binary_search"],
        quantum_system=dev,
        control_system=_coarse(P["control_system"], cycles_per_timestep),
    ).lower(q, 15, PULSE_TIME, READOUT_TIME, READOUT_AMP)
    rows = _played(lowered, lambda name, k: (1e5, 1e6, 400.0 + 8 * k, 0.25))
    waits = [row[1] for row in rows if row[0] == "wait"]
    assert waits == [setting(0.0, 1e6, cycles_per_timestep)[0], *(400 + 8 * k for k in range(14))]
    calls = [row[2] for row in rows if row[0] == "call"]
    assert [operands[-2:] for operands in calls] == [[w, cycles_per_timestep] for w in waits]


@pytest.mark.parametrize("cycles_per_timestep", [1, 4])
def test_the_classical_calls_tracker_runs_on_whole_timesteps(cycles_per_timestep):
    dev, q = _device(transmon_surface17())
    system = _coarse(_CALLS["control_system"], cycles_per_timestep)
    lowered = pulse.compile(_CALLS["track_t1"], quantum_system=dev, control_system=system).lower(
        q, 3, 1.0, 5000.0, 5 * pulse.us, 20 * pulse.ns, PI_AMP, readout_duration=200 * pulse.ns
    )
    seen = set()
    for seed in range(4):
        waits = _waits_on_the_controller(lowered, _sampled(lowered, dev, seed))
        assert len(waits) == 3 and all(wait % cycles_per_timestep == 0 for wait in waits)
        seen.update(waits)
    assert len(seen) > 3
