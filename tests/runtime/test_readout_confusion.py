# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A readout's assignment error as a confusion matrix of any shape, in
simulation: what each shot reports and what was true, that a measured ``if``
follows the reported level, a matrix given for one simulation, an
expectation under a readout model, and system files written before the
matrix. Branch probabilities are checked against sums over the matrices'
entries."""

from __future__ import annotations

import itertools
import json
import math

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.ops import expectation
from cudaq_pulse.quantum_systems import DispersiveReadout, PhysicalQudit

PI_AMP = math.pi / 20  # square(40, PI_AMP) is a pi pulse at 2 GHz


def _system(confusion=None, count=1):
    readout = DispersiveReadout(confusion=confusion)
    return pulse.quantum_system(
        name="confusion",
        qudits={
            i: PhysicalQudit(
                index=i,
                frequency_hz=5e9 + 1e8 * i,
                anharmonicity_hz=-2e8,
                t1_us=0.0,
                t2_star_us=0.0,
                readout=readout,
            )
            for i in range(count)
        },
    )


@pulse.kernel
def flip_on_report(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    first = readout(r, square(1000, 0.05))
    sync(d, r)
    if first:
        drive(d, square(40, PI_AMP))
    sync(d, r)
    second = readout(r, square(1000, 0.05))
    return first, second


@pulse.kernel
def measure(q):
    r = get_readout_line(q)
    readout(r, square(1000, 0.05))


def _by_levels(result):
    total: dict = {}
    for branch in result.branches:
        total[branch.outcomes] = total.get(branch.outcomes, 0.0) + branch.probability
    return total


def _expected_flip(m):
    """P(first, second reported) of flip_on_report from |0> under the 2 x 2
    matrix *m*: a reported 1 flips the qubit, whatever it was."""
    out = {}
    for first in (0, 1):
        p_first = m[0][first]
        true_after = 1 if first else 0
        for second in (0, 1):
            out[(first, second)] = p_first * m[true_after][second]
    return out


M = [[0.9, 0.1], [0.2, 0.8]]


@pytest.mark.level0
def test_a_measured_if_follows_the_reported_level_and_shots_keep_the_true_one():
    qs = _system(M)
    low = pulse.compile(flip_on_report, quantum_system=qs).lower(qs.qudits[0])
    exact = _by_levels(pulse.simulate(low, readout="model", levels=2))
    for levels, p in _expected_flip(M).items():
        assert exact[levels] == pytest.approx(p, abs=1e-9), levels
    # Ideal readout reports what is true: no flip, both 0.
    assert _by_levels(pulse.simulate(low, levels=2)) == pytest.approx({(0, 0): 1.0})
    # Shots report through the matrix and keep the true levels.
    run = pulse.simulate(low, readout="model", levels=2, shots_count=4000, seed=11)
    again = pulse.simulate(low, readout="model", levels=2, shots_count=4000, seed=11)
    assert np.array_equal(run.records, again.records)
    assert np.array_equal(run.true_records, again.true_records)
    assert run.records.shape == run.true_records.shape == (4000, 2)
    # The first readout is of |0>: true 0 in every shot, reported 1 at 0.1.
    assert set(run.true_records[:, 0].tolist()) == {0}
    assert run.records[:, 0].mean() == pytest.approx(0.1, abs=5 * math.sqrt(0.09 / 4000))
    # The second is true 1 exactly where the first was reported 1.
    assert np.array_equal(run.true_records[:, 1], run.records[:, 0])
    first, second = run.returned
    assert np.array_equal(first, run.records[:, 0]) and np.array_equal(second, run.records[:, 1])
    # Without a model, the true levels are the records.
    ideal = pulse.simulate(low, levels=2, shots_count=10, seed=1)
    assert ideal.true_records is ideal.records


def test_a_rectangular_matrix_reports_a_third_level_as_its_columns_say():
    qs = _system([[0.98, 0.02], [0.1, 0.9], [0.25, 0.75]])
    low = pulse.compile(measure, quantum_system=qs).lower(qs.qudits[0])
    result = pulse.simulate(low, readout="model", levels=3, initial_state=[0, 0, 1])
    assert _by_levels(result) == pytest.approx({(0,): 0.25, (1,): 0.75})
    shots = pulse.simulate(
        low, readout="model", levels=3, initial_state=[0, 0, 1], shots_count=200, seed=3
    )
    assert set(shots.true_records[:, 0].tolist()) == {2}
    assert set(shots.records[:, 0].tolist()) <= {0, 1}
    # A matrix of two rows reports a third level as itself.
    two = _system([[0.98, 0.02], [0.1, 0.9]])
    low = pulse.compile(measure, quantum_system=two).lower(two.qudits[0])
    result = pulse.simulate(low, readout="model", levels=3, initial_state=[0, 0, 1])
    assert _by_levels(result) == pytest.approx({(2,): 1.0})


def test_a_reported_level_past_the_simulated_ones_takes_the_arm_of_a_one():
    # Three outcomes for a qubit simulated at two levels: |0> is reported 2
    # half the time, and the if takes its arm, as it does for any level not 0.
    qs = _system([[0.5, 0.0, 0.5], [0.0, 1.0, 0.0]])
    low = pulse.compile(flip_on_report, quantum_system=qs).lower(qs.qudits[0])
    exact = _by_levels(pulse.simulate(low, readout="model", levels=2))
    assert exact == pytest.approx({(0, 0): 0.25, (0, 2): 0.25, (2, 1): 0.5})


def test_a_matrix_given_to_simulate_replaces_the_quantum_systems():
    qs = _system([[0.5, 0.5], [0.5, 0.5]], count=2)
    q0, q1 = qs.qudits[0], qs.qudits[1]

    @pulse.kernel
    def both(a, b):
        readout(get_readout_line(a), square(1000, 0.05))
        readout(get_readout_line(b), square(1000, 0.05))

    low = pulse.compile(both, quantum_system=qs).lower(q0, q1)
    # By index and by handle; the qudit not named keeps its system's matrix.
    for key in (0, q0, np.int64(0)):
        result = pulse.simulate(low, readout={key: [[1.0, 0.0], [0.0, 1.0]]}, levels=2)
        by_qudit = {m.qudit: i for i, m in enumerate(result.measurements)}
        reported_one = sum(b.probability for b in result.branches if b.outcomes[by_qudit[0]] == 1)
        other = sum(b.probability for b in result.branches if b.outcomes[by_qudit[1]] == 1)
        assert reported_one == pytest.approx(0.0) and other == pytest.approx(0.5)
    # The system's matrix is untouched.
    assert qs.physical_qudits[0].readout.confusion == ((0.5, 0.5), (0.5, 0.5))


@pytest.mark.parametrize(
    ("readout", "error", "match"),
    [
        ({5: [[1.0]]}, pulse.InvalidValueError, r"readout gives a matrix for 5, which is not"),
        ({0: [[0.9, 0.2]]}, pulse.InvalidValueError, r"readout\[0\]: the confusion matrix row 0"),
        ({0: [[1.0, 0.0], [1.0]]}, pulse.InvalidValueError, r"row 1 has 1 entries"),
        ({0: "identity"}, pulse.InvalidTypeError, r"readout\[0\] is a confusion matrix"),
        ({0: []}, pulse.InvalidValueError, r"the confusion matrix has no rows"),
        ("models", pulse.InvalidValueError, r"unknown readout 'models'"),
        ([[1.0, 0.0]], pulse.InvalidTypeError, r"readout is 'ideal', 'model'"),
    ],
)
def test_a_matrix_given_to_simulate_is_checked_by_name(readout, error, match):
    qs = _system()
    low = pulse.compile(measure, quantum_system=qs).lower(qs.qudits[0])
    with pytest.raises(error, match=match):
        pulse.simulate(low, readout=readout, levels=2)


def test_records_count_the_relaxation_in_the_window_once():
    # The state is taken at the readout's end, relaxation in it included;
    # "model_with_decay" adds no second relaxation to what is reported.
    qudit = PhysicalQudit(
        index=0,
        frequency_hz=5e9,
        anharmonicity_hz=-2e8,
        t1_us=1.0,
        t2_star_us=0.0,
        readout=DispersiveReadout(confusion=[[1.0, 0.0], [0.05, 0.95]]),
    )
    qs = pulse.quantum_system(name="decay", qudits={0: qudit})
    low = pulse.compile(measure, quantum_system=qs).lower(qs.qudits[0])
    window = 1000 / qs.clock_ghz
    lost = 1 - math.exp(-window / 1e3)
    expected = {(0,): lost + (1 - lost) * 0.05, (1,): (1 - lost) * 0.95}
    for mode in ("model", "model_with_decay"):
        reported = _by_levels(pulse.simulate(low, initial_state=[0, 1], readout=mode, levels=2))
        assert reported == pytest.approx(expected, abs=1e-6), mode
    # Per shot: the records, through the true levels at the window's end.
    result = pulse.simulate(
        low, initial_state=[0, 1], readout="model_with_decay", levels=2, shots_count=20000, seed=5
    )
    true_zero = float(np.mean(np.asarray(result.true_records)[:, 0] == 0))
    assert true_zero == pytest.approx(lost, abs=4 * math.sqrt(lost * (1 - lost) / 20000))
    reported_zero = float(np.mean(np.asarray(result.records)[:, 0] == 0))
    e = expected[(0,)]
    assert reported_zero == pytest.approx(e, abs=4 * math.sqrt(e * (1 - e) / 20000))


def number(a):
    return a.conj().T @ a


@pulse.kernel
def measured_then_counted(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    drive(d, square(20, PI_AMP))
    sync(d, r)
    first = readout(r, square(1000, 0.05))
    sync(d, r)
    if first:
        drive(d, square(40, PI_AMP))
    return expectation(q, number)


def test_an_expectation_under_a_readout_model_is_that_of_the_true_state():
    qs = _system(M)
    low = pulse.compile(measured_then_counted, quantum_system=qs).lower(qs.qudits[0])
    ideal = pulse.simulate(low, levels=2)
    result = pulse.simulate(low, readout="model", levels=2)
    # A half pi pulse: true 0 and 1 at 1/2 each. A reported 1 flips the
    # qubit: true 0 reported 1 ends in 1, true 1 reported 1 ends in 0.
    for branch in result.branches:
        (value,) = branch.values
        assert value in (pytest.approx(0.0, abs=1e-6), pytest.approx(1.0, abs=1e-6))
    expected = 0.5 * M[0][1] * 1.0 + 0.5 * M[1][0] * 1.0
    assert result.returned == pytest.approx(expected, abs=1e-6)
    assert ideal.returned == pytest.approx(0.0, abs=1e-6)
    shots = pulse.simulate(low, readout="model", levels=2, shots_count=500, seed=4)
    assert shots.true_records.shape == shots.records.shape == (500, 1)
    assert set(np.unique(shots.true_records)) <= {0, 1}


def test_postselection_keeps_the_true_levels_of_the_shots_it_keeps():
    qs = _system(M)
    low = pulse.compile(flip_on_report, quantum_system=qs).lower(qs.qudits[0])
    run = pulse.simulate(low, readout="model", levels=2, shots_count=2000, seed=5)
    kept = run.postselect(lambda b: b.outcomes[0] == 1)
    assert kept.records is not None and len(kept.records) == len(kept.true_records)
    assert set(kept.records[:, 0].tolist()) == {1}
    assert np.array_equal(kept.true_records[:, 1], np.ones(len(kept.records), dtype=np.int64))


def test_a_system_file_of_two_assignment_errors_reads_as_their_matrix(tmp_path):
    qs = _system([[0.98, 0.02], [0.03, 0.97]])
    data = qs.as_dict()
    [qudit] = data["qudits"]
    assert qudit["readout"]["confusion"] == [[0.98, 0.02], [0.03, 0.97]]
    assert pulse.QuantumSystem.from_dict(data) == qs
    # Written before the matrix: two errors, read as the same matrix.
    del qudit["readout"]["confusion"]
    qudit["readout"].update(error_1to0=0.03, error_0to1=0.02)
    path = tmp_path / "older.json"
    path.write_text(json.dumps(data))
    older = pulse.QuantumSystem.load(path)
    assert older.physical_qudits[0].readout.confusion == ((0.98, 0.02), (0.03, 0.97))
    # Each row's other entry is the complement as written: 0.93 for 0.07,
    # so the file is the system typed by hand, equal and of one fingerprint.
    qudit["readout"].update(error_1to0=0.07, error_0to1=0.0)
    path.write_text(json.dumps(data))
    older = pulse.QuantumSystem.load(path)
    typed = _system([[1, 0], [0.07, 0.93]])
    assert older.physical_qudits[0].readout == typed.physical_qudits[0].readout
    assert older.fingerprint == typed.fingerprint
    # Zero errors are no matrix; both forms at once are refused.
    qudit["readout"].update(error_1to0=0.0, error_0to1=0.0)
    assert pulse.QuantumSystem.from_dict(data).physical_qudits[0].readout.confusion is None
    qudit["readout"]["confusion"] = [[1.0, 0.0], [0.0, 1.0]]
    with pytest.raises(pulse.PulseError, match="confusion: is given with error_1to0"):
        pulse.QuantumSystem.from_dict(data)


@pytest.mark.level2
@pytest.mark.parametrize("seed", range(12))
def test_branches_and_shots_match_the_matrix_sums_for_random_matrices(seed):
    """Random matrices of 1 to 3 rows and 1 to 3 columns on a qubit at two or
    three levels: each reported path's probability is the sum over true
    paths of the matrix entries, and sampled shots agree within 5 sigma."""
    rng = np.random.default_rng(seed)
    rows, columns, levels = (
        int(rng.integers(1, 4)),
        int(rng.integers(1, 4)),
        int(rng.integers(2, 4)),
    )
    matrix = rng.dirichlet(np.ones(columns), size=rows).tolist()
    start = rng.dirichlet(np.ones(levels))
    qs = _system(matrix)
    low = pulse.compile(measure, quantum_system=qs).lower(qs.qudits[0])
    state = np.sqrt(start)
    exact = _by_levels(pulse.simulate(low, readout="model", levels=levels, initial_state=state))
    expected: dict = {}
    for k, p in enumerate(start):
        reports = [(r, m) for r, m in enumerate(matrix[k])] if k < rows else [(k, 1.0)]
        for r, m in reports:
            expected[(r,)] = expected.get((r,), 0.0) + p * m
    expected = {key: p for key, p in expected.items() if p > 1e-13}
    assert set(exact) <= set(expected) | {key for key in exact if exact[key] < 1e-12}
    for key, p in expected.items():
        assert exact.get(key, 0.0) == pytest.approx(p, abs=1e-6), (key, matrix, start)
    n = 3000
    shots = pulse.simulate(
        low, readout="model", levels=levels, initial_state=state, shots_count=n, seed=seed
    )
    for key, p in expected.items():
        seen = float(np.mean(shots.records[:, 0] == key[0]))
        assert seen == pytest.approx(p, abs=5 * math.sqrt(p * (1 - p) / n) + 1e-9), key
    # Each shot's report is one its true level's row can give.
    for true, reported in zip(shots.true_records[:, 0], shots.records[:, 0], strict=True):
        if true < rows:
            assert matrix[true][reported] > 0
        else:
            assert reported == true


@pytest.mark.level2
@pytest.mark.parametrize("error", [0.0, 0.05, 0.2, 0.5])
def test_the_measured_if_follows_the_report_over_a_sweep_of_errors(error):
    for low_error, high_error in itertools.product((0.0, error), repeat=2):
        m = [[1 - low_error, low_error], [high_error, 1 - high_error]]
        qs = _system()
        low = pulse.compile(flip_on_report, quantum_system=qs).lower(qs.qudits[0])
        exact = _by_levels(pulse.simulate(low, readout={0: m}, levels=2))
        for levels, p in _expected_flip(m).items():
            assert exact.get(levels, 0.0) == pytest.approx(p, abs=1e-9), (levels, m)
