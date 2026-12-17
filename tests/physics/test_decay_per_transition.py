# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decay and dephasing stated per transition, against a Lindblad reference.

A qudit may give ``t1_us`` and ``t2_star_us`` as mappings: ``t1_us`` a time
per directed transition ``(from, to)`` (the collapse operator
``sqrt(1 / T) |to><from|``), ``t2_star_us`` the T2* of each level pair
``(lower, upper)``, whose pure part is 1 / T2* less half the decay rates
out of its two levels. Each stated pair is noise in the energy of its upper
level and of the levels joined to it through the other stated pairs, so a
pair dephases at the sum of the pure rates of the stated pairs that set its
two levels apart. The reference below builds the Liouvillian of exactly
that in numpy and exponentiates it.
"""

import copy
import json
import math
import pickle
from types import MappingProxyType

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.quantum_systems import (
    DispersiveReadout,
    Drive,
    PhysicalQudit,
    ReadoutPulse,
    TransmonModel,
)
from cudaq_pulse.quantum_systems._decay import relaxation_us
from cudaq_pulse.quantum_systems.drift import Drift, Telegraph
from cudaq_pulse.runtime._calls import IQModel

SCALE = math.pi / 50
DT_NS = 0.02
TOLERANCE = 1e-8


def _system(t1, t2, levels=3, frequency=None, alpha=None, **qudit):
    return pulse.quantum_system(
        name="decays",
        clock_ghz=1.0,
        qudits={
            0: PhysicalQudit(
                0,
                frequency,
                t1,
                t2,
                anharmonicity_hz=alpha,
                drive=Drive(amplitude_scale_rad_per_ns=SCALE),
                **qudit,
            )
        },
        model=TransmonModel(levels={0: levels}),
    )


@pulse.kernel
def idle(q, t: int):
    wait(get_drive_line(q), t)


@pulse.kernel
def rabi(q, t: int, a: float):
    drive(get_drive_line(q), square(t, a))


def _simulate(qs, kernel, *args, state, **options):
    lowered = pulse.compile(kernel, quantum_system=qs).lower(qs.qudits[0], *args)
    return pulse.simulate(lowered, initial_state=state, dt_ns=DT_NS, **options).density_matrix


def _expm(m):
    # Scaling and squaring with a Taylor series: exact to rounding here.
    norm = np.linalg.norm(m, 1)
    s = max(0, int(math.ceil(math.log2(norm))) + 1) if norm > 0 else 0
    a = m / 2**s
    term = np.eye(len(m), dtype=complex)
    total = term.copy()
    for k in range(1, 30):
        term = term @ a / k
        total = total + term
    for _ in range(s):
        total = total @ total
    return total


def _reference(rho, t_ns, d, decay_us=(), pure_per_us=(), hamiltonian=None):
    """rho after t_ns under H and the collapse operators of *decay_us*
    ({(from, to): T}) and *pure_per_us* ([(levels that move, rate)])."""
    h = np.zeros((d, d), complex) if hamiltonian is None else hamiltonian
    eye = np.eye(d)
    ops = []
    for (start, end), time in dict(decay_us).items():
        c = np.zeros((d, d), complex)
        c[end, start] = math.sqrt(1.0 / (time * 1e3))
        ops.append(c)
    for moving, rate in pure_per_us:
        c = np.zeros((d, d), complex)
        for k in moving:
            c[k, k] = math.sqrt(2.0 * rate * 1e-3)
        ops.append(c)
    liouvillian = -1j * (np.kron(h, eye) - np.kron(eye, h.T))
    for c in ops:
        cc = c.conj().T @ c
        liouvillian += np.kron(c, c.conj()) - 0.5 * np.kron(cc, eye) - 0.5 * np.kron(eye, cc.T)
    return (_expm(liouvillian * t_ns) @ np.asarray(rho, complex).reshape(-1)).reshape(d, d)


def _density(*amplitudes):
    psi = np.array(amplitudes, complex)
    psi = psi / np.linalg.norm(psi)
    return np.outer(psi, psi.conj()), psi


def _close(rho, reference):
    # The drive's sign convention conjugates a real problem's coherences.
    return min(np.max(np.abs(rho - reference)), np.max(np.abs(rho - reference.conj())))


def test_two_decays_and_a_driven_transition():
    decay = {(2, 1): 0.2, (1, 0): 0.1}
    qs = _system(decay, {})
    rho0, psi = _density(0, 0.6, 0.8)
    t, amplitude = 120, 0.4
    rho = _simulate(qs, rabi, t, amplitude, state=psi)
    omega = SCALE * amplitude
    h = np.zeros((3, 3), complex)
    h[0, 1] = h[1, 0] = omega / 2
    reference = _reference(rho0, t, 3, decay, hamiltonian=h)
    assert _close(rho, reference) < TOLERANCE
    # Not the ladder's law: level 2 decays at 1 / T(2, 1) alone.
    idle_rho = _simulate(qs, idle, 300, state=np.array([0, 0, 1], complex))
    assert abs(idle_rho[2, 2].real - math.exp(-300 / 200)) < TOLERANCE


def test_a_program_simulated_without_stated_decay_keeps_none_of_an_earlier_one():
    # A module keeps the attributes of its last simulation: the collapse
    # operators of a system that states decay are not left for one that
    # states none.
    stated, plain = _system({(2, 1): 0.2, (1, 0): 0.1}, {}), _system({}, {})
    lowered = pulse.compile(idle, quantum_system=stated).lower(stated.qudits[0], 300)
    state = np.array([0, 0, 1], complex)

    def level_2(system):
        return (
            pulse.simulate(lowered, initial_state=state, dt_ns=DT_NS, quantum_system=system)
            .density_matrix[2, 2]
            .real
        )

    assert abs(level_2(stated) - math.exp(-300 / 200)) < TOLERANCE
    assert abs(level_2(plain) - 1.0) < TOLERANCE
    assert abs(level_2(stated) - math.exp(-300 / 200)) < TOLERANCE


def test_dephasing_stated_on_one_pair_only():
    rate = 1 / 0.05  # 1/us, pure: no decay stated
    qs = _system({}, {(0, 1): 0.05})
    rho0, psi = _density(1, 1, 1)
    t = 40
    rho = _simulate(qs, idle, t, state=psi)
    # Level 1 moves; level 2 is joined to neither, and keeps its phase with 0.
    reference = _reference(rho0, t, 3, pure_per_us=[((1,), rate)])
    assert np.max(np.abs(rho - reference)) < TOLERANCE
    decayed = math.exp(-rate * 1e-3 * t) / 3
    assert abs(abs(rho[0, 1]) - decayed) < TOLERANCE
    assert abs(abs(rho[1, 2]) - decayed) < TOLERANCE
    assert abs(abs(rho[0, 2]) - 1 / 3) < TOLERANCE
    assert np.allclose(np.diag(rho).real, 1 / 3, atol=TOLERANCE, rtol=0)


def test_a_pair_joined_through_others_dephases_at_their_sum():
    decay = {(1, 0): 0.4}
    t2 = {(0, 1): 0.1, (1, 2): 0.08}
    qs = _system(decay, t2)
    rho0, psi = _density(1, 1, 1)
    t = 60
    rho = _simulate(qs, idle, t, state=psi)
    out = {1: 1 / 0.4}
    pure01 = 1 / 0.1 - out[1] / 2
    pure12 = 1 / 0.08 - out[1] / 2
    reference = _reference(rho0, t, 3, decay, pure_per_us=[((1, 2), pure01), ((2,), pure12)])
    assert np.max(np.abs(rho - reference)) < TOLERANCE
    # (0, 2) is set apart by both pairs, and level 0 does not decay, level 2 neither.
    expected02 = math.exp(-(pure01 + pure12) * 1e-3 * t) / 3
    assert abs(abs(rho[0, 2]) - expected02) < TOLERANCE
    # A stated pair's T2* is its whole coherence time: (0, 1) at 1 / 0.1 us.
    assert abs(abs(rho[0, 1]) - math.exp(-t / 100) / 3) < TOLERANCE


def test_a_qubit_states_the_same_decay_either_way():
    numbers = _system(30.0, 20.0, levels=2, frequency=5e9, alpha=-2e8)
    mappings = _system({(1, 0): 30.0}, {(0, 1): 20.0}, levels=2, frequency=5e9, alpha=-2e8)
    _, psi = _density(1, 1)
    for kernel, args in ((idle, (500,)), (rabi, (100, 0.3))):
        a = _simulate(numbers, kernel, *args, state=psi)
        b = _simulate(mappings, kernel, *args, state=psi)
        assert np.max(np.abs(a - b)) < 1e-12


def test_a_ladder_qudit_takes_exactly_what_it_states():
    # Not n / T1: a transmon whose 2 -> 1 is measured on its own.
    qs = _system({(1, 0): 0.3, (2, 1): 0.25}, {}, frequency=5e9, alpha=-2e8)
    rho = _simulate(qs, idle, 200, state=np.array([0, 0, 1], complex))
    reference = _reference(np.diag([0, 0, 1]), 200, 3, {(1, 0): 0.3, (2, 1): 0.25})
    assert np.max(np.abs(np.diag(rho) - np.diag(reference))) < TOLERANCE


def test_an_upward_rate_is_an_entry():
    down, up = 0.1, 2.0
    qs = _system({(1, 0): down, (0, 1): up}, {}, levels=2)
    rho = _simulate(qs, idle, 2000, state=np.array([1, 0], complex))
    reference = _reference(np.diag([1, 0]), 2000, 2, {(1, 0): down, (0, 1): up})
    assert np.max(np.abs(rho - reference)) < TOLERANCE
    # Towards detailed balance: p1 / p0 = (1 / up) / (1 / down).
    steady = (1 / up) / (1 / up + 1 / down)
    assert abs(rho[1, 1].real - steady * (1 - math.exp(-(1 / up + 1 / down) * 2.0))) < TOLERANCE


def test_a_decay_from_a_level_not_simulated_is_nothing_and_to_one_is_refused():
    qs = _system({(2, 1): 0.2, (1, 0): 0.1}, {(0, 1): 0.15})
    _, psi = _density(1, 1)
    rho = _simulate(qs, idle, 80, state=psi, levels=2)
    rho0, _ = _density(1, 1)
    pure = 1 / 0.15 - (1 / 0.1) / 2
    reference = _reference(rho0, 80, 2, {(1, 0): 0.1}, pure_per_us=[((1,), pure)])
    assert np.max(np.abs(rho - reference)) < TOLERANCE
    leaks = _system({(1, 2): 0.2, (1, 0): 0.1}, {})
    with pytest.raises(pulse.UnsupportedError, match=r"from level 1 to level 2.*levels=\{0: 3\}"):
        _simulate(leaks, idle, 10, state=psi, levels=2)
    # Simulated, the level holds what leaves: the trace is kept.
    rho = _simulate(leaks, idle, 100, state=np.array([0, 1, 0], complex))
    assert abs(np.trace(rho).real - 1) < 1e-12
    assert abs(rho[2, 2].real - (1 / 0.2) / (1 / 0.2 + 1 / 0.1) * (1 - math.exp(-0.015 * 100))) < (
        TOLERANCE
    )


def test_echo_pairs_dephase_under_t2_echo():
    qs = _system({}, {(0, 1): 0.05}, t2_echo_us={(0, 1): 0.2}, levels=2)
    rho0, psi = _density(1, 1)
    rho = _simulate(qs, idle, 50, state=psi, dephasing="t2_echo")
    assert np.max(np.abs(rho - _reference(rho0, 50, 2, pure_per_us=[((1,), 5.0)]))) < TOLERANCE
    without = _system({}, {(0, 1): 0.05}, levels=2)
    with pytest.raises(pulse.InvalidValueError, match="no Hahn-echo T2"):
        _simulate(without, idle, 50, state=psi, dephasing="t2_echo")


@pytest.mark.parametrize(
    ("t1", "t2", "extra", "message"),
    [
        ({(1, 0): 10.0}, 5.0, {}, r"t1_us: is given per transition, and t2_star_us as a number"),
        (1.0, {(0, 1): 1.0}, {}, r"t2_star_us: is given per transition, and t1_us as a number"),
        ({(1, 0): 10.0}, {(0, 1): 30.0}, {}, r"t2_star_us\[\(0, 1\)\]: 30\.0 is longer than"),
        (
            {},
            {(0, 1): 1.0, (1, 2): 1.0, (2, 3): 1.0, (0, 3): 1.0},
            {},
            r"t2_star_us: pairs .* join levels \[0, 1, 2, 3\] more than once"
            r".*\(0, 2\), \(1, 3\) not",
        ),
        (
            {},
            {(0, 1): 1.0, (1, 2): 1.0, (0, 2): 0.2},
            {},
            r"t2_star_us\[\(0, 2\)\]: pair \(0, 2\) dephases at 5\.0 / us, faster than",
        ),
        (
            {},
            # Level 0 at distance 1 of three levels 2 apart: a metric, not Euclidean.
            {(0, 1): 2.0, (0, 2): 2.0, (0, 3): 2.0, (1, 2): 0.5, (1, 3): 0.5, (2, 3): 0.5},
            {},
            r"t2_star_us: the pure rates of the pairs among levels \[0, 1, 2, 3\] are not",
        ),
        ({(1, 1): 1.0}, {}, {}, r"t1_us\[\(1, 1\)\]: \(1, 1\) is not a transition"),
        ({}, {(1, 0): 1.0}, {}, r"\(1, 0\) is not a level pair, lower level first"),
        ({(1, 0): 0.0}, {}, {}, r"0\.0 is not a positive, finite number of microseconds"),
        ({(1, 0): 1.0}, {}, {"thermal_population": 0.01}, r"thermal_population: 0\.01"),
        ({(1, 0): 1.0}, {}, {"t2_echo_us": 3.0}, r"t2_echo_us: 3\.0 is a number"),
        (
            {(1, 0): 10.0},
            {(0, 1): 15.0},
            {"t2_echo_us": {(0, 1): 30.0}},
            r"t2_echo_us\[\(0, 1\)\]: 30\.0 is longer than",
        ),
    ],
    ids=[
        "t2-number",
        "t1-number",
        "t2-too-long",
        "cycle",
        "triangle",
        "not-euclidean",
        "self",
        "order",
        "zero",
        "thermal",
        "echo",
        "echo-too-long",
    ],
)
def test_what_a_qudit_cannot_state(t1, t2, extra, message):
    with pytest.raises(pulse.QuantumSystemDefinitionError, match=message):
        _system(t1, t2, **extra)


@pytest.mark.parametrize(
    ("t1", "t2", "levels"),
    [
        # A ladder's flux noise: (0, 2) at four times (0, 1), one operator.
        # Pure rates 9, 9 and 36 / us; level 1 decays at 2 / us.
        ({(1, 0): 0.5}, {(0, 1): 1 / (9 + 1), (1, 2): 1 / (9 + 1), (0, 2): 1 / 36}, 3),
        # Every pair alike: two operators.
        ({}, {(0, 1): 0.08, (0, 2): 0.08, (1, 2): 0.08}, 3),
        # Four levels from random points, a decay chain, and a level outside the group.
        (
            {(1, 0): 0.6, (2, 1): 0.4, (4, 3): 0.5},
            "points",
            5,
        ),
    ],
    ids=["flux", "equal", "four-levels"],
)
def test_a_group_that_states_every_pair_is_shared_noise(t1, t2, levels):
    out = {}
    for (start, _), time in t1.items():
        out[start] = out.get(start, 0.0) + 1 / time
    if t2 == "points":
        x = np.random.default_rng(7).normal(size=(4, 2)) * 3
        t2 = {
            (j, k): 1 / (np.sum((x[j] - x[k]) ** 2) / 2 + (out.get(j, 0) + out.get(k, 0)) / 2)
            for j in range(4)
            for k in range(j + 1, 4)
        }
        t2[(3, 4)] = 0.2
    qs = _system(t1, t2, levels=levels)
    rho0, psi = _density(*range(1, levels + 1))
    t = 70
    rho = _simulate(qs, idle, t, state=psi)
    # Each coherence decays at 1 / T2* of its pair; dephasing in the energies
    # does not touch the populations, which decay as stated.
    reference = _reference(rho0, t, levels, t1)
    pure = {p: 1 / time - (out.get(p[0], 0) + out.get(p[1], 0)) / 2 for p, time in t2.items()}
    for (j, k), rate in pure.items():
        reference[j, k] *= math.exp(-rate * 1e-3 * t)
        reference[k, j] *= math.exp(-rate * 1e-3 * t)
        assert abs(abs(rho[j, k]) - abs(rho0[j, k]) * math.exp(-t / (t2[(j, k)] * 1e3))) < (
            TOLERANCE
        )
    if levels == 5:
        # Level 4 moves with level 3, its group's level, through (3, 4).
        for j in range(3):
            rate = pure[(j, 3)] + pure[(3, 4)]
            reference[j, 4] *= math.exp(-rate * 1e-3 * t)
            reference[4, j] *= math.exp(-rate * 1e-3 * t)
    assert np.max(np.abs(rho - reference)) < TOLERANCE


def _read_out(t1, t2):
    return _system(
        t1,
        t2,
        levels=2,
        frequency=5e9,
        alpha=-2e8,
        readout=DispersiveReadout(dispersive_shift_hz=1e6, linewidth_hz=2e6, efficiency=0.5),
        calibrations={pulse.gates.READOUT: ReadoutPulse(duration_ns=400.0)},
    )


@pulse.kernel
def drive_and_wait(q):
    drive(get_drive_line(q), square(40, 0.1))
    wait(get_drive_line(q), 900)


def test_readers_of_a_t1_number_read_the_stated_transitions():
    numbers = _read_out(30.0, 20.0)
    # Level 1 decays to 0 only; level 2 elsewhere; (0, 1) states the same T2*.
    mapped = _read_out({(1, 0): 30.0, (2, 1): 7.0, (2, 0): 9.0}, {(0, 1): 20.0})
    rates = IQModel(mapped._description, (0,), decay=True)._generator(0, 3)
    assert rates[:, 1].tolist() == [1 / 30e3, -1 / 30e3, 0.0]
    assert rates[0, 2] == pytest.approx(1 / 9e3) and rates[1, 2] == pytest.approx(1 / 7e3)
    rows = [
        pulse.compile(drive_and_wait, quantum_system=s).lower(s.qudits[0]).exposure
        for s in (numbers, mapped)
    ]
    assert [(r.decay, r.dephasing) for r in rows[0]] == [(r.decay, r.dephasing) for r in rows[1]]
    # (0, 1) not stated, set apart by (0, 2) and (1, 2); what leaves 1 goes anywhere.
    joined = _read_out({(1, 0): 30.0, (1, 2): 60.0}, {(0, 2): 25.0, (1, 2): 15.0})
    (row,) = pulse.compile(drive_and_wait, quantum_system=joined).lower(joined.qudits[0]).exposure
    idle_us = row.idle_cycles / joined.clock_ghz / 1e3
    out1 = 1 / 30 + 1 / 60
    pure = 1 / 25 + (1 / 15 - out1 / 2)
    assert abs(row.decay + math.expm1(-idle_us * out1)) < 1e-15
    assert abs(row.dephasing + math.expm1(-idle_us * pure) / 2) < 1e-15
    # The reset wait: the slowest mode of the rate equations, T1 for a ladder.
    assert abs(relaxation_us({(1, 0): 30.0, (2, 1): 15.0}, 3) - 30.0) < 1e-9
    rates = np.array([[0, 1 / 30, 1 / 9], [0, -1 / 30, 1 / 7], [0, 0, -1 / 7 - 1 / 9]])
    slowest = 1 / min(m for m in -np.linalg.eigvals(rates).real if m > 1e-12)
    assert abs(relaxation_us(mapped._description.qudits[0].t1_us, 3) - slowest) < 1e-9
    # Drift's T1 switch scales one number: refused by name.
    drift = Drift({0: {"t1_us": Telegraph(low_fraction=0.5, dwell_time=1 * pulse.s)}})
    with pytest.raises(pulse.UnsupportedError, match="qudit 0's t1_us is stated per transition"):
        drift(mapped, 1 * pulse.s)


def test_systems_files_pickles_and_fingerprints_keep_it():
    qs = _system({(2, 1): 100, (1, 0): 50.0}, {(1, 2): 20.0, (0, 1): 30.0})
    qudit = qs._description.qudits[0]
    # Held in order, as floats.
    assert list(qudit.t1_us.items()) == [((1, 0), 50.0), ((2, 1), 100.0)]
    data = qs.as_dict()
    assert json.loads(json.dumps(data))["qudits"][0]["t1_us"] == {"(1, 0)": 50.0, "(2, 1)": 100.0}
    back = pulse.QuantumSystem.from_dict(json.loads(json.dumps(data)))
    assert back == qs and back.fingerprint == qs.fingerprint
    assert pickle.loads(pickle.dumps(qs)) == qs
    # Held read-only: a change after the build would change what is
    # simulated behind the checks and the fingerprint.
    for made in (qs, back, pickle.loads(pickle.dumps(qs)), copy.deepcopy(qs)):
        assert made == qs and made.fingerprint == qs.fingerprint
        for field in ("t1_us", "t2_star_us"):
            assert getattr(made._description.qudits[0], field).__class__ is MappingProxyType
    for held in (qs.t1_times[0], qs.t2_times[0], qudit.t1_us, qudit.t2_star_us):
        with pytest.raises(TypeError):
            held[(1, 0)] = 1.0
    echo = _system({(1, 0): 50.0}, {(0, 1): 30.0}, t2_echo_us={(0, 1): 40.0})
    with pytest.raises(TypeError):
        echo.t2_echo_times[0][(0, 1)] = 1.0
    same = _system({(1, 0): 50.0, (2, 1): 100.0}, {(0, 1): 30.0, (1, 2): 20.0})
    assert same.fingerprint == qs.fingerprint
    other = _system({(1, 0): 50.0, (2, 1): 90.0}, {(0, 1): 30.0, (1, 2): 20.0})
    assert other.fingerprint != qs.fingerprint
    changed = qudit.replace(t1_us={(1, 0): 50.0})
    assert changed.t1_us == {(1, 0): 50.0} and changed.t2_star_us == qudit.t2_star_us
    # And a program simulates alike from each.
    _, psi = _density(0, 1, 1)
    assert np.array_equal(_simulate(back, idle, 30, state=psi), _simulate(qs, idle, 30, state=psi))


def test_the_relaxation_time_counts_the_simulated_levels_only():
    # A slow decay far above the simulated levels is never simulated.
    t1 = {(1, 0): 30.0, (5, 4): 1e6}
    assert relaxation_us(t1, 2) == pytest.approx(30.0, rel=1e-12)
    assert relaxation_us(t1, 6) == pytest.approx(1e6, rel=1e-12)
