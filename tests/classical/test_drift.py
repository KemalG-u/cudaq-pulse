# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Drift, a function from time to quantum system: the laws against their
closed forms, one history per parameter read in any order, the parameters a
law can name, the system at an age compiling as the system it was made
from (compiling, caching, pickling, exporting), and the outcome
probabilities against full simulation."""

from __future__ import annotations

import math
import pickle
import re

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse._errors import InvalidTypeError, InvalidValueError
from cudaq_pulse.classical import calibration as cal
from cudaq_pulse.quantum_systems import Coupling, MicrowaveDrive, PhysicalQudit
from cudaq_pulse.quantum_systems.drift import (
    ConstantRate,
    Drift,
    LogWalk,
    OrnsteinUhlenbeck,
    ParameterDrift,
    RandomWalk,
    Telegraph,
)

PI_AMP = math.pi / 20
H = 3600 * pulse.s


def _target(t1_us=20.0, qudit_count=1, coupled=False):
    qudits = {
        i: PhysicalQudit(
            index=i, frequency_hz=5e9 + 1e8 * i, anharmonicity_hz=-2e8, t1_us=t1_us, t2_star_us=0.0
        )
        for i in range(qudit_count)
    }
    couplings = [Coupling((0, 1), 5e6)] if coupled else []
    return pulse.quantum_system(name="sim", qudits=qudits, couplings=couplings)


def linear_hz(calibrated, seconds, w):
    """A law of one's own, at the top level so that it pickles: 1 MHz a second."""
    return calibrated + 1e6 * seconds


@pulse.kernel
def t1_shot(q, wait_ns: float):
    d = get_drive_line(q)
    r = get_readout_line(q)
    drive(d, square(40, PI_AMP))
    wait(d, wait_ns)
    sync(d, r)
    readout(r, square(40, 0.05))


@pulse.kernel
def rabi(q, scale: float):
    d = get_drive_line(q)
    drive(d, square(40, PI_AMP * scale))


@pulse.kernel
def ramsey(q, phase: float):
    d = get_drive_line(q)
    drive(d, square(40, PI_AMP / 2))
    wait(d, 400)
    shift_phase(d.tone, phase)
    drive(d, square(40, PI_AMP / 2))


# ── The laws ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("make", "name"),
    [
        (lambda t: OrnsteinUhlenbeck(sigma=1.0, correlation_time=t), "correlation_time"),
        (lambda t: Telegraph(low_fraction=0.5, dwell_time=t), "dwell_time"),
        (lambda t: RandomWalk(1.0, per=t), "per"),
        (lambda t: ConstantRate(1.0, per=t), "per"),
        (lambda t: LogWalk(1.0, per=t), "per"),
    ],
    ids=["OrnsteinUhlenbeck", "Telegraph", "RandomWalk", "ConstantRate", "LogWalk"],
)
def test_a_zero_time_of_a_law_names_the_value(make, name):
    zero = 0 * pulse.ns
    message = re.escape(f"{name} must be positive, got {zero!r}") + "$"
    with pytest.raises(InvalidValueError, match=message):
        make(zero)
    with pytest.raises(InvalidTypeError, match=f"{name} is a time, as 10 \\* pulse.s"):
        make(10.0)


@pytest.mark.parametrize(
    ("make", "value", "error", "message"),
    [
        (
            lambda v: OrnsteinUhlenbeck(v, H),
            "20e3",
            InvalidTypeError,
            "OrnsteinUhlenbeck sigma is a number, got '20e3'",
        ),
        (lambda v: OrnsteinUhlenbeck(v, H), None, InvalidTypeError, "sigma is a number, got None"),
        (lambda v: RandomWalk(v, per=H), True, InvalidTypeError, "sigma is a number, got True"),
        (
            lambda v: ConstantRate(v, per=H),
            math.inf,
            InvalidValueError,
            "ConstantRate sigma must be a finite number, 0 or more, got inf",
        ),
        (
            lambda v: LogWalk(v, per=H),
            math.nan,
            InvalidValueError,
            "LogWalk sigma must be a finite number, 0 or more, got nan",
        ),
        (
            lambda v: RandomWalk(v, per=H),
            -1.0,
            InvalidValueError,
            "RandomWalk sigma must not be negative, got -1.0",
        ),
        (
            lambda v: Telegraph(v, 600 * pulse.s),
            "0.5",
            InvalidTypeError,
            "Telegraph low_fraction is a number, got '0.5'",
        ),
        (
            lambda v: Telegraph(v, 600 * pulse.s),
            1.5,
            InvalidValueError,
            "Telegraph low_fraction is in (0, 1], got 1.5",
        ),
    ],
)
def test_a_law_refuses_a_size_that_is_not_a_finite_number(make, value, error, message):
    with pytest.raises(error, match=re.escape(message) + "$"):
        make(value)


@pytest.mark.parametrize("sigma", [20_000, 20e3, np.float64(20e3), 0])
def test_a_law_takes_an_int_a_float_or_a_numpy_float(sigma):
    assert OrnsteinUhlenbeck(sigma, H).sigma == sigma
    assert RandomWalk(sigma, per=H).sigma == sigma


def _values(law, hours, field="frequency_hz", seeds=1000):
    """The values of *law* on qudit 0's *field* at *hours*, one per seed, as
    rows (one row per age)."""
    qs = _target()
    rows = []
    for seed in range(seeds):
        drift = Drift({0: {field: law}}, seed=seed)
        rows.append([getattr(drift(qs, h * H).true_qudits[0], field) for h in hours])
    return np.array(rows)


def _close(samples, expected):
    """*samples*' mean is within four standard errors of *expected*."""
    error = samples.std() / math.sqrt(len(samples))
    assert abs(samples.mean() - expected) < 4 * error, (samples.mean(), expected, error)


def test_a_random_walk_spreads_linearly_in_age():
    df = _values(RandomWalk(20e3, per=H), [1, 4])[:, :] - 5e9
    _close(df[:, 0] ** 2, 20e3**2)
    _close(df[:, 1] ** 2, 20e3**2 * 4)
    # Its steps are independent: E[x(1 h) x(4 h)] is the variance at 1 h.
    _close(df[:, 0] * df[:, 1], 20e3**2)


def test_an_ornstein_uhlenbeck_offset_has_its_variance_and_covariance():
    df = _values(OrnsteinUhlenbeck(20e3, H), [1, 2, 2.5])[:, :] - 5e9
    _close(df[:, 0] ** 2, 20e3**2 * (1 - math.exp(-2)))
    _close(df[:, 1] * df[:, 2], 20e3**2 * math.exp(-0.5) * (1 - math.exp(-4)))
    _close(df[:, 0], 0.0)


def test_a_constant_rate_grows_quadratically_and_is_drawn_once():
    df = _values(ConstantRate(20e3, per=H), [1, 3])[:, :] - 5e9
    _close(df[:, 1] ** 2, (20e3 * 3) ** 2)
    np.testing.assert_allclose(df[:, 1], 3 * df[:, 0], atol=1e-5)


def test_a_log_walk_stays_positive_with_its_mean():
    t1 = _values(LogWalk(0.3, per=H), [8], field="t1_us")[:, 0] / 20.0
    assert t1.min() > 0
    _close(t1, math.exp(0.09 * 8 / 2))


def test_a_telegraph_is_low_with_its_closed_form_chance():
    t1 = _values(Telegraph(0.5, 600 * pulse.s), [300 / 3600, 3], field="t1_us")
    assert set(np.unique(t1)) == {10.0, 20.0}
    _close((t1[:, 0] == 10.0).astype(float), (1 - math.exp(-1)) / 2)
    _close((t1[:, 1] == 10.0).astype(float), 0.5 * (1 - math.exp(-36)))


def test_one_telegraph_history_switches_at_its_rate_and_is_low_half_the_time():
    t1 = Telegraph(low_fraction=1 / 4, dwell_time=100 * pulse.ms)
    drift = Drift({0: {"t1_us": t1}}, seed=1)
    qs = _target()
    assert drift(qs, 0 * pulse.s).true_qudits[0].t1_us == 20.0  # it starts high
    values = np.array([drift(qs, i * 10 * pulse.ms).true_qudits[0].t1_us for i in range(20000)])
    assert set(np.unique(values)) == {5.0, 20.0}
    # Over 2000 dwell times the share has a spread of about 0.016.
    assert np.mean(values == 20.0) == pytest.approx(0.5, abs=0.05)
    # An odd number of switches in a 10 ms step at 10 Hz: (1 - exp(-0.2)) / 2.
    assert np.count_nonzero(np.diff(values)) == pytest.approx(
        19999 * (1 - math.exp(-0.2)) / 2, rel=0.1
    )


def test_one_ornstein_uhlenbeck_history_has_its_spread_and_correlation():
    sigma, tau, dt = 50e3, 0.5, 0.05
    drift = Drift({0: {"frequency_hz": OrnsteinUhlenbeck(sigma, tau * pulse.s)}}, seed=2)
    qs = _target()
    # Ten correlation times forget the start at 0.
    ages = 10 * tau + dt * np.arange(4000)
    x = np.array([drift(qs, a * pulse.s).true_qudits[0].frequency_hz - 5e9 for a in ages])
    assert np.std(x) == pytest.approx(sigma, rel=0.15)
    assert np.corrcoef(x[:-1], x[1:])[0, 1] == pytest.approx(math.exp(-dt / tau), abs=0.03)


def test_a_law_of_ones_own_gets_the_parameters_brownian_path():
    seen = []

    def law(calibrated, seconds, w):
        seen.append((calibrated, seconds))
        return calibrated + 1e3 * w(seconds)

    qs = _target()
    drift = Drift({0: {"frequency_hz": law}}, seed=3)
    at = [drift(qs, s * pulse.s).true_qudits[0].frequency_hz - 5e9 for s in (0, 2, 1, 2)]
    assert at[0] == 0.0 and at[1] == at[3] and at[1] != at[2]
    assert seen[1] == (5e9, 2.0)
    # A power law needs no randomness.
    power = Drift({0: {"t1_us": lambda v, s, w: v / (1 + (s / 3600) ** 1.5)}})
    assert power(qs, H).true_qudits[0].t1_us == pytest.approx(10.0)


# ── One history per parameter ────────────────────────────────────────────────


def test_seed_parameter_and_age_fix_the_value_in_any_order():
    laws = {
        0: {"frequency_hz": OrnsteinUhlenbeck(20e3, H), "t1_us": Telegraph(0.5, 600 * pulse.s)},
        1: {"frequency_hz": RandomWalk(20e3, per=H)},
    }
    qs = _target(qudit_count=2)
    ages = [24, 1, 4, 0.5, 4]

    def read(drift, order):
        return {a: dict(drift(qs, a * H).true_qudits) for a in order}

    forward = read(Drift(laws, seed=5), ages)
    backward = read(Drift(laws, seed=5), ages[::-1])
    assert forward == backward
    assert forward != read(Drift(laws, seed=6), ages)
    # Another parameter's law leaves a parameter's history as it was.
    alone = Drift({0: laws[0]}, seed=5)
    assert {a: alone(qs, a * H).true_qudits[0] for a in ages} == {a: forward[a][0] for a in ages}
    assert {a: forward[a][1] for a in ages} != {a: forward[a][0] for a in ages}


def test_without_a_seed_a_drift_draws_one_and_keeps_it():
    laws = {0: {"frequency_hz": RandomWalk(20e3, per=H)}}
    qs = _target()
    drift = Drift(laws)
    assert drift.seed.__class__ is int
    assert drift(qs, H).true_qudits == drift(qs, H).true_qudits
    assert Drift(laws, seed=drift.seed)(qs, H).true_qudits == drift(qs, H).true_qudits
    assert Drift(laws).seed != drift.seed


# ── What a law can name ──────────────────────────────────────────────────────


def test_laws_name_a_qudits_fields_its_drive_and_readout_and_a_coupling():
    qs = pulse.quantum_system("transmon_surface17")
    q = qs.physical_qudits[4]
    scale = qs.drive_amplitude_scale(4)
    g = qs.coupling(qs.qudits[14], qs.qudits[4]).strength_hz
    drift = Drift(
        {
            4: {
                "frequency_hz": RandomWalk(20e3, per=H),
                "t2_star_us": LogWalk(0.1, per=H),
                "drive": {"amplitude_scale_rad_per_ns": ConstantRate(0.002 * scale, per=H)},
                "readout": {"dispersive_shift_hz": OrnsteinUhlenbeck(30e3, H)},
            },
            (14, 4): {"strength_hz": OrnsteinUhlenbeck(0.01 * abs(g), H)},
        },
        seed=5,
    )
    aged = drift(qs, 4 * H)
    true = aged.true_qudits[4]
    assert true.frequency_hz != q.frequency_hz and true.t2_star_us != q.t2_star_us
    assert true.t1_us == q.t1_us and true.label == q.label
    # The shipped qudit states no drive scale: the law starts from the derived one.
    assert q.drive.amplitude_scale_rad_per_ns is None
    assert true.drive.amplitude_scale_rad_per_ns != scale
    assert true.drive.amplitude_scale_rad_per_ns == pytest.approx(scale, rel=0.05)
    assert true.readout.dispersive_shift_hz != q.readout.dispersive_shift_hz
    assert true.readout.frequency_hz == q.readout.frequency_hz
    moved = [c for c in aged.true_couplings if set(c.qudits) == {14, 4}]
    assert len(moved) == 1 and moved[0].strength_hz != g
    assert aged.true_qudits[3] is qs.physical_qudits[3]
    # At age 0 every value is the calibrated one.
    assert drift(qs, 0 * pulse.s).true_qudits == qs.physical_qudits


def test_parameter_drift_gives_a_qudit_typical_laws():
    model = ParameterDrift()
    assert model.frequency == OrnsteinUhlenbeck(20e3, H)
    assert model.t1 == Telegraph(0.5, 600 * pulse.s)
    assert model.amplitude == OrnsteinUhlenbeck(0.002, H)
    qs = pulse.quantum_system("transmon_surface17")
    drift = Drift({i: ParameterDrift() for i in qs.physical_qudits}, seed=0)
    aged = drift(qs, 1 * pulse.s)
    moved = [
        abs(aged.true_qudits[q].frequency_hz - qs.physical_qudits[q].frequency_hz)
        for q in qs.physical_qudits
    ]
    # A second of drift on an hour's correlation: hundreds of Hz.
    assert 0 < max(moved) < 5e3
    # Its amplitude part is relative: 5% of the calibrated scale.
    wide = ParameterDrift(frequency=None, t1=None, amplitude=OrnsteinUhlenbeck(0.05, 1 * pulse.s))
    target = _target()
    nominal = target.drive_amplitude_scale(0)
    scales = [
        Drift({0: wide}, seed=s)(target, 100 * pulse.s)
        .true_qudits[0]
        .drive.amplitude_scale_rad_per_ns
        / nominal
        for s in range(1000)
    ]
    assert np.mean(scales) == pytest.approx(1.0, abs=0.01)
    assert np.std(scales) == pytest.approx(0.05, rel=0.1)
    # The same history as the law named at that parameter.
    same = Drift({0: {"frequency_hz": model.frequency}}, seed=0)
    assert same(qs, H).true_qudits[0].frequency_hz == drift(qs, H).true_qudits[0].frequency_hz
    with pytest.raises(ValueError, match="drifts nothing"):
        ParameterDrift(frequency=None, t1=None, amplitude=None)
    with pytest.raises(TypeError, match="ParameterDrift t1 is a Telegraph or None"):
        ParameterDrift(t1=OrnsteinUhlenbeck(1.0, H))


def test_a_drift_says_what_it_cannot_drift():
    qs = _target(qudit_count=2, coupled=True)
    law = RandomWalk(1e3, per=H)
    cases = [
        ({5: {"frequency_hz": law}}, ValueError, "names qudit 5, which quantum system 'sim' does"),
        ({(0, 5): {"strength_hz": law}}, ValueError, r"names the coupling \(0, 5\), which"),
        ({0: {"frequncy_hz": law}}, ValueError, "names qudit 0's frequncy_hz, which"),
        ({0: {"t2_echo_us": law}}, ValueError, "t2_echo_us, whose calibrated value is None"),
        ({0: {"readout": {"dispersive_shift_hz": law}}}, ValueError, "does not state"),
        ({0: {"t1_us": lambda v, s, w: -1.0}}, ValueError, "values a quantum system cannot have"),
    ]
    for laws, error, message in cases:
        with pytest.raises(error, match=message):
            Drift(laws, seed=0)(qs, H)
    with pytest.raises(TypeError, match="keyed by a qudit index or a pair"):
        Drift({"q0": {"frequency_hz": law}})
    with pytest.raises(TypeError, match="Drift law at qudit 0\\['frequency_hz'\\] is an"):
        Drift({0: {"frequency_hz": 20e3}})
    with pytest.raises(TypeError, match="a ParameterDrift gives a qudit its laws"):
        Drift({(0, 1): ParameterDrift()})
    with pytest.raises(TypeError, match="seed is a non-negative int"):
        Drift({0: {"frequency_hz": law}}, seed=1.5)
    drift = Drift({0: {"frequency_hz": law}}, seed=0)
    with pytest.raises(TypeError, match="age is a time, as 10 \\* pulse.s"):
        drift(qs, 3600.0)
    with pytest.raises(ValueError, match="age must not be negative"):
        drift(qs, -1 * pulse.s)
    with pytest.raises(TypeError, match="called with a QuantumSystem and an age"):
        drift("sim", H)
    no_model = pulse.quantum_system(name="sim", qudits=qs.physical_qudits, model=None)
    with pytest.raises(NotImplementedError, match="has no simulation model"):
        drift(no_model, H)
    per_transition = pulse.quantum_system(
        name="sim",
        qudits={
            0: qs.physical_qudits[0].replace(t1_us={(1, 0): 20.0, (2, 1): 10.0}, t2_star_us={})
        },
    )
    with pytest.raises(NotImplementedError, match="stated per transition"):
        Drift({0: {"t1_us": Telegraph(0.5, H)}})(per_transition, H)


def test_a_bad_value_of_ones_own_law_names_the_qudit_and_the_age():
    drift = Drift({0: {"t1_us": lambda v, s, w: v - 10.0 * s}}, seed=0)
    qs = _target()
    assert drift(qs, 1 * pulse.s).true_qudits[0].t1_us == 10.0
    with pytest.raises(pulse.InvalidValueError) as raised:
        drift(qs, 3 * pulse.s)
    assert str(raised.value).startswith(
        "the drift's laws give qudit 0 values a quantum system cannot have at age 3 s:\n"
        "  qudit 0 at drift age 3 s.t1_us: -10.0 is not a finite number of microseconds"
    )


# ── The system at an age ─────────────────────────────────────────────────────


def test_the_system_at_an_age_compiles_as_the_system_it_was_made_from():
    qs = pulse.quantum_system("transmon_surface17")
    aged = Drift({3: ParameterDrift()}, seed=1)(qs, H)
    assert aged == qs and hash(aged) == hash(qs) and aged.fingerprint == qs.fingerprint
    assert aged.calibration == qs.calibration and aged.as_dict() == qs.as_dict()
    assert aged.physical_qudits == qs.physical_qudits
    assert repr(aged) == (
        "<QuantumSystem transmon_surface17: 17 qudits D1-D9 X1-X4 Z1-Z4, 24 couplings, 2 GHz, "
        "at drift age 3600 s>"
    )
    # A system without drift has its calibrated values as true ones.
    assert qs.true_qudits is qs.physical_qudits and qs.true_couplings == qs.couplings
    # A system at an age gives another age from its own calibrated values.
    drift = Drift({3: {"frequency_hz": RandomWalk(1e4, per=H)}}, seed=2)
    assert drift(drift(qs, H), 2 * H).true_qudits == drift(qs, 2 * H).true_qudits
    # replace() makes a variant without an age.
    variant = aged.replace(layout=list(range(17)))
    assert variant.true_qudits is variant.physical_qudits


def test_programs_are_shared_and_bound_to_the_system_lowered_for():
    @pulse.kernel
    def pi(q):
        d = get_drive_line(q)
        drive(d, square(40, PI_AMP))

    twin = _target()
    drift = Drift({0: ParameterDrift()}, seed=0)
    qs, other = drift(twin, H), drift(twin, 2 * H)
    first = pi.lower(twin.qudits[0])
    aged = pi.lower(qs.qudits[0])
    assert pi.cache_info().compiled == 1
    assert first.quantum_system is twin and aged.quantum_system is qs
    assert pi.lower(other.qudits[0]).quantum_system is other
    assert pi.lower(twin.qudits[0]).quantum_system is twin
    assert pi.cache_info().compiled == 1
    assert aged.mlir() == first.mlir()
    assert aged.export_to_controller() == first.export_to_controller()
    assert aged.export_to_emulator() == first.export_to_emulator()

    @pulse.kernel
    def half(q):
        d = get_drive_line(q)
        drive(d, square(40, PI_AMP / 2))

    assert half.lower(qs.qudits[0]).quantum_system is qs
    assert half.lower(twin.qudits[0]).quantum_system is twin
    assert pulse.compile(half, quantum_system=qs).lower(qs.qudits[0]).quantum_system is qs


def test_a_quantum_system_of_one_qudit_says_qudit_in_its_repr():
    one = pulse.quantum_system("transmon_lattice:1")
    assert repr(one) == "<QuantumSystem transmon_lattice:1: 1 qudit Q0, 0 couplings, 2 GHz>"
    two = pulse.quantum_system("transmon_lattice:2")
    assert repr(two) == "<QuantumSystem transmon_lattice:2: 2 qudits Q0 Q1, 1 coupling, 2 GHz>"
    aged = Drift({0: ParameterDrift()}, seed=1)(one, H)
    assert repr(aged) == (
        "<QuantumSystem transmon_lattice:1: 1 qudit Q0, 0 couplings, 2 GHz, at drift age 3600 s>"
    )


def test_simulate_plays_the_true_values_and_moves_no_time():
    drift = Drift({0: {"frequency_hz": linear_hz}}, seed=0)
    calm = _target(t1_us=0.0)
    program = ramsey.lower(calm.qudits[0], 0.0)
    aged = drift(calm, 1 * pulse.s)  # 1 MHz off
    detuned = calm.replace(qudits=dict(aged.true_qudits))
    expected = pulse.simulate(program, levels=2, quantum_system=detuned).density_matrix
    for _ in range(2):
        at_age = pulse.simulate(program, levels=2, quantum_system=aged)
        np.testing.assert_allclose(at_age.density_matrix, expected, atol=1e-12)
    # A program compiled for the system at an age plays its true values too.
    own = pulse.simulate(ramsey.lower(aged.qudits[0], 0.0), levels=2, shots_count=10, seed=1)
    np.testing.assert_allclose(own.density_matrix, expected, atol=1e-12)
    resonant = pulse.simulate(program, levels=2).density_matrix
    assert abs(expected[1, 1] - resonant[1, 1]) > 0.1


def test_a_coupling_law_reaches_the_simulation():
    qs = _target(t1_us=0.0, qudit_count=2, coupled=True)

    @pulse.kernel
    def swap(a, b):
        d = get_drive_line(a)
        wait(get_drive_line(b), 40)
        drive(d, square(40, PI_AMP))
        wait(d, 200)

    program = swap.lower(qs.qudits[0], qs.qudits[1])
    stronger = Drift({(0, 1): {"strength_hz": lambda v, s, w: 4 * v}}, seed=0)(qs, H)
    assert stronger.true_couplings[0].strength_hz == 20e6
    expected = pulse.simulate(
        program, levels=2, quantum_system=qs.replace(couplings=[Coupling((0, 1), 20e6)])
    ).density_matrix
    stronger_rho = pulse.simulate(program, levels=2, quantum_system=stronger).density_matrix
    np.testing.assert_allclose(stronger_rho, expected, atol=1e-12)
    assert not np.allclose(
        stronger_rho, pulse.simulate(program, levels=2).density_matrix, atol=1e-6
    )


def test_a_drift_and_a_system_at_an_age_pickle():
    twin = _target()
    drift = Drift({0: {"frequency_hz": linear_hz, "t1_us": Telegraph(0.5, 1 * pulse.s)}}, seed=9)
    copy = pickle.loads(pickle.dumps(drift))
    assert copy == drift and copy.seed == 9
    assert copy(twin, 3 * pulse.s).true_qudits == drift(twin, 3 * pulse.s).true_qudits
    aged = drift(twin, 3 * pulse.s)
    program = rabi.lower(aged.qudits[0], 1.0)
    again, again_program = pickle.loads(pickle.dumps((aged, program)))
    assert again_program.quantum_system is again and again == aged
    assert again.true_qudits == aged.true_qudits
    assert repr(again) == repr(aged)
    calm = pickle.loads(pickle.dumps(rabi.lower(twin.qudits[0], 1.0)))
    assert calm.quantum_system.true_qudits is calm.quantum_system.physical_qudits


# ── The outcome probabilities against simulation ────────────────────────────


def test_the_outcome_probabilities_match_simulating_the_true_values():
    dev = _target()
    q = dev.qudits[0]
    detuned = dev.replace(
        qudits={0: dev.physical_qudits[0].replace(t1_us=8.0, frequency_hz=5e9 + 1e6)}
    )
    compiled_t1 = pulse.compile(t1_shot, quantum_system=dev)
    for wait_cycles in (0.0, 4000.0, 16000.0):
        result = pulse.simulate(
            compiled_t1.lower(q, wait_cycles),
            quantum_system=detuned.replace(
                qudits={0: detuned.physical_qudits[0].replace(frequency_hz=5e9)}
            ),
            dt_ns=1.0,
            levels=2,
        )
        p1 = {b.levels: b.probability for b in result.branches}.get((1,), 0.0)
        # The probability counts the wait; the pi pulse and readout add 40 ns.
        elapsed = wait_cycles / dev.clock_ghz + 40
        assert p1 == pytest.approx(cal.survival_probability(elapsed, 8.0), abs=0.03)
    # On resonance the amplitude scale stretches the rotation exactly.
    resonant = _target(t1_us=0.0)
    scale = 1.05
    overdriven = resonant.replace(
        qudits={
            0: resonant.physical_qudits[0].replace(
                drive=MicrowaveDrive(
                    amplitude_scale_rad_per_ns=scale * resonant.drive_amplitude_scale(0)
                )
            )
        }
    )
    compiled_rabi = pulse.compile(rabi, quantum_system=dev)
    for angle in (0.5, 1.0):
        result = pulse.simulate(compiled_rabi.lower(q, angle), quantum_system=overdriven, levels=2)
        assert result.density_matrix[1, 1].real == pytest.approx(
            cal.rabi_probability(math.pi * angle, scale), abs=1e-6
        )
    # Ramsey: the simulated sequence gives (1 + cos(2 pi d T - phase)) / 2,
    # which is the estimators' convention at phase pi - phase.
    offset = _target(t1_us=0.0)
    offset = offset.replace(qudits={0: offset.physical_qudits[0].replace(frequency_hz=5e9 + 1e6)})
    compiled_ramsey = pulse.compile(ramsey, quantum_system=dev)
    separation_ns = (400 + 40) / dev.clock_ghz
    for phase in (0.0, 1.0, 2.5):
        result = pulse.simulate(compiled_ramsey.lower(q, phase), quantum_system=offset, levels=2)
        expected = cal.ramsey_probability(separation_ns, math.pi - phase, 1e6)
        assert result.density_matrix[1, 1].real == pytest.approx(expected, abs=0.03)


def test_the_simulated_system_must_define_the_programs_qudits():
    dev = _target()
    lowered = pulse.compile(rabi, quantum_system=dev).lower(dev.qudits[0], 1.0)
    empty = pulse.quantum_system(name="none", qudits={})
    with pytest.raises(ValueError, match="does not define qudits"):
        pulse.simulate(lowered, quantum_system=empty, levels=2)
    with pytest.raises(TypeError, match="quantum_system must be a QuantumSystem"):
        pulse.simulate(lowered, quantum_system="transmon_surface17", levels=2)


# ── A frozen value, couplings by their pair, long ages ───────────────────────


def test_a_coupling_named_in_both_orders_is_refused_and_either_order_is_one_history():
    law = OrnsteinUhlenbeck(5e4, H)
    with pytest.raises(ValueError, match=r"names the coupling of qudits 0 and 1 twice"):
        Drift({(0, 1): {"strength_hz": law}, (1, 0): {"strength_hz": law}})
    qs = _target(qudit_count=2, coupled=True)
    one = Drift({(0, 1): {"strength_hz": law}}, seed=3)(qs, H).true_couplings
    other = Drift({(1, 0): {"strength_hz": law}}, seed=3)(qs, H).true_couplings
    assert one == other and one[0].strength_hz != 5e6


def test_a_drift_is_frozen():
    inner = {"frequency_hz": RandomWalk(1e3, per=H)}
    laws = {0: inner}
    drift = Drift(laws, seed=1)
    inner["t1_us"] = LogWalk(1.0, per=1 * pulse.s)
    laws[1] = {"frequency_hz": RandomWalk(1e3, per=H)}
    qs = _target(qudit_count=2)
    copy = pickle.loads(pickle.dumps(drift))
    assert copy == drift and set(drift.laws) == {0} and set(drift.laws[0]) == {"frequency_hz"}
    for each in (drift, copy):
        aged = each(qs, 1 * pulse.s)
        assert aged.true_qudits[0].t1_us == 20.0 and aged.true_qudits[1] == qs.physical_qudits[1]
    assert copy(qs, H).true_qudits == drift(qs, H).true_qudits
    with pytest.raises(AttributeError):
        drift.seed = 99
    with pytest.raises(TypeError):
        drift.laws[0]["t1_us"] = LogWalk(1.0, per=H)


@pytest.mark.parametrize(
    ("law", "field", "age"),
    [
        (OrnsteinUhlenbeck(1e3, 1 * pulse.ms), "frequency_hz", H),
        (RandomWalk(1e3, per=1 * pulse.s), "frequency_hz", 24 * H),
        (Telegraph(0.5, 1 * pulse.ms), "t1_us", H),
    ],
    ids=["OrnsteinUhlenbeck", "RandomWalk", "Telegraph"],
)
def test_an_age_far_past_a_laws_time_scale_is_quick(law, field, age):
    import time

    qs = _target()
    drift = Drift({0: {field: law}}, seed=0)
    started = time.perf_counter()
    first = getattr(drift(qs, age).true_qudits[0], field)
    getattr(drift(qs, age * 1.0001).true_qudits[0], field)
    # An hour of a millisecond process, or a day of a walk, in well under a second.
    assert time.perf_counter() - started < 2.0
    assert first == getattr(Drift({0: {field: law}}, seed=0)(qs, age).true_qudits[0], field)


def test_a_law_of_ones_own_cannot_read_its_path_before_age_0():
    drift = Drift({0: {"frequency_hz": lambda v, s, w: v + 1e3 * w(s - 5)}}, seed=0)
    qs = _target()
    for age in (1 * pulse.s, 100 * pulse.s, 1 * pulse.s):
        if age == 100 * pulse.s:
            assert drift(qs, age).true_qudits[0].frequency_hz != 5e9
            continue
        with pytest.raises(ValueError, match=r"w\(t\) is the path at an age of 0 or more"):
            drift(qs, age)


def _own_rate(v, s, w):
    return v + 1e-3 * w(s)


@pytest.mark.parametrize(
    ("law", "field"),
    [
        (OrnsteinUhlenbeck(1e3, 1 * pulse.ms), "frequency_hz"),
        (RandomWalk(1e3, per=1 * pulse.ms), "frequency_hz"),
        (LogWalk(0.01, per=1 * pulse.ms), "t1_us"),
        (ConstantRate(1.0, per=1 * pulse.s), "frequency_hz"),
        (Telegraph(0.5, 1 * pulse.ms), "t1_us"),
        (_own_rate, "frequency_hz"),
    ],
    ids=["OrnsteinUhlenbeck", "RandomWalk", "LogWalk", "ConstantRate", "Telegraph", "own"],
)
def test_reads_at_increasing_ages_all_give_values(law, field):
    qs = _target()
    drift = Drift({0: {field: law}}, seed=0)
    # Ages from a millisecond to a day, each read after the ones before it,
    # and the pairs whose second read once fell past the grid's last block.
    ages = [*np.geomspace(1e-3, 86400.0, 2000), 5014.5, 8520.7, 20055.0, 34079.7]
    values = [getattr(drift(qs, a * pulse.s).true_qudits[0], field) for a in sorted(ages)]
    assert all(math.isfinite(v) for v in values)
    # The same values as a fresh drift reading each age alone.
    for age in (5014.5, 34079.7):
        fresh = Drift({0: {field: law}}, seed=0)
        alone = getattr(fresh(qs, age * pulse.s).true_qudits[0], field)
        assert alone == values[sorted(ages).index(age)]


def test_a_telegraph_with_a_microsecond_dwell_reads_an_hour_quickly():
    import time

    qs = _target()
    drift = Drift({0: {"t1_us": Telegraph(0.5, 1 * pulse.us)}}, seed=0)
    started = time.perf_counter()
    drift(qs, H)
    drift(qs, H * 1.0001)
    assert time.perf_counter() - started < 2.0


class _Locked:
    """A law of one's own that holds a lock: it cannot be copied."""

    def __init__(self):
        import threading

        self.lock = threading.Lock()

    def __call__(self, calibrated, seconds, w):
        return calibrated + 1e3 * w(seconds)


def test_a_law_of_ones_own_is_held_as_given():
    law = _Locked()
    drift = Drift({0: {"frequency_hz": law}}, seed=0)
    assert drift.laws[0]["frequency_hz"] is law
    assert drift(_target(), H).true_qudits[0].frequency_hz != 5e9


def test_the_numbers_of_different_purposes_come_from_separate_streams():
    from cudaq_pulse.quantum_systems import drift as module

    key = module._key(0, (0, "frequency_hz"))
    grid = set(module._generator(key, module._GRID, 0).standard_normal(256))
    grid |= set(module._generator(key, module._GRID, 1).standard_normal(256))
    purposes = (module._BRIDGE, module._SWITCHES, module._RATE, module._POSITIONS, module._SPLIT)
    for purpose in purposes:
        for first in range(3):
            assert module._generator(key, purpose, first).standard_normal() not in grid
