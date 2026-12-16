# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A static pair term between named levels: ``ResidualZZ(qudits, rate_hz,
levels=(i, j))`` adds 2 pi rate |i><i| (x) |j><j|, where the term without
``levels`` adds 2 pi rate n_a n_b.

Closed forms, on two qutrits at rate V for a time T, each pair state |i, j>
seen against |0, 0>:

- idle: |i, j> gains the phase -2 pi V T i j from the term without levels,
  and -2 pi V T from levels (2, 2) for |2, 2> only;
- both qudits driven on their 1-2 transition from |1, 1>, each with the
  coupling s A / sqrt 2 between |1> and |2> (the ladder's sqrt 2 of the 1-2
  matrix element): |1, 1> couples to (|1, 2> + |2, 1>) / sqrt 2 with g = s A,
  and that state to |2, 2> with g again. Levels (2, 2) at 2 pi V >> g shift
  |2, 2> alone: the pair turns at the collective rate, P(1, 1) =
  cos^2(g T), and |2, 2> holds at most 4 (g / 2 pi V)^2. Without a term each
  qudit turns on its own, P(2, 2) = sin^4(sqrt 2 g T / 2); the term without
  levels also moves |1, 2> and |2, 1> by 2 pi V, and |1, 1> stays.
"""

import copy
import dataclasses
import json
import math
import pickle

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.quantum_systems import (
    Drive,
    MicrowaveDrive,
    PhysicalQudit,
    ReadoutCrosstalk,
    ResidualZZ,
)

V_HZ = 1.0e6
T_NS = 100.0
D = 3


def _system(residual_zz=(), *, alpha_hz=-200.0e6, name="pair"):
    return pulse.quantum_system(
        name=name,
        qudits={
            q: PhysicalQudit(
                q,
                5.0e9 + 0.3e9 * q,
                0.0,
                0.0,
                anharmonicity_hz=alpha_hz,
                drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
            )
            for q in range(2)
        },
        residual_zz=list(residual_zz),
    )


@pulse.kernel
def _idle(a, b):
    wait(get_drive_line(a), 200)
    wait(get_drive_line(b), 200)


def _rho(system, kernel, *, levels=D, **options):
    lowered = pulse.compile(kernel, quantum_system=system).lower(*system.qudits)
    return pulse.simulate(lowered, levels=levels, **options).density_matrix


def _idle_phases(residual_zz):
    """The phase each |i, j> gains against |0, 0> from *residual_zz* over T_NS,
    in units of -2 pi V T, by [i][j]; qudit a is the least significant digit."""
    psi = np.full(D * D, 1.0 / D, dtype=complex)
    base = _rho(_system(), _idle, initial_state=psi, t_end=T_NS)
    with_term = _rho(_system(residual_zz), _idle, initial_state=psi, t_end=T_NS)
    unit = -2.0 * math.pi * V_HZ * T_NS * 1e-9
    return np.array(
        [
            [np.angle(with_term[i + D * j, 0] / base[i + D * j, 0]) / unit for j in range(D)]
            for i in range(D)
        ]
    )


@pytest.mark.level0
def test_levels_2_2_move_the_pair_state_2_2_only_where_the_default_moves_i_j():
    default = _idle_phases([ResidualZZ((0, 1), V_HZ)])
    np.testing.assert_allclose(default, [[0, 0, 0], [0, 1, 2], [0, 2, 4]], atol=1e-6)
    named = _idle_phases([ResidualZZ((0, 1), V_HZ, levels=(2, 2))])
    np.testing.assert_allclose(named, [[0, 0, 0], [0, 0, 0], [0, 0, 1]], atol=1e-6)
    # Levels name each qudit's in the order of qudits; entries of one pair add.
    np.testing.assert_allclose(
        _idle_phases([ResidualZZ((1, 0), V_HZ, levels=(1, 2))]),
        [[0, 0, 0], [0, 0, 0], [0, 1, 0]],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        _idle_phases([ResidualZZ((0, 1), V_HZ), ResidualZZ((0, 1), -V_HZ, levels=(2, 2))]),
        [[0, 0, 0], [0, 1, 2], [0, 2, 3]],
        atol=1e-6,
    )


# g = s A = 2 pi 2 MHz: |1, 1> reaches the symmetric state at g T = pi / 2.
_G = 2.0 * math.pi * 2.0e6 * 1e-9
_RABI_CYCLES = 250  # 125 ns at the 2 GHz clock
_BLOCK_HZ = 200.0e6


@pulse.kernel
def _both_on_1_2(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    drive(da, square(_RABI_CYCLES, _G), tone=da.tones[(1, 2)])
    drive(db, square(_RABI_CYCLES, _G), tone=db.tones[(1, 2)])


def _rabi_populations(residual_zz):
    psi = np.zeros(D * D, dtype=complex)
    psi[1 + D * 1] = 1.0
    # An anharmonicity far beyond g keeps level 0 out of the 1-2 drive; the
    # drive term then turns at 1 GHz rotating with each qudit, which a step of
    # 5 ps follows to 1e-5 here (the default step does not).
    rho = _rho(
        _system(residual_zz, alpha_hz=-1.0e9),
        _both_on_1_2,
        initial_state=psi,
        dt_ns=0.005,
    )
    p = np.real(np.diag(rho))
    return p[1 + D * 1], p[1 + D * 2] + p[2 + D * 1], p[2 + D * 2]


def test_levels_2_2_block_the_second_excitation_and_the_pair_turns_at_the_collective_rate():
    t = _RABI_CYCLES / 2.0
    p11, p_one, p22 = _rabi_populations([ResidualZZ((0, 1), _BLOCK_HZ, levels=(2, 2))])
    delta = 2.0 * math.pi * _BLOCK_HZ * 1e-9
    # The three pair states |1, 1>, the symmetric one and |2, 2>, exactly.
    h = np.array([[0.0, _G, 0.0], [_G, 0.0, _G], [0.0, _G, delta]])
    w, u = np.linalg.eigh(h)
    reduced = np.abs(u @ (np.exp(-1j * w * t) * u[0].conj())) ** 2
    np.testing.assert_allclose([p11, p_one, p22], reduced, atol=2e-4)
    assert p11 == pytest.approx(math.cos(_G * t) ** 2, abs=1e-3)
    assert p22 <= 4.0 * (_G / delta) ** 2
    # Without a term, each qudit turns on its own: P(2, 2) = sin^4.
    _, _, free22 = _rabi_populations([])
    assert free22 == pytest.approx(math.sin(math.sqrt(2.0) * _G * t / 2.0) ** 4, abs=1e-3)
    # The term without levels detunes |1, 1> -> |1, 2> as well: |1, 1> stays.
    held11, _, _ = _rabi_populations([ResidualZZ((0, 1), _BLOCK_HZ)])
    assert held11 >= 1.0 - 4.0 * (_G / delta) ** 2


@pulse.kernel
def _ramsey_pair(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    drive(da, gaussian(40, 0.06, 10))
    drive(db, gaussian(40, 0.06, 10))
    wait(da, 400)
    wait(db, 400)
    drive(da, gaussian(40, 0.06, 10))
    drive(db, gaussian(40, 0.06, 10))


def test_levels_1_1_on_two_level_qudits_is_the_default_term_bit_for_bit():
    # |1><1| of a two-level qudit is its number operator: the same lowering.
    default = _rho(_system([ResidualZZ((0, 1), V_HZ)]), _ramsey_pair, levels=2)
    named = _rho(_system([ResidualZZ((0, 1), V_HZ, levels=(1, 1))]), _ramsey_pair, levels=2)
    assert np.array_equal(default, named)
    assert not np.array_equal(default, _rho(_system(), _ramsey_pair, levels=2))


def test_a_level_the_simulation_does_not_keep_is_refused_by_name():
    system = _system([ResidualZZ((0, 1), V_HZ), ResidualZZ((1, 0), V_HZ, levels=(2, 1))])
    with pytest.raises(pulse.InvalidValueError) as raised:
        _rho(system, _idle, levels={0: 3, 1: 2}, t_end=10.0)
    assert str(raised.value) == (
        "residual_zz[1] of 'pair' couples level 2 of qudit 1, which is simulated with "
        "2 levels; simulate it with levels={1: 3} or more"
    )
    # Level 1 of qudit 0 is kept by two levels.
    _rho(system, _idle, levels={0: 2, 1: 3}, t_end=10.0)


@pytest.mark.gpu
def test_the_gpu_path_lowers_levels_as_the_cpu_path():
    psi = np.full(D * D, 1.0 / D, dtype=complex)
    system = _system([ResidualZZ((0, 1), V_HZ, levels=(2, 2))])
    cpu = _rho(system, _idle, initial_state=psi, t_end=T_NS)
    gpu = _rho(system, _idle, initial_state=psi, t_end=T_NS, backend="gpu")
    np.testing.assert_allclose(gpu, cpu, atol=1e-6)


def test_an_entry_without_levels_is_built_compared_and_pickled_as_before():
    plain = ResidualZZ([0, 1], 4.5e4)
    assert plain.levels is None and type(plain) is ResidualZZ
    assert repr(plain) == "ResidualZZ(qudits=(0, 1), rate_hz=45000.0)"
    assert [f.name for f in dataclasses.fields(plain)] == ["qudits", "rate_hz"]
    assert vars(plain) == {"qudits": (0, 1), "rate_hz": 4.5e4}
    assert b"levels" not in pickle.dumps(plain)
    assert pickle.loads(pickle.dumps(plain)) == plain
    with pytest.raises(dataclasses.FrozenInstanceError):
        plain.rate_hz = 1.0  # type: ignore[misc]


def test_an_entry_with_levels_keeps_them_through_copies():
    named = ResidualZZ((0, 1), 1.0e6, levels=[2, 2])
    assert isinstance(named, ResidualZZ) and named.levels == (2, 2)
    assert repr(named) == "ResidualZZ(qudits=(0, 1), rate_hz=1000000.0, levels=(2, 2))"
    assert named == ResidualZZ((0, 1), 1.0e6, levels=(2, 2))
    assert hash(named) == hash(ResidualZZ((0, 1), 1.0e6, levels=(2, 2)))
    assert named != ResidualZZ((0, 1), 1.0e6) and named != ResidualZZ((0, 1), 1.0e6, levels=(1, 2))
    for again in (
        pickle.loads(pickle.dumps(named)),
        copy.copy(named),
        copy.deepcopy(named),
        dataclasses.replace(named, rate_hz=1.0e6),
    ):
        assert again == named and again.levels == (2, 2)
    assert dataclasses.replace(named, levels=[1, 1]).levels == (1, 1)
    with pytest.raises(pulse.InvalidTypeError, match="one level of each of the two qudits"):
        dataclasses.replace(named, levels=(1,))
    assert dataclasses.replace(ResidualZZ((0, 1), 1.0), levels=(2, 2)).levels == (2, 2)
    assert dataclasses.asdict(named) == {"qudits": (0, 1), "rate_hz": 1.0e6, "levels": (2, 2)}
    with pytest.raises(dataclasses.FrozenInstanceError):
        named.levels = (1, 1)  # type: ignore[misc]


@pytest.mark.parametrize(
    ("levels", "error", "message"),
    [
        ((2,), pulse.InvalidTypeError, "one level of each of the two qudits"),
        ((2, 2, 2), pulse.InvalidTypeError, "one level of each of the two qudits"),
        ("22", pulse.InvalidTypeError, "one level of each of the two qudits"),
        (2, pulse.InvalidTypeError, "one level of each of the two qudits"),
        ((True, 2), pulse.InvalidTypeError, "one level of each of the two qudits"),
        ((2.0, 2), pulse.InvalidTypeError, "one level of each of the two qudits"),
        ((2, -1), pulse.InvalidValueError, "level -1; a level is 0 or more"),
    ],
)
def test_levels_name_one_level_of_each_qudit(levels, error, message):
    with pytest.raises(error, match=message):
        ResidualZZ((0, 1), 1.0e6, levels=levels)


def test_a_pair_has_one_entry_without_levels_and_one_for_each_pair_of_levels():
    _system([ResidualZZ((0, 1), 4.0e4), ResidualZZ((1, 0), 1.0e6, levels=(2, 2))])
    _system([ResidualZZ((0, 1), 1.0e6, levels=(2, 1)), ResidualZZ((0, 1), 1.0e6, levels=(1, 2))])
    with pytest.raises(pulse.QuantumSystemDefinitionError) as raised:
        _system(
            [ResidualZZ((0, 1), 1.0e6, levels=(2, 1)), ResidualZZ((1, 0), 2.0e6, levels=(1, 2))]
        )
    (problem,) = raised.value.problems
    assert problem.path == "residual_zz[1].qudits"
    assert problem.message == "names the same pair of qudits and levels as residual_zz[0]"
    assert problem.fix == (
        "give each pair of levels one residual ZZ entry; (1, 0) at levels (1, 2) "
        "and (0, 1) at levels (2, 1) are the same"
    )


def test_a_system_file_writes_levels_only_for_an_entry_that_names_them():
    plain = _system([ResidualZZ((0, 1), 4.0e4)])
    both = _system([ResidualZZ((0, 1), 4.0e4), ResidualZZ((0, 1), 1.0e6, levels=(2, 2))])
    entries = both.as_dict()["residual_zz"]
    assert entries == [
        {"qudits": [0, 1], "rate_hz": 4.0e4},
        {"qudits": [0, 1], "rate_hz": 1.0e6, "levels": [2, 2]},
    ]
    assert plain.as_dict()["residual_zz"] == entries[:1]
    again = pulse.QuantumSystem.from_dict(json.loads(json.dumps(both.as_dict())))
    assert again == both and again.fingerprint == both.fingerprint
    assert again.residual_zz[1].levels == (2, 2)
    # The levels are part of what the system is.
    other = _system([ResidualZZ((0, 1), 4.0e4), ResidualZZ((0, 1), 1.0e6, levels=(1, 2))])
    assert len({plain.fingerprint, both.fingerprint, other.fingerprint}) == 3
    data = plain.as_dict()
    data["residual_zz"] = [{"qudits": [0, 1], "rate_hz": 1.0, "levels": [2]}]
    with pytest.raises(pulse.QuantumSystemDefinitionError) as raised:
        pulse.QuantumSystem.from_dict(data)
    (problem,) = raised.value.problems
    assert problem.path == "residual_zz[0]"
    assert "levels must name one level of each of the two qudits" in problem.message


def test_a_system_with_levels_keeps_them_through_pickles_and_its_variants():
    named = _system([ResidualZZ((0, 1), 4.0e4), ResidualZZ((0, 1), 1.0e6, levels=(2, 2))])
    plain = _system([ResidualZZ((0, 1), 4.0e4)])
    again = pickle.loads(pickle.dumps(named))
    assert again == named and again.fingerprint == named.fingerprint
    assert again.residual_zz[1].levels == (2, 2)
    # A plain system's description is main's class; one that names levels is not.
    assert type(plain._description) is type(_system()._description)
    assert type(named._description) is not type(plain._description)
    # With readout crosstalk, whose description writes its own part of the
    # fingerprint: the levels still count.
    crosstalk = [ReadoutCrosstalk(resonator_of=0, qudit=1, chi_hz=-2.0e4)]
    crossed = named.replace(readout_crosstalk=crosstalk)
    other = _system([ResidualZZ((0, 1), 4.0e4), ResidualZZ((0, 1), 1.0e6, levels=(1, 2))])
    assert crossed.residual_zz[1].levels == (2, 2) and crossed.readout_crosstalk
    assert crossed.fingerprint != named.fingerprint
    assert crossed.fingerprint != other.replace(readout_crosstalk=crosstalk).fingerprint
    again = pickle.loads(pickle.dumps(crossed))
    assert again == crossed and again.fingerprint == crossed.fingerprint

    # Qudits that give no frequencies: the description changes class after
    # the entries are checked and keeps the levels.
    def carriers(residual_zz):
        return pulse.quantum_system(
            name="carriers",
            qudits={
                q: PhysicalQudit(q, None, 0.0, 0.0, drive=Drive(amplitude_scale_rad_per_ns=1.0))
                for q in range(2)
            },
            residual_zz=residual_zz,
        )

    own = carriers([ResidualZZ((0, 1), 1.0e6, levels=(1, 1))])
    own_plain = carriers([ResidualZZ((0, 1), 1.0e6)])
    assert own.frequency_frame == own_plain.frequency_frame == "own_carrier"
    assert own.fingerprint != own_plain.fingerprint
    assert own.as_dict()["residual_zz"] == [{"qudits": [0, 1], "rate_hz": 1.0e6, "levels": [1, 1]}]
    assert pulse.QuantumSystem.from_dict(own.as_dict()).fingerprint == own.fingerprint
