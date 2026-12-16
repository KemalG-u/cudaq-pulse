# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck %s

# A coupling line's pump tone changed in an arm of a branch on a readout is
# changed where the next pump starts: once the outcome is usable, on the
# line's own timestep or its controller's grid, then later by its delay.
# Without a measurement, a change nothing follows is made where the wait
# ends, and a change in each round of a loop where the round's sync frees
# the line, kept or written out. Replaces these tests of
# tests/test_tone_change_after_feedback_latency.py:
# test_a_pump_tone_change_in_an_arm_starts_where_the_next_pump_does,
# test_a_pump_tone_change_nothing_follows_is_made_where_the_wait_ends,
# test_a_pump_tone_change_in_each_round_is_made_where_the_next_pump_starts.

import math

import cudaq_pulse as pulse
from cudaq_pulse import Controller, ControlSystem
from cudaq_pulse.controller import CouplingLine
from cudaq_pulse.quantum_systems import Coupling, OscillatorModel, PhysicalQudit

POLICIES = ["asap", "alap", "rcp", "alap_rcp"]


def _two_photon(a, b):
    return a @ a @ b.conj().T


def _linear_pump(amplitude):
    return 2.0e6 * amplitude


def _pumped(name, delay_ns=0.0, steps=None, controller_steps=1):
    own = {"cycles_per_timestep": steps} if steps else {}
    controller = Controller(
        drive_lines=[0, 1],
        readout_lines=[0, 1],
        feedback_latency_cycles=30,
        cycles_per_timestep=controller_steps,
    ).with_coupling_lines([CouplingLine((0, 1), delay_ns=delay_ns, **own)])
    return pulse.quantum_system(
        name=name,
        qudits={
            0: PhysicalQudit(0, 5.0e9, 50.0, 30.0, anharmonicity_hz=None),
            1: PhysicalQudit(1, 8.0e9, 50.0, 30.0, anharmonicity_hz=None),
        },
        couplings=[Coupling((0, 1), 0.0, operator=_two_photon, control=_linear_pump)],
        model=OscillatorModel(levels={0: 4, 1: 3}),
        control_system=ControlSystem(controllers=[controller]),
    )


def _lowered(kernel, qpu, policy, **options):
    return pulse.compile(kernel, quantum_system=qpu, schedule=policy, **options).lower(
        qpu.qudits[0], qpu.qudits[1]
    )


def _pumps(lowered):
    coupling = [row.index for row in lowered.lines if row.role == "coupling"]
    return sorted(
        e.start_cycles for e in lowered.schedule if e.kind == "drive" and e.line in coupling
    )


def _no_phase(phase):
    return abs(math.remainder(phase, 2 * math.pi)) <= 1e-12


@pulse.kernel
def pump_retuned_in_the_arm(a, b):
    c = get_coupling_line(a, b)
    r = get_readout_line(a)
    drive(c, square(16, 0.1), tone=c.tone)
    sync(c, r)
    if readout(r, square(400, 0.05)):
        shift_frequency(c.tone, 1.0e5)
        drive(c, square(16, 0.1), tone=c.tone)


@pulse.kernel
def pump_retuned_before_the_next_pump(a, b):
    c = get_coupling_line(a, b)
    r = get_readout_line(a)
    drive(c, square(16, 0.1), tone=c.tone)
    sync(c, r)
    if readout(r, square(400, 0.05)):
        shift_frequency(c.tone, 1.0e5)
    drive(c, square(16, 0.1), tone=c.tone)


# Every readout ends at 416, the outcome usable at 446; the change and the
# next pump are made at 446, later on the line's grid and by its delay.
COUPLING_LINES = {
    "plain": lambda: _pumped("tone_latency_pump"),
    # 3 ns: 6 cycles of delay, 452.
    "delay": lambda: _pumped("tone_latency_pump_delay", delay_ns=3.0),
    # Its own timestep of 8: 448.
    "own_grid": lambda: _pumped("tone_latency_pump_grid", steps=8),
    # Its own timestep of 8 and 8 ns (16 cycles) of delay: 464.
    "own_grid_delay": lambda: _pumped("tone_latency_pump_grid_delay", delay_ns=8.0, steps=8),
    # Its controller's grid of 8 and 16 cycles of delay: 464.
    "controller_grid_delay": lambda: _pumped(
        "tone_latency_pump_ctrl_delay", delay_ns=8.0, controller_steps=8
    ),
}

for case, make in COUPLING_LINES.items():
    for kernel in (pump_retuned_in_the_arm, pump_retuned_before_the_next_pump):
        for policy in POLICIES:
            print(f"// CASE: {case} {kernel.__name__} (policy={policy})")
            lowered = _lowered(kernel, make(), policy)
            print(lowered.mlir())
            pumps = _pumps(lowered)
            # The second pump plays the new frequency from its start, with
            # no phase gained at it before.
            drives, _ = lowered._concrete().drive_frames([], 1)
            [(_, _, _, before, _)] = [d for d in drives if d[2] == pumps[0]]
            [(_, _, _, frequency, phase)] = [d for d in drives if d[2] == pumps[-1]]
            retuned = math.isclose(frequency, before + 1.0e5, rel_tol=1e-6)
            print(f"second pump retuned, no phase gained: {retuned and _no_phase(phase)}")


@pulse.kernel
def pump_retuned_with_nothing_after(a, b):
    c = get_coupling_line(a, b)
    drive(c, square(16, 0.1), tone=c.tone)
    wait(c, 96)
    shift_frequency(c.tone, 1.0e5)


@pulse.kernel
def pump_retuned_in_each_round(a, b):
    c = get_coupling_line(a, b)
    d = get_drive_line(a)
    for _ in range(3):
        drive(d, square(48, 0.1))
        drive(c, square(16, 0.1), tone=c.tone)
        sync(c, d)
        shift_frequency(c.tone, 1.0e5)
    drive(c, square(16, 0.1), tone=c.tone)


UNMEASURED_PUMPS = {
    "plain": lambda: _pumped("tone_latency_pump"),
    "delay": lambda: _pumped("tone_latency_pump_delay", delay_ns=3.0),
    "own_grid": lambda: _pumped("tone_latency_pump_grid", steps=8),
}

# A change nothing follows is made where the wait after the pump ends.
for case, make in UNMEASURED_PUMPS.items():
    for policy in POLICIES:
        for threshold in (0, 10**6):
            print(f"// CASE: {case} nothing after (policy={policy}, threshold={threshold})")
            print(
                _lowered(
                    pump_retuned_with_nothing_after, make(), policy, unroll_threshold=threshold
                ).mlir()
            )

# Each round's change where its sync frees the coupling line: the end of
# the round's 48-cycle drive, no later than the next pump. The kept loop
# makes them at the same times: its pumps play the same frequencies with
# the same phases.
for case in ("plain", "own_grid"):
    for policy in POLICIES:
        qpu = UNMEASURED_PUMPS[case]()
        kept, written_out = (
            _lowered(pump_retuned_in_each_round, qpu, policy, unroll_threshold=threshold)
            for threshold in (0, 10**6)
        )
        print(f"// CASE: {case} each round written out (policy={policy})")
        print(written_out.mlir())
        print(f"// CASE: {case} each round kept (policy={policy})")
        print(kept.mlir())
        print(f"kept pumps as written out: {_pumps(kept) == _pumps(written_out)}")
        frames = [
            sorted(f[2:] for f in p._concrete().drive_frames([], 1)[0]) for p in (kept, written_out)
        ]
        same = [s for s, _, _ in frames[0]] == [s for s, _, _ in frames[1]] and all(
            math.isclose(f0, f1, rel_tol=1e-6) and abs(math.remainder(p0 - p1, 2 * math.pi)) <= 1e-9
            for (_, f0, p0), (_, f1, p1) in zip(*frames, strict=True)
        )
        print(f"kept frames as written out: {same}")

# CHECK-LABEL: // CASE: plain pump_retuned_in_the_arm (policy=asap)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 446 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 446 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: plain pump_retuned_in_the_arm (policy=alap)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 446 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 446 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: plain pump_retuned_in_the_arm (policy=rcp)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 446 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 446 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: plain pump_retuned_in_the_arm (policy=alap_rcp)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 446 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 446 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: plain pump_retuned_before_the_next_pump (policy=asap)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 446 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 446 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: plain pump_retuned_before_the_next_pump (policy=alap)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 446 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 446 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: plain pump_retuned_before_the_next_pump (policy=rcp)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 446 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 446 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: plain pump_retuned_before_the_next_pump (policy=alap_rcp)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 446 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 446 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: delay pump_retuned_in_the_arm (policy=asap)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 452 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 452 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: delay pump_retuned_in_the_arm (policy=alap)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 452 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 452 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: delay pump_retuned_in_the_arm (policy=rcp)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 452 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 452 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: delay pump_retuned_in_the_arm (policy=alap_rcp)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 452 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 452 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: delay pump_retuned_before_the_next_pump (policy=asap)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 452 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 452 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: delay pump_retuned_before_the_next_pump (policy=alap)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 452 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 452 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: delay pump_retuned_before_the_next_pump (policy=rcp)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 452 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 452 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: delay pump_retuned_before_the_next_pump (policy=alap_rcp)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 452 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 452 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: own_grid pump_retuned_in_the_arm (policy=asap)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 448 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 448 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: own_grid pump_retuned_in_the_arm (policy=alap)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 448 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 448 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: own_grid pump_retuned_in_the_arm (policy=rcp)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 448 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 448 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: own_grid pump_retuned_in_the_arm (policy=alap_rcp)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 448 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 448 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: own_grid pump_retuned_before_the_next_pump (policy=asap)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 448 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 448 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: own_grid pump_retuned_before_the_next_pump (policy=alap)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 448 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 448 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: own_grid pump_retuned_before_the_next_pump (policy=rcp)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 448 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 448 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: own_grid pump_retuned_before_the_next_pump (policy=alap_rcp)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 448 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 448 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: own_grid_delay pump_retuned_in_the_arm (policy=asap)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 464 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 464 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: own_grid_delay pump_retuned_in_the_arm (policy=alap)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 464 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 464 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: own_grid_delay pump_retuned_in_the_arm (policy=rcp)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 464 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 464 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: own_grid_delay pump_retuned_in_the_arm (policy=alap_rcp)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 464 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 464 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: own_grid_delay pump_retuned_before_the_next_pump (policy=asap)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 464 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 464 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: own_grid_delay pump_retuned_before_the_next_pump (policy=alap)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 464 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 464 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: own_grid_delay pump_retuned_before_the_next_pump (policy=rcp)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 464 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 464 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: own_grid_delay pump_retuned_before_the_next_pump (policy=alap_rcp)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 464 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 464 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: controller_grid_delay pump_retuned_in_the_arm (policy=asap)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 464 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 464 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: controller_grid_delay pump_retuned_in_the_arm (policy=alap)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 464 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 464 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: controller_grid_delay pump_retuned_in_the_arm (policy=rcp)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 464 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 464 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: controller_grid_delay pump_retuned_in_the_arm (policy=alap_rcp)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 464 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 464 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: controller_grid_delay pump_retuned_before_the_next_pump (policy=asap)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 464 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 464 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: controller_grid_delay pump_retuned_before_the_next_pump (policy=alap)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 464 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 464 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: controller_grid_delay pump_retuned_before_the_next_pump (policy=rcp)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 464 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 464 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: controller_grid_delay pump_retuned_before_the_next_pump (policy=alap_rcp)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 464 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       = pulse.drive %{{.*}} start_cycles = 464 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |pulse.unplaced}}
# CHECK:       second pump retuned, no phase gained: True

# CHECK-LABEL: // CASE: plain nothing after (policy=asap, threshold=0)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.drive %{{.*}} start_cycles = [[#FIRST:]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = [[#FIRST+112]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}

# CHECK-LABEL: // CASE: plain nothing after (policy=asap, threshold=1000000)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.drive %{{.*}} start_cycles = [[#FIRST:]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = [[#FIRST+112]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}

# CHECK-LABEL: // CASE: plain nothing after (policy=alap, threshold=0)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.drive %{{.*}} start_cycles = [[#FIRST:]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = [[#FIRST+112]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}

# CHECK-LABEL: // CASE: plain nothing after (policy=alap, threshold=1000000)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.drive %{{.*}} start_cycles = [[#FIRST:]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = [[#FIRST+112]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}

# CHECK-LABEL: // CASE: plain nothing after (policy=rcp, threshold=0)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.drive %{{.*}} start_cycles = [[#FIRST:]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = [[#FIRST+112]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}

# CHECK-LABEL: // CASE: plain nothing after (policy=rcp, threshold=1000000)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.drive %{{.*}} start_cycles = [[#FIRST:]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = [[#FIRST+112]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}

# CHECK-LABEL: // CASE: plain nothing after (policy=alap_rcp, threshold=0)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.drive %{{.*}} start_cycles = [[#FIRST:]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = [[#FIRST+112]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}

# CHECK-LABEL: // CASE: plain nothing after (policy=alap_rcp, threshold=1000000)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.drive %{{.*}} start_cycles = [[#FIRST:]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = [[#FIRST+112]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}

# CHECK-LABEL: // CASE: delay nothing after (policy=asap, threshold=0)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.drive %{{.*}} start_cycles = [[#FIRST:]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = [[#FIRST+112]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}

# CHECK-LABEL: // CASE: delay nothing after (policy=asap, threshold=1000000)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.drive %{{.*}} start_cycles = [[#FIRST:]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = [[#FIRST+112]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}

# CHECK-LABEL: // CASE: delay nothing after (policy=alap, threshold=0)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.drive %{{.*}} start_cycles = [[#FIRST:]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = [[#FIRST+112]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}

# CHECK-LABEL: // CASE: delay nothing after (policy=alap, threshold=1000000)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.drive %{{.*}} start_cycles = [[#FIRST:]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = [[#FIRST+112]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}

# CHECK-LABEL: // CASE: delay nothing after (policy=rcp, threshold=0)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.drive %{{.*}} start_cycles = [[#FIRST:]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = [[#FIRST+112]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}

# CHECK-LABEL: // CASE: delay nothing after (policy=rcp, threshold=1000000)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.drive %{{.*}} start_cycles = [[#FIRST:]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = [[#FIRST+112]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}

# CHECK-LABEL: // CASE: delay nothing after (policy=alap_rcp, threshold=0)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.drive %{{.*}} start_cycles = [[#FIRST:]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = [[#FIRST+112]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}

# CHECK-LABEL: // CASE: delay nothing after (policy=alap_rcp, threshold=1000000)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.drive %{{.*}} start_cycles = [[#FIRST:]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = [[#FIRST+112]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}

# CHECK-LABEL: // CASE: own_grid nothing after (policy=asap, threshold=0)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.drive %{{.*}} start_cycles = [[#FIRST:]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = [[#FIRST+112]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}

# CHECK-LABEL: // CASE: own_grid nothing after (policy=asap, threshold=1000000)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.drive %{{.*}} start_cycles = [[#FIRST:]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = [[#FIRST+112]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}

# CHECK-LABEL: // CASE: own_grid nothing after (policy=alap, threshold=0)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.drive %{{.*}} start_cycles = [[#FIRST:]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = [[#FIRST+112]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}

# CHECK-LABEL: // CASE: own_grid nothing after (policy=alap, threshold=1000000)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.drive %{{.*}} start_cycles = [[#FIRST:]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = [[#FIRST+112]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}

# CHECK-LABEL: // CASE: own_grid nothing after (policy=rcp, threshold=0)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.drive %{{.*}} start_cycles = [[#FIRST:]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = [[#FIRST+112]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}

# CHECK-LABEL: // CASE: own_grid nothing after (policy=rcp, threshold=1000000)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.drive %{{.*}} start_cycles = [[#FIRST:]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = [[#FIRST+112]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}

# CHECK-LABEL: // CASE: own_grid nothing after (policy=alap_rcp, threshold=0)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.drive %{{.*}} start_cycles = [[#FIRST:]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = [[#FIRST+112]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}

# CHECK-LABEL: // CASE: own_grid nothing after (policy=alap_rcp, threshold=1000000)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.drive %{{.*}} start_cycles = [[#FIRST:]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = [[#FIRST+112]] : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) }}

# CHECK-LABEL: // CASE: plain each round written out (policy=asap)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 48 : i64, start_cycles = 0 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 16 : i64, start_cycles = 0 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 48 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 48 : i64, start_cycles = 48 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 16 : i64, start_cycles = 48 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 96 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 48 : i64, start_cycles = 96 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 16 : i64, start_cycles = 96 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 144 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 16 : i64, start_cycles = 144 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}

# CHECK-LABEL: // CASE: plain each round kept (policy=asap)
# CHECK:       kept pumps as written out: True
# CHECK-NEXT:  kept frames as written out: True

# CHECK-LABEL: // CASE: plain each round written out (policy=alap)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 48 : i64, start_cycles = 0 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 16 : i64, start_cycles = 32 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 48 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 48 : i64, start_cycles = 48 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 16 : i64, start_cycles = 80 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 96 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 48 : i64, start_cycles = 96 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 16 : i64, start_cycles = 128 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 144 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 16 : i64, start_cycles = 144 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}

# CHECK-LABEL: // CASE: plain each round kept (policy=alap)
# CHECK:       kept pumps as written out: True
# CHECK-NEXT:  kept frames as written out: True

# CHECK-LABEL: // CASE: plain each round written out (policy=rcp)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 48 : i64, start_cycles = 0 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 16 : i64, start_cycles = 0 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 48 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 48 : i64, start_cycles = 48 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 16 : i64, start_cycles = 48 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 96 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 48 : i64, start_cycles = 96 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 16 : i64, start_cycles = 96 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 144 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 16 : i64, start_cycles = 144 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}

# CHECK-LABEL: // CASE: plain each round kept (policy=rcp)
# CHECK:       kept pumps as written out: True
# CHECK-NEXT:  kept frames as written out: True

# CHECK-LABEL: // CASE: plain each round written out (policy=alap_rcp)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 48 : i64, start_cycles = 0 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 16 : i64, start_cycles = 32 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 48 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 48 : i64, start_cycles = 48 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 16 : i64, start_cycles = 80 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 96 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 48 : i64, start_cycles = 96 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 16 : i64, start_cycles = 128 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 144 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 16 : i64, start_cycles = 144 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}

# CHECK-LABEL: // CASE: plain each round kept (policy=alap_rcp)
# CHECK:       kept pumps as written out: True
# CHECK-NEXT:  kept frames as written out: True

# CHECK-LABEL: // CASE: own_grid each round written out (policy=asap)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 48 : i64, start_cycles = 0 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 16 : i64, start_cycles = 0 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 48 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 48 : i64, start_cycles = 48 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 16 : i64, start_cycles = 48 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 96 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 48 : i64, start_cycles = 96 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 16 : i64, start_cycles = 96 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 144 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 16 : i64, start_cycles = 144 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}

# CHECK-LABEL: // CASE: own_grid each round kept (policy=asap)
# CHECK:       kept pumps as written out: True
# CHECK-NEXT:  kept frames as written out: True

# CHECK-LABEL: // CASE: own_grid each round written out (policy=alap)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 48 : i64, start_cycles = 0 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 16 : i64, start_cycles = 32 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 48 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 48 : i64, start_cycles = 48 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 16 : i64, start_cycles = 80 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 96 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 48 : i64, start_cycles = 96 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 16 : i64, start_cycles = 128 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 144 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 16 : i64, start_cycles = 144 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}

# CHECK-LABEL: // CASE: own_grid each round kept (policy=alap)
# CHECK:       kept pumps as written out: True
# CHECK-NEXT:  kept frames as written out: True

# CHECK-LABEL: // CASE: own_grid each round written out (policy=rcp)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 48 : i64, start_cycles = 0 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 16 : i64, start_cycles = 0 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 48 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 48 : i64, start_cycles = 48 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 16 : i64, start_cycles = 48 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 96 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 48 : i64, start_cycles = 96 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 16 : i64, start_cycles = 96 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 144 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 16 : i64, start_cycles = 144 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}

# CHECK-LABEL: // CASE: own_grid each round kept (policy=rcp)
# CHECK:       kept pumps as written out: True
# CHECK-NEXT:  kept frames as written out: True

# CHECK-LABEL: // CASE: own_grid each round written out (policy=alap_rcp)
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 48 : i64, start_cycles = 0 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 16 : i64, start_cycles = 32 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 48 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 48 : i64, start_cycles = 48 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 16 : i64, start_cycles = 80 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 96 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 48 : i64, start_cycles = 96 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 16 : i64, start_cycles = 128 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.shift_frequency %{{[^<]*}}<{duration_cycles = 0 : i64, start_cycles = 144 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}
# CHECK:       = pulse.drive %{{.*}}<{duration_cycles = 16 : i64, start_cycles = 144 : i64}>
# CHECK-NOT:   {{= pulse.drive %|pulse.(shift|set)_(phase|frequency) |scf.for}}

# CHECK-LABEL: // CASE: own_grid each round kept (policy=alap_rcp)
# CHECK:       kept pumps as written out: True
# CHECK-NEXT:  kept frames as written out: True
