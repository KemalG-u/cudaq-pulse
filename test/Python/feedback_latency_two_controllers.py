# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck %s

# On two controllers, what a branch on a readout yields waits for the
# outcome to reach the controllers that play with it, and no other: a line
# its own, a tone every one that plays a pulse on it, anything else every
# controller. Replaces these tests of tests/test_feedback_latency_schedules.py:
# test_an_arm_on_an_answer_on_another_controller_waits_for_the_readout_to_reach_it,
# test_alap_does_not_end_at_a_sync_in_an_arm,
# test_a_pulse_after_a_branch_on_its_controller_s_readout_waits_its_feedback_only,
# test_a_rolled_loop_of_branches_repeats_at_its_controller_s_pace,
# test_a_line_of_another_controller_still_waits_for_the_outcome_to_reach_it,
# test_a_sync_holds_both_lines_to_the_later_of_their_floors,
# test_a_tone_a_branch_changed_waits_for_every_controller_that_plays_it,
# test_a_measurement_out_of_an_if_is_read_where_its_readouts_are,
# test_nested_branches_wait_for_every_outcome_they_are_on,
# test_a_shared_line_after_a_branch_waits_for_its_controller,
# test_a_measurement_a_rolled_loop_carries_is_read_where_its_readouts_are,
# test_a_long_chain_of_measurements_out_of_ifs_is_read_where_its_readouts_are.

import re

import cudaq_pulse as pulse
from cudaq_pulse import Controller, ControlSystem
from cudaq_pulse.controller import ReadoutLine
from cudaq_pulse.quantum_systems import PhysicalQudit

POLICIES = ["asap", "alap", None, "rcp", "alap_rcp"]


def _qudits(count=2):
    return {
        i: PhysicalQudit(i, 4.5e9 + 1.0e5 * i, 37.7, 9.2, anharmonicity_hz=-215e6)
        for i in range(count)
    }


def _options(policy):
    return {"schedule": policy} if policy else {}


def _lowered(kernel, qpu, policy):
    return pulse.compile(kernel, quantum_system=qpu, **_options(policy)).lower(qpu.qudits[0:2])


def _starts(lowered, kind):
    return sorted(e.start_cycles for e in lowered.schedule if e.kind == kind)


def _system_check(lowered):
    """What compiling checks a program against: every controller of its
    control system (``controller.check`` checks one controller's limits)."""
    machine = lowered.options.machine
    return list(pulse.controller._compile_check(lowered, machine.controller, machine._system)[0])


def _two():
    """qudit 0 on controllers[0], which hands an outcome to controllers[1],
    playing qudit 1, 1000 cycles after its own 100: 1100 after a readout."""
    a = Controller(
        clock_ghz=2.0,
        drive_lines=[0],
        readout_lines=[0],
        max_amplitude=1.0,
        feedback_latency_cycles=100,
        peer_latency_cycles=1000,
    )
    b = Controller(
        clock_ghz=2.0,
        drive_lines=[1],
        readout_lines=[1],
        max_amplitude=1.0,
        feedback_latency_cycles=100,
    )
    return pulse.quantum_system(
        name="two_controllers",
        qudits=_qudits(),
        control_system=ControlSystem(controllers=[a, b], reference_clock_ghz=2.0),
    )


def _peers(feedline=False):
    """qudit 0 (and 2) on controllers[0], qudit 1 on controllers[1]; an
    outcome is usable on its reader 100 cycles after its readout ends and on
    the other controller 1100 after."""
    first = Controller(
        clock_ghz=2.0,
        drive_lines=[0, 2] if feedline else [0],
        readout_lines=[ReadoutLine([0, 2], max_concurrent_tones=1)] if feedline else [0],
        max_amplitude=1.0,
        feedback_latency_cycles=100,
        peer_latency_cycles=1000,
    )
    second = Controller(
        clock_ghz=2.0,
        drive_lines=[1],
        readout_lines=[1],
        max_amplitude=1.0,
        feedback_latency_cycles=100,
        peer_latency_cycles={0: 1000},
    )
    return pulse.quantum_system(
        name=f"peers_{feedline}",
        qudits=_qudits(3),
        control_system=ControlSystem(controllers=[first, second], reference_clock_ghz=2.0),
    )


@pulse.classical(max_latency_ns=100)
def echo_bit(bits: pulse.Bits) -> pulse.Bits:
    return [bits[0]]


@pulse.kernel
def answer_across(qs):
    m = readout(get_readout_line(qs[0]), square(400, 0.05))
    fix = echo_bit.submit([m]).result()
    if fix[0]:
        drive(get_drive_line(qs[1]), square(40, 0.3))


# The drive on controllers[1] waits for the readout's outcome to reach it
# (400 + 100 of feedback and 1000 of peer latency), though the answer is due
# at 701.
for policy in POLICIES:
    print(f"// CASE: answer across (policy={policy})")
    lowered = _lowered(answer_across, _two(), policy)
    print(lowered.mlir())
    print(f"submit_cycles: {[call.submit_cycles for call in lowered.classical_report()]}")


@pulse.kernel
def sync_in_an_arm(qs):
    m = readout(get_readout_line(qs[0]), square(400, 0.05))
    if m:
        sync(get_drive_line(qs[1]), get_readout_line(qs[1]))
    drive(get_drive_line(qs[0]), square(40, 0.3))


# The sync in the arm plays nothing: under alap the drive ends with the
# readout at 400 rather than at 1500.
for policy in ["alap", "alap_rcp"]:
    print(f"// CASE: sync in an arm (policy={policy})")
    lowered = _lowered(sync_in_an_arm, _two(), policy)
    print(lowered.mlir())
    print(f"cycles: {round(float(lowered.duration) * 2)}")


@pulse.kernel
def reset_rounds(qs):
    d = get_drive_line(qs[0])
    r = get_readout_line(qs[0])
    for _ in range(2):
        drive(d, square(40, 0.3))
        sync(d, r)
        if readout(r, square(400, 0.05)):
            drive(d, square(40, 0.5))


# Active reset, then the next round, all on controllers[0]: the reset pulse
# starts at 540 and the next round at 580, as on one controller.
for policy in POLICIES:
    print(f"// CASE: reset rounds (policy={policy})")
    lowered = _lowered(reset_rounds, _peers(), policy)
    print(lowered.mlir())
    print(f"system check: {_system_check(lowered)}")


@pulse.kernel(unroll_threshold=0)
def rounds(qs):
    d = get_drive_line(qs[0])
    r = get_readout_line(qs[0])
    for _ in range(8):
        drive(d, square(40, 0.3))
        sync(d, r)
        if readout(r, square(400, 0.05)):
            drive(d, square(40, 0.5))


# A rolled loop of such rounds repeats every 580 cycles.
for policy in POLICIES:
    print(f"// CASE: rolled rounds (policy={policy})")
    lowered = _lowered(rounds, _peers(), policy)
    print(lowered.mlir())
    print(f"system check: {_system_check(lowered)}")


@pulse.kernel
def arms_on_both(qs):
    d0 = get_drive_line(qs[0])
    d1 = get_drive_line(qs[1])
    if readout(get_readout_line(qs[0]), square(400, 0.05)):
        drive(d0, square(40, 0.5))
        drive(d1, square(40, 0.5))
    drive(d0, square(40, 0.3))
    drive(d1, square(40, 0.3))


# The arm plays on both controllers: qudit 0's line after the if waits
# until 500, qudit 1's until 1500, never less.
for policy in POLICIES:
    print(f"// CASE: arms on both (policy={policy})")
    lowered = _lowered(arms_on_both, _peers(), policy)
    print(lowered.mlir())
    first = sorted(e.start_cycles for e in lowered.schedule if e.kind == "drive" and e.line == 0)
    print(f"qudit 0 drives from 500, 40 apart: {first[0] >= 500 and first[1] >= first[0] + 40}")
    print(f"system check: {_system_check(lowered)}")


@pulse.kernel
def synced_after(qs):
    d0 = get_drive_line(qs[0])
    d1 = get_drive_line(qs[1])
    if readout(get_readout_line(qs[0]), square(400, 0.05)):
        drive(d0, square(40, 0.5))
    sync(d0, d1)
    drive(d0, square(40, 0.3))
    drive(d1, square(40, 0.3))


@pulse.kernel
def synced_after_both(qs):
    d0 = get_drive_line(qs[0])
    d1 = get_drive_line(qs[1])
    if readout(get_readout_line(qs[0]), square(400, 0.05)):
        drive(d0, square(40, 0.5))
        drive(d1, square(40, 0.5))
    sync(d0, d1)
    drive(d0, square(40, 0.3))
    drive(d1, square(40, 0.3))


# A line of controllers[1] synced with qudit 0's line after the if starts
# with it (540); once the arm plays on controllers[1] too, the sync waits
# for its floor (1540).
for kernel in (synced_after, synced_after_both):
    for policy in POLICIES:
        print(f"// CASE: {kernel.__name__} (policy={policy})")
        lowered = _lowered(kernel, _peers(), policy)
        print(lowered.mlir())
        print(f"latest two drive starts: {_starts(lowered, 'drive')[-2:]}")
        print(f"system check: {_system_check(lowered)}")


@pulse.kernel
def phase_then_own(qs):
    d0 = get_drive_line(qs[0])
    if readout(get_readout_line(qs[0]), square(400, 0.05)):
        shift_phase(d0.tone, 3.14)
    drive(d0, square(40, 0.3))


@pulse.kernel
def phase_then_both(qs):
    d0 = get_drive_line(qs[0])
    d1 = get_drive_line(qs[1])
    if readout(get_readout_line(qs[0]), square(400, 0.05)):
        shift_phase(d0.tone, 3.14)
    drive(d0, square(40, 0.3))
    drive(d1, square(40, 0.3), tone=d0.tone)


# Played only on controllers[0], the tone is there at 500; played on
# controllers[1] too, at 1500.
for kernel in (phase_then_own, phase_then_both):
    for policy in POLICIES:
        print(f"// CASE: {kernel.__name__} (policy={policy})")
        lowered = _lowered(kernel, _peers(), policy)
        print(lowered.mlir())
        print(f"system check: {_system_check(lowered)}")


@pulse.kernel
def remeasure_then_branch(qs):
    d0 = get_drive_line(qs[0])
    r0 = get_readout_line(qs[0])
    m = readout(r0, square(48, 0.05))
    if m:
        wait(r0, 2000)
        m = readout(r0, square(400, 0.05))
    if m:
        drive(d0, square(40, 0.5))


# Either readout the measurement may be is on controllers[0]: the branch on
# it plays there once the second outcome (readout ending at 2548) does, at
# 2648.
for policy in POLICIES:
    print(f"// CASE: remeasure (policy={policy})")
    lowered = _lowered(remeasure_then_branch, _peers(), policy)
    print(lowered.mlir())
    print(f"system check: {_system_check(lowered)}")


@pulse.kernel
def nested_across(qs):
    d0 = get_drive_line(qs[0])
    m0 = readout(get_readout_line(qs[0]), square(400, 0.05))
    m1 = readout(get_readout_line(qs[1]), square(400, 0.05))
    if m0:
        drive(d0, square(40, 0.5))
        if m1:
            drive(d0, square(40, 0.5))
    drive(d0, square(40, 0.3))


@pulse.kernel
def nested_own(qs):
    d0 = get_drive_line(qs[0])
    r0 = get_readout_line(qs[0])
    if readout(r0, square(400, 0.05)):
        drive(d0, square(40, 0.5))
        if readout(r0, square(400, 0.05)):
            drive(d0, square(40, 0.5))
    drive(d0, square(40, 0.3))


# The inner branch on controllers[1]'s readout reaches qudit 0's line at
# 1500; on controllers[0]'s second readout (ending at 900), at 1000.
for kernel in (nested_across, nested_own):
    for policy in POLICIES:
        print(f"// CASE: {kernel.__name__} (policy={policy})")
        lowered = _lowered(kernel, _peers(), policy)
        print(lowered.mlir())
        print(f"latest drive start: {_starts(lowered, 'drive')[-1]}")
        print(f"system check: {_system_check(lowered)}")


@pulse.kernel
def feedline_turns(qs):
    r0 = get_readout_line(qs[0])
    r2 = get_readout_line(qs[2])
    if readout(r0, square(400, 0.05)):
        readout(r2, square(400, 0.05))
    readout(r2, square(400, 0.05))


# Qudits 0 and 2 share controllers[0]'s feedline: the readout after the if
# starts once the one in the arm ends (and its hold under rcp), not when
# the outcome reaches controllers[1].
for policy in POLICIES:
    print(f"// CASE: feedline (policy={policy})")
    qpu = _peers(feedline=True)
    lowered = pulse.compile(feedline_turns, quantum_system=qpu, **_options(policy)).lower(
        qpu.qudits[0:3]
    )
    print(lowered.mlir())
    starts = _starts(lowered, "readout")
    gap = 400 + (100 if policy in ("rcp", "alap_rcp") else 0)
    print(
        f"last readout {gap} after the one before, before 1500: {starts[-1] == starts[-2] + gap and starts[-1] < 1500}"
    )
    print(f"system check: {_system_check(lowered)}")


@pulse.kernel(unroll_threshold=0)
def carried(qs):
    d1 = get_drive_line(qs[1])
    r0 = get_readout_line(qs[0])
    m = readout(r0, square(40, 0.05))
    for _ in range(4):
        if m:
            drive(d1, square(24, 0.2))
        else:
            m = readout(r0, square(40, 0.05))


# The bit the loop carries is always read out on controllers[0], so the
# readout in the first trip's arm starts at 140, not 1140; the drive on
# controllers[1] waits for that.
for policy in POLICIES:
    print(f"// CASE: carried (policy={policy})")
    lowered = _lowered(carried, _peers(), policy)
    print(lowered.mlir())
    print(f"drives from 1140: {min(_starts(lowered, 'drive')) >= 1140}")
    print(f"system check: {_system_check(lowered)}")


@pulse.kernel(unroll_threshold=10**6)
def chained(qs):
    d0 = get_drive_line(qs[0])
    r0 = get_readout_line(qs[0])
    m = readout(r0, square(40, 0.05))
    for _ in range(300):
        if m:
            drive(d0, square(24, 0.2))
        else:
            m = readout(r0, square(40, 0.05))


# 300 branches written out, each on the measurement the one before yields:
# one drive every 1000 cycles, from 140.
print("// CASE: chained")
lowered = _lowered(chained, _peers(), "asap")
text = lowered.mlir()
print(text)
drives = [int(s) for s in re.findall(r"= pulse\.drive %.*start_cycles = (\d+) : i64\}>", text)]
print(
    f"drive starts in the IR are 140 + 1000 * trip: {drives == [140 + 1000 * t for t in range(300)]}"
)
print(f"system check: {_system_check(lowered)}")


# CHECK-LABEL: // CASE: answer across (policy=asap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1500 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       submit_cycles: [500]

# CHECK-LABEL: // CASE: answer across (policy=alap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1500 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       submit_cycles: [500]

# CHECK-LABEL: // CASE: answer across (policy=None)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1500 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       submit_cycles: [500]

# CHECK-LABEL: // CASE: answer across (policy=rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1500 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       submit_cycles: [500]

# CHECK-LABEL: // CASE: answer across (policy=alap_rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1500 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       submit_cycles: [500]

# CHECK-LABEL: // CASE: sync in an arm (policy=alap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 360 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       cycles: 400

# CHECK-LABEL: // CASE: sync in an arm (policy=alap_rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 360 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       cycles: 400

# CHECK-LABEL: // CASE: reset rounds (policy=asap)
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       scf.for %{{.*}} = %c0 to %c2 step %c1
# CHECK:       = pulse.drive %{{.*}}period_cycles = array<i64: 580>, start_cycles = 0 : i64}>
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       = pulse.readout %{{.*}}period_cycles = array<i64: 580>, start_cycles = 40 : i64}>
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       = pulse.drive %{{.*}}period_cycles = array<i64: 580>, start_cycles = 540 : i64}>
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       system check: []

# CHECK-LABEL: // CASE: reset rounds (policy=alap)
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       scf.for %{{.*}} = %c0 to %c2 step %c1
# CHECK:       = pulse.drive %{{.*}}period_cycles = array<i64: 580>, start_cycles = 0 : i64}>
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       = pulse.readout %{{.*}}period_cycles = array<i64: 580>, start_cycles = 40 : i64}>
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       = pulse.drive %{{.*}}period_cycles = array<i64: 580>, start_cycles = 540 : i64}>
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       system check: []

# CHECK-LABEL: // CASE: reset rounds (policy=None)
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       scf.for %{{.*}} = %c0 to %c2 step %c1
# CHECK:       = pulse.drive %{{.*}}period_cycles = array<i64: 580>, start_cycles = 0 : i64}>
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       = pulse.readout %{{.*}}period_cycles = array<i64: 580>, start_cycles = 40 : i64}>
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       = pulse.drive %{{.*}}period_cycles = array<i64: 580>, start_cycles = 540 : i64}>
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       system check: []

# CHECK-LABEL: // CASE: reset rounds (policy=rcp)
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       scf.for %{{.*}} = %c0 to %c2 step %c1
# CHECK:       = pulse.drive %{{.*}}period_cycles = array<i64: 580>, start_cycles = 0 : i64}>
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       = pulse.readout %{{.*}}period_cycles = array<i64: 580>, start_cycles = 40 : i64}>
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       = pulse.drive %{{.*}}period_cycles = array<i64: 580>, start_cycles = 540 : i64}>
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       system check: []

# CHECK-LABEL: // CASE: reset rounds (policy=alap_rcp)
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       scf.for %{{.*}} = %c0 to %c2 step %c1
# CHECK:       = pulse.drive %{{.*}}period_cycles = array<i64: 580>, start_cycles = 0 : i64}>
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       = pulse.readout %{{.*}}period_cycles = array<i64: 580>, start_cycles = 40 : i64}>
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       = pulse.drive %{{.*}}period_cycles = array<i64: 580>, start_cycles = 540 : i64}>
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       system check: []

# CHECK-LABEL: // CASE: rolled rounds (policy=asap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       scf.for %{{.*}} = %c0 to %c8 step %c1
# CHECK:       = pulse.drive %{{.*}}period_cycles = array<i64: 580>, start_cycles = 0 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}}period_cycles = array<i64: 580>, start_cycles = 540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       system check: []

# CHECK-LABEL: // CASE: rolled rounds (policy=alap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       scf.for %{{.*}} = %c0 to %c8 step %c1
# CHECK:       = pulse.drive %{{.*}}period_cycles = array<i64: 580>, start_cycles = 0 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}}period_cycles = array<i64: 580>, start_cycles = 540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       system check: []

# CHECK-LABEL: // CASE: rolled rounds (policy=None)
# CHECK-NOT:   = pulse.drive %
# CHECK:       scf.for %{{.*}} = %c0 to %c8 step %c1
# CHECK:       = pulse.drive %{{.*}}period_cycles = array<i64: 580>, start_cycles = 0 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}}period_cycles = array<i64: 580>, start_cycles = 540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       system check: []

# CHECK-LABEL: // CASE: rolled rounds (policy=rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       scf.for %{{.*}} = %c0 to %c8 step %c1
# CHECK:       = pulse.drive %{{.*}}period_cycles = array<i64: 580>, start_cycles = 0 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}}period_cycles = array<i64: 580>, start_cycles = 540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       system check: []

# CHECK-LABEL: // CASE: rolled rounds (policy=alap_rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       scf.for %{{.*}} = %c0 to %c8 step %c1
# CHECK:       = pulse.drive %{{.*}}period_cycles = array<i64: 580>, start_cycles = 0 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}}period_cycles = array<i64: 580>, start_cycles = 540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       system check: []

# CHECK-LABEL: // CASE: arms on both (policy=asap)
# CHECK:       [[Q0:%[0-9]+]] = pulse.qudit_alloc {qudit = 0 : i64}
# CHECK:       [[L0:%[a-z0-9_]+]], [[T0:%[a-z0-9_]+]] = pulse.get_drive_line [[Q0]]
# CHECK:       [[Q1:%[0-9]+]] = pulse.qudit_alloc {qudit = 1 : i64}
# CHECK:       [[L1:%[a-z0-9_]+]], [[T1:%[a-z0-9_]+]] = pulse.get_drive_line [[Q1]]
# CHECK-NOT:   = pulse.drive %
# CHECK:       [[IF:%[0-9]+]]:4 = scf.if
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive [[L0]], {{.*}} start_cycles = 500 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive [[L1]], {{.*}} start_cycles = 1500 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       } else {
# CHECK-NEXT:    scf.yield [[L0]], [[T0]], [[L1]], [[T1]] :
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive [[IF]]#0, {{.*}} start_cycles = 540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive [[IF]]#2, {{.*}} start_cycles = 1540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       qudit 0 drives from 500, 40 apart: True
# CHECK:       system check: []

# CHECK-LABEL: // CASE: arms on both (policy=alap)
# CHECK:       [[Q0:%[0-9]+]] = pulse.qudit_alloc {qudit = 0 : i64}
# CHECK:       [[L0:%[a-z0-9_]+]], [[T0:%[a-z0-9_]+]] = pulse.get_drive_line [[Q0]]
# CHECK:       [[Q1:%[0-9]+]] = pulse.qudit_alloc {qudit = 1 : i64}
# CHECK:       [[L1:%[a-z0-9_]+]], [[T1:%[a-z0-9_]+]] = pulse.get_drive_line [[Q1]]
# CHECK-NOT:   = pulse.drive %
# CHECK:       [[IF:%[0-9]+]]:4 = scf.if
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive [[L0]], {{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive [[L1]], {{.*}} start_cycles = 1500 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       } else {
# CHECK-NEXT:    scf.yield [[L0]], [[T0]], [[L1]], [[T1]] :
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive [[IF]]#0, {{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive [[IF]]#2, {{.*}} start_cycles = 1540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       qudit 0 drives from 500, 40 apart: True
# CHECK:       system check: []

# CHECK-LABEL: // CASE: arms on both (policy=None)
# CHECK:       [[Q0:%[0-9]+]] = pulse.qudit_alloc {qudit = 0 : i64}
# CHECK:       [[L0:%[a-z0-9_]+]], [[T0:%[a-z0-9_]+]] = pulse.get_drive_line [[Q0]]
# CHECK:       [[Q1:%[0-9]+]] = pulse.qudit_alloc {qudit = 1 : i64}
# CHECK:       [[L1:%[a-z0-9_]+]], [[T1:%[a-z0-9_]+]] = pulse.get_drive_line [[Q1]]
# CHECK-NOT:   = pulse.drive %
# CHECK:       [[IF:%[0-9]+]]:4 = scf.if
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive [[L0]], {{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive [[L1]], {{.*}} start_cycles = 1500 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       } else {
# CHECK-NEXT:    scf.yield [[L0]], [[T0]], [[L1]], [[T1]] :
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive [[IF]]#0, {{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive [[IF]]#2, {{.*}} start_cycles = 1540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       qudit 0 drives from 500, 40 apart: True
# CHECK:       system check: []

# CHECK-LABEL: // CASE: arms on both (policy=rcp)
# CHECK:       [[Q0:%[0-9]+]] = pulse.qudit_alloc {qudit = 0 : i64}
# CHECK:       [[L0:%[a-z0-9_]+]], [[T0:%[a-z0-9_]+]] = pulse.get_drive_line [[Q0]]
# CHECK:       [[Q1:%[0-9]+]] = pulse.qudit_alloc {qudit = 1 : i64}
# CHECK:       [[L1:%[a-z0-9_]+]], [[T1:%[a-z0-9_]+]] = pulse.get_drive_line [[Q1]]
# CHECK-NOT:   = pulse.drive %
# CHECK:       [[IF:%[0-9]+]]:4 = scf.if
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive [[L0]], {{.*}} start_cycles = 500 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive [[L1]], {{.*}} start_cycles = 1500 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       } else {
# CHECK-NEXT:    scf.yield [[L0]], [[T0]], [[L1]], [[T1]] :
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive [[IF]]#0, {{.*}} start_cycles = 540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive [[IF]]#2, {{.*}} start_cycles = 1540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       qudit 0 drives from 500, 40 apart: True
# CHECK:       system check: []

# CHECK-LABEL: // CASE: arms on both (policy=alap_rcp)
# CHECK:       [[Q0:%[0-9]+]] = pulse.qudit_alloc {qudit = 0 : i64}
# CHECK:       [[L0:%[a-z0-9_]+]], [[T0:%[a-z0-9_]+]] = pulse.get_drive_line [[Q0]]
# CHECK:       [[Q1:%[0-9]+]] = pulse.qudit_alloc {qudit = 1 : i64}
# CHECK:       [[L1:%[a-z0-9_]+]], [[T1:%[a-z0-9_]+]] = pulse.get_drive_line [[Q1]]
# CHECK-NOT:   = pulse.drive %
# CHECK:       [[IF:%[0-9]+]]:4 = scf.if
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive [[L0]], {{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive [[L1]], {{.*}} start_cycles = 1500 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       } else {
# CHECK-NEXT:    scf.yield [[L0]], [[T0]], [[L1]], [[T1]] :
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive [[IF]]#0, {{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive [[IF]]#2, {{.*}} start_cycles = 1540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       qudit 0 drives from 500, 40 apart: True
# CHECK:       system check: []

# CHECK-LABEL: // CASE: synced_after (policy=asap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       latest two drive starts: [540, 540]
# CHECK:       system check: []

# CHECK-LABEL: // CASE: synced_after (policy=alap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       latest two drive starts: [540, 540]
# CHECK:       system check: []

# CHECK-LABEL: // CASE: synced_after (policy=None)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       latest two drive starts: [540, 540]
# CHECK:       system check: []

# CHECK-LABEL: // CASE: synced_after (policy=rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       latest two drive starts: [540, 540]
# CHECK:       system check: []

# CHECK-LABEL: // CASE: synced_after (policy=alap_rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       latest two drive starts: [540, 540]
# CHECK:       system check: []

# CHECK-LABEL: // CASE: synced_after_both (policy=asap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       latest two drive starts: [1540, 1540]
# CHECK:       system check: []

# CHECK-LABEL: // CASE: synced_after_both (policy=alap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       latest two drive starts: [1540, 1540]
# CHECK:       system check: []

# CHECK-LABEL: // CASE: synced_after_both (policy=None)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       latest two drive starts: [1540, 1540]
# CHECK:       system check: []

# CHECK-LABEL: // CASE: synced_after_both (policy=rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       latest two drive starts: [1540, 1540]
# CHECK:       system check: []

# CHECK-LABEL: // CASE: synced_after_both (policy=alap_rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       latest two drive starts: [1540, 1540]
# CHECK:       system check: []

# CHECK-LABEL: // CASE: phase_then_own (policy=asap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 500 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       system check: []

# CHECK-LABEL: // CASE: phase_then_own (policy=alap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 500 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       system check: []

# CHECK-LABEL: // CASE: phase_then_own (policy=None)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 500 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       system check: []

# CHECK-LABEL: // CASE: phase_then_own (policy=rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 500 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       system check: []

# CHECK-LABEL: // CASE: phase_then_own (policy=alap_rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 500 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       system check: []

# CHECK-LABEL: // CASE: phase_then_both (policy=asap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1500 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       system check: []

# CHECK-LABEL: // CASE: phase_then_both (policy=alap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1500 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       system check: []

# CHECK-LABEL: // CASE: phase_then_both (policy=None)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1500 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       system check: []

# CHECK-LABEL: // CASE: phase_then_both (policy=rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1500 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       system check: []

# CHECK-LABEL: // CASE: phase_then_both (policy=alap_rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1500 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       system check: []

# CHECK-LABEL: // CASE: remeasure (policy=asap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 2648 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       system check: []

# CHECK-LABEL: // CASE: remeasure (policy=alap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 2648 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       system check: []

# CHECK-LABEL: // CASE: remeasure (policy=None)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 2648 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       system check: []

# CHECK-LABEL: // CASE: remeasure (policy=rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 2648 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       system check: []

# CHECK-LABEL: // CASE: remeasure (policy=alap_rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 2648 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       system check: []

# CHECK-LABEL: // CASE: nested_across (policy=asap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       latest drive start: 1540
# CHECK:       system check: []

# CHECK-LABEL: // CASE: nested_across (policy=alap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       latest drive start: 1540
# CHECK:       system check: []

# CHECK-LABEL: // CASE: nested_across (policy=None)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       latest drive start: 1540
# CHECK:       system check: []

# CHECK-LABEL: // CASE: nested_across (policy=rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       latest drive start: 1540
# CHECK:       system check: []

# CHECK-LABEL: // CASE: nested_across (policy=alap_rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1540 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       latest drive start: 1540
# CHECK:       system check: []

# CHECK-LABEL: // CASE: nested_own (policy=asap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1040 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       latest drive start: 1040
# CHECK:       system check: []

# CHECK-LABEL: // CASE: nested_own (policy=alap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1040 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       latest drive start: 1040
# CHECK:       system check: []

# CHECK-LABEL: // CASE: nested_own (policy=None)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1040 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       latest drive start: 1040
# CHECK:       system check: []

# CHECK-LABEL: // CASE: nested_own (policy=rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1040 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       latest drive start: 1040
# CHECK:       system check: []

# CHECK-LABEL: // CASE: nested_own (policy=alap_rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{.*}} start_cycles = 1040 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       latest drive start: 1040
# CHECK:       system check: []

# CHECK-LABEL: // CASE: feedline (policy=asap)
# CHECK-NOT:   = pulse.readout %
# CHECK:       = pulse.readout %{{.*}} start_cycles = [[#FIRST:]] : i64}>
# CHECK-NOT:   = pulse.readout %
# CHECK:       = pulse.readout %{{.*}} start_cycles = [[#ARM:]] : i64}>
# CHECK-NOT:   = pulse.readout %
# CHECK:       = pulse.readout %{{.*}} start_cycles = [[#ARM+400]] : i64}>
# CHECK-NOT:   = pulse.readout %
# CHECK:       last readout 400 after the one before, before 1500: True
# CHECK:       system check: []

# CHECK-LABEL: // CASE: feedline (policy=alap)
# CHECK-NOT:   = pulse.readout %
# CHECK:       = pulse.readout %{{.*}} start_cycles = [[#FIRST:]] : i64}>
# CHECK-NOT:   = pulse.readout %
# CHECK:       = pulse.readout %{{.*}} start_cycles = [[#ARM:]] : i64}>
# CHECK-NOT:   = pulse.readout %
# CHECK:       = pulse.readout %{{.*}} start_cycles = [[#ARM+400]] : i64}>
# CHECK-NOT:   = pulse.readout %
# CHECK:       last readout 400 after the one before, before 1500: True
# CHECK:       system check: []

# CHECK-LABEL: // CASE: feedline (policy=None)
# CHECK-NOT:   = pulse.readout %
# CHECK:       = pulse.readout %{{.*}} start_cycles = [[#FIRST:]] : i64}>
# CHECK-NOT:   = pulse.readout %
# CHECK:       = pulse.readout %{{.*}} start_cycles = [[#ARM:]] : i64}>
# CHECK-NOT:   = pulse.readout %
# CHECK:       = pulse.readout %{{.*}} start_cycles = [[#ARM+400]] : i64}>
# CHECK-NOT:   = pulse.readout %
# CHECK:       last readout 400 after the one before, before 1500: True
# CHECK:       system check: []

# CHECK-LABEL: // CASE: feedline (policy=rcp)
# CHECK-NOT:   = pulse.readout %
# CHECK:       = pulse.readout %{{.*}} start_cycles = [[#FIRST:]] : i64}>
# CHECK-NOT:   = pulse.readout %
# CHECK:       = pulse.readout %{{.*}} start_cycles = [[#ARM:]] : i64}>
# CHECK-NOT:   = pulse.readout %
# CHECK:       = pulse.readout %{{.*}} start_cycles = [[#ARM+500]] : i64}>
# CHECK-NOT:   = pulse.readout %
# CHECK:       last readout 500 after the one before, before 1500: True
# CHECK:       system check: []

# CHECK-LABEL: // CASE: feedline (policy=alap_rcp)
# CHECK-NOT:   = pulse.readout %
# CHECK:       = pulse.readout %{{.*}} start_cycles = [[#FIRST:]] : i64}>
# CHECK-NOT:   = pulse.readout %
# CHECK:       = pulse.readout %{{.*}} start_cycles = [[#ARM:]] : i64}>
# CHECK-NOT:   = pulse.readout %
# CHECK:       = pulse.readout %{{.*}} start_cycles = [[#ARM+500]] : i64}>
# CHECK-NOT:   = pulse.readout %
# CHECK:       last readout 500 after the one before, before 1500: True
# CHECK:       system check: []

# CHECK-LABEL: // CASE: carried (policy=asap)
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       = pulse.readout %{{.*}} start_cycles = 0 : i64}>
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       scf.for %{{.*}} = %c0 to %c4 step %c1
# CHECK:       = pulse.drive %{{.*}}period_cycles = array<i64: 1000>, start_cycles = 1140 : i64}>
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       = pulse.readout %{{.*}}period_cycles = array<i64: 1000>, start_cycles = 140 : i64}>
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       drives from 1140: True
# CHECK:       system check: []

# CHECK-LABEL: // CASE: carried (policy=alap)
# CHECK:       drives from 1140: True
# CHECK:       system check: []

# CHECK-LABEL: // CASE: carried (policy=None)
# CHECK:       drives from 1140: True
# CHECK:       system check: []

# CHECK-LABEL: // CASE: carried (policy=rcp)
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       = pulse.readout %{{.*}} start_cycles = 0 : i64}>
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       scf.for %{{.*}} = %c0 to %c4 step %c1
# CHECK:       = pulse.drive %{{.*}}period_cycles = array<i64: 1000>, start_cycles = 1140 : i64}>
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       = pulse.readout %{{.*}}period_cycles = array<i64: 1000>, start_cycles = 140 : i64}>
# CHECK-NOT:   = pulse.{{drive|readout}} %
# CHECK:       drives from 1140: True
# CHECK:       system check: []

# CHECK-LABEL: // CASE: carried (policy=alap_rcp)
# CHECK:       drives from 1140: True
# CHECK:       system check: []

# CHECK-LABEL: // CASE: chained
# CHECK-COUNT-300: = pulse.drive %
# CHECK-NOT:   = pulse.drive %
# CHECK:       drive starts in the IR are 140 + 1000 * trip: True
# CHECK:       system check: []
