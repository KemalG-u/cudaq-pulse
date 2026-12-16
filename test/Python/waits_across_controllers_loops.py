# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Run-time waits on one controller and what another controller drives after
# them, kept in a loop or written out. Replaces, from
# tests/test_run_time_waits_across_controllers.py:
#   test_a_kept_loop_waits_as_the_loop_written_out_does
#   test_what_follows_a_long_kept_loop_starts_after_its_last_wait_is_known
#   test_a_stated_latency_is_listed_and_an_unstated_one_is_not
#   test_a_sync_in_an_arm_holds_the_other_controller_s_line_whatever_the_answer
#   test_a_kept_loop_after_the_wait_does_not_pull_the_other_controller_s_pulse_earlier

import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.classical import Link

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import ladder_target  # noqa: E402

os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")


@pulse.classical(max_latency_ns=200, link="decoder", latency_mode="blocking")
def when_it_comes(m: pulse.Length[pulse.Bits, 1]) -> pulse.Length[pulse.Bits, 1]:
    return [m[0]]


@pulse.classical(max_latency_ns=200, link="decoder")
def flagged(m: pulse.Length[pulse.Bits, 1]) -> pulse.Length[pulse.Bits, 1]:
    return [m[0]]


@pulse.classical(max_latency_ns=200, link="decoder")
def length(m: pulse.Length[pulse.Bits, 1]) -> float:
    return 0.1


def _device(per_controller: bool, slots: int = 1, system=None, **controller):
    made = pulse.ControlSystem(
        controllers=[
            pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1], **controller),
            pulse.Controller(drive_lines=[2, 3], readout_lines=[2, 3], **controller),
        ],
        links={"decoder": Link(fixed_ns=10, slots=slots, per_controller=per_controller)},
        reference_clock_ghz=0.25,
        **(system or {}),
    )
    return ladder_target(4, control_system=made)


_SLOW = {"peer_latency_cycles": 5, "clock_skew_cycles": 3, "alignment_tolerance_cycles": 3}
SCHEDULES = ["asap", "alap", "rcp", "alap_rcp"]
RUN_TIME = ["answer taken when it comes", "wait whose length is an answer"]


def _waiting(kind: str, unroll_threshold: int = 10**6, rounds: int = 1):
    @pulse.kernel(unroll_threshold=unroll_threshold)
    def waiting(a, b):
        ra = get_readout_line(a)
        da = get_drive_line(a)
        db = get_drive_line(b)
        for _ in range(rounds):
            m = readout(ra, square(40, 0.1))
            if kind == "answer taken when it comes":
                if when_it_comes.submit([m]).result()[0]:
                    drive(da, square(8, 0.1))
            elif kind == "answer taken with a timeout":
                if flagged.submit([m]).result(timeout=400.0)[0]:
                    drive(da, square(8, 0.1))
            else:
                wait(da, 100.0 * length.submit([m]).result(), bounds=(0, 100))
                drive(da, square(8, 0.1))
            sync(da, db)
            drive(db, square(8, 0.1))

    return waiting


def _lower(kernel, qpu, schedule="asap", qudits=(0, 2)):
    return pulse.compile(kernel, quantum_system=qpu, schedule=schedule).lower(
        *(qpu.qudits[i] for i in qudits)
    )


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# ── A kept loop waits as the loop written out does ──

for i, kind in enumerate(RUN_TIME):
    qpu = _device(True, **_SLOW)
    written_out = _lower(_waiting(kind, 10**6, rounds=3), qpu)
    case(f"kept_loop_waits_{i} written_out", written_out.mlir())

# The loop of three rounds over the threshold is written out.
# CHECK-LABEL: // CASE: kept_loop_waits_0 written_out{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept_loop_waits_1 written_out{{$}}
# CHECK-NOT:   scf.for


# ── What follows a long kept loop ──


def _long(kind, wait_before, unroll_threshold: int):
    @pulse.kernel(unroll_threshold=unroll_threshold)
    def long(a, b):
        ra, da, db = get_readout_line(a), get_drive_line(a), get_drive_line(b)
        if wait_before:
            m = readout(ra, square(40, 0.1))
            wait(da, 100.0 * length.submit([m]).result(), bounds=(0, 100))
        for _ in range(40):
            m = readout(ra, square(40, 0.1))
            if kind == RUN_TIME[0]:
                if when_it_comes.submit([m]).result()[0]:
                    drive(da, square(8, 0.1))
            else:
                wait(da, 100.0 * length.submit([m]).result(), bounds=(0, 100))
        sync(da, db)
        drive(db, square(8, 0.1))

    return long


for i, kind in enumerate(RUN_TIME):
    for wait_before in (False, True):
        qpu = _device(False, **_SLOW)
        kept, written_out = (
            _lower(_long(kind, wait_before, 0), qpu),
            _lower(_long(kind, wait_before, 10**6), qpu),
        )
        case(f"long_kept_loop_{i}_{wait_before} kept", kept.mlir())
        case(f"long_kept_loop_{i}_{wait_before} written_out", written_out.mlir())

# CHECK-LABEL: // CASE: long_kept_loop_0_False kept{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: long_kept_loop_0_False written_out{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: long_kept_loop_0_True kept{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: long_kept_loop_0_True written_out{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: long_kept_loop_1_False kept{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: long_kept_loop_1_False written_out{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: long_kept_loop_1_True kept{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: long_kept_loop_1_True written_out{{$}}
# CHECK-NOT:   scf.for


# ── A stated latency is listed and an unstated one is not ──

stated = pulse.Controller(drive_lines=[0], readout_lines=[0], peer_latency_cycles=0)
unstated = pulse.Controller(drive_lines=[1], readout_lines=[1])
system = pulse.ControlSystem(controllers=[stated, unstated], reference_clock_ghz=0.25)
qpu = ladder_target(2, control_system=system)


@pulse.kernel
def plain(a, b):
    drive(get_drive_line(a), square(8, 0.1))
    drive(get_drive_line(b), square(8, 0.1))


case(
    "stated_latency",
    pulse.compile(plain, quantum_system=qpu).lower(qpu.qudits[0], qpu.qudits[1]).mlir(),
)

# CHECK-LABEL: // CASE: stated_latency{{$}}
# CHECK:       #pulse.controller<peer_latency_cycles = 0>, #pulse.controller<>


# ── A sync in an arm ──


def _synced_in_an_arm(form: str, unroll_threshold: int):
    @pulse.kernel(unroll_threshold=unroll_threshold)
    def armed(a, b):
        ra = get_readout_line(a)
        da = get_drive_line(a)
        db = get_drive_line(b)
        for _ in range(2):
            m = readout(ra, square(40, 0.1))
            if form == "a sync":
                if flagged.submit([m]).result()[0]:
                    drive(da, square(8, 0.1))
                    sync(da, db)
            else:
                if flagged.submit([m]).result()[0]:
                    drive(da, square(8, 0.1))
                    sync(da, db)
                    drive(db, square(8, 0.1))
            drive(db, square(8, 0.1))

    return armed


qpu = _device(True)
case("sync_in_an_arm kept", _lower(_synced_in_an_arm("a sync", 0), qpu).mlir())
case("sync_in_an_arm written_out", _lower(_synced_in_an_arm("a sync", 10**6), qpu).mlir())

# CHECK-LABEL: // CASE: sync_in_an_arm kept{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: sync_in_an_arm written_out{{$}}
# CHECK-NOT:   scf.for


# ── A kept loop after the wait ──


def _looped(unroll_threshold):
    @pulse.kernel(unroll_threshold=unroll_threshold)
    def looped(a, b, c):
        r0, r1 = get_readout_line(a), get_readout_line(b)
        d0, d1, d2 = get_drive_line(a), get_drive_line(b), get_drive_line(c)
        m = readout(r0, square(40, 0.1))
        if when_it_comes.submit([m]).result()[0]:
            drive(d2, square(8, 0.1))
        for _ in range(3):
            sync(d0, d2)
            readout(r1, square(40, 0.1))
            drive(d1, square(8, 0.1))
            sync(d0, d1)

    return looped


for unroll_threshold in (0, 10**6):
    for schedule in SCHEDULES:
        lowered = _lower(_looped(unroll_threshold), _device(False, **_SLOW), schedule, (0, 1, 2))
        case(f"loop_after_wait {unroll_threshold} {schedule}", lowered.mlir())

# A threshold of 0 keeps the loop; over it the loop is written out.
# CHECK-LABEL: // CASE: loop_after_wait 0 asap{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: loop_after_wait 0 alap{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: loop_after_wait 0 rcp{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: loop_after_wait 0 alap_rcp{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: loop_after_wait 1000000 asap{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: loop_after_wait 1000000 alap{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: loop_after_wait 1000000 rcp{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: loop_after_wait 1000000 alap_rcp{{$}}
# CHECK-NOT:   scf.for
