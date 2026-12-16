# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Loops of no rounds (and one of one round), compiled where every loop is
# kept one loop (unroll_threshold=0, loop_exit="run_out"), and the traced
# ops of such kernels, one kind a line. Replaces the text checks of, from
# tests/kernel/test_loops_of_no_rounds.py:
#   test_a_count_of_no_rounds_given_at_the_call_is_the_same_program
#   test_a_loop_of_no_rounds_that_would_be_left_at_run_time_is_no_loop
#   test_a_loop_of_no_rounds_inside_a_kept_loop_leaves_the_kept_loop_alone
#   test_no_line_is_taken_for_a_kept_loop_of_no_rounds
#   test_the_traced_ops_hold_no_loop_of_no_rounds
#   test_a_loop_of_one_round_stays_one_loop_where_every_loop_is_kept

import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.ops import (
    drive,
    get_drive_line,
    get_readout_line,
    readout,
    set_frequency,
    set_phase,
    shift_frequency,
    shift_phase,
    square,
    sync,
)
from cudaq_pulse.quantum_systems import MicrowaveDrive, PhysicalQudit

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._ir import python_ir  # noqa: E402

os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")

QS = pulse.quantum_system(
    name="no-rounds-pair",
    qudits={
        i: PhysicalQudit(
            i,
            5.0e9 + 0.2e9 * i,
            0.0,
            0.0,
            anharmonicity_hz=-300e6,
            drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
        )
        for i in range(2)
    },
)
Q = QS.qudits
SCHEDULES = ("asap", "alap", "rcp", "alap_rcp")
# The two compilations that keep every loop one loop.
KEPT = {
    "unroll_threshold_0": {"unroll_threshold": 0},
    "loop_exit_run_out": {"loop_exit": "run_out"},
}
WRITTEN_OUT = {"unroll_threshold": 10**6}


def lowered(kernel, *args, **options):
    return pulse.compile(kernel, quantum_system=QS, **options).lower(Q[0], *args)


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


@pulse.kernel
def python_values(q):
    d = get_drive_line(q)
    amplitude = 0.1
    more = 3
    for _ in range(0):
        amplitude = amplitude + 0.1
        more = 7
        drive(d, square(40, amplitude))
    drive(d, square(40 + more, amplitude))


@pulse.kernel
def a_result_made_again(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(200, 0.05))
    for _ in range(0):
        sync(d, r)
        if m:
            drive(d, square(40, 0.2))
        sync(d, r)
        m = readout(r, square(200, 0.051))
    sync(d, r)
    if m:
        drive(d, square(40, 0.1))


@pulse.kernel
def a_result_held_twice(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(200, 0.05))
    old = m
    for _ in range(0):
        sync(d, r)
        m = readout(r, square(200, 0.051))
    sync(d, r)
    if m:
        drive(d, square(40, 0.1))
    if old:
        drive(d, square(40, 0.3))


@pulse.kernel
def two_results_exchanged(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(200, 0.05))
    f = readout(r, square(200, 0.052))
    for _ in range(0):
        m, f = f, m
    sync(d, r)
    if m:
        drive(d, square(40, 0.1))
    else:
        drive(d, square(40, 0.15))
    if f:
        drive(d, square(40, 0.3))


@pulse.kernel
def tone_changes(q):
    d = get_drive_line(q)
    shift_phase(d.tone, 0.25)
    for _ in range(0):
        shift_phase(d.tone, 0.5)
        shift_frequency(d.tone, 1.0e6)
        set_phase(d.tone, 0.75)
        set_frequency(d.tone, 5.1e9)
        drive(d, square(40, 0.2))
    drive(d, square(40, 0.1))


@pulse.kernel
def a_python_break(q):
    d = get_drive_line(q)
    amplitude = 0.1
    for _ in range(0):
        drive(d, square(40, 0.2))
        amplitude = 0.3
        break
    drive(d, square(40, amplitude))


@pulse.kernel
def an_else_of_the_loop(q):
    d = get_drive_line(q)
    amplitude = 0.1
    for _ in range(0):
        drive(d, square(40, 0.2))
    else:
        amplitude = 0.3
    drive(d, square(40, amplitude))


@pulse.kernel
def a_loop_in_it(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(200, 0.05))
    for _ in range(0):
        for _ in range(3):
            sync(d, r)
            drive(d, square(40, 0.2))
            m = readout(r, square(200, 0.051))
    sync(d, r)
    if m:
        drive(d, square(40, 0.3))


@pulse.kernel
def a_loop_of_no_rounds_in_it(q):
    d = get_drive_line(q)
    for _ in range(0):
        for _ in range(0):
            drive(d, square(40, 0.2))
    drive(d, square(40, 0.3))


@pulse.kernel
def two_of_them(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(200, 0.05))
    for _ in range(0):
        m = readout(r, square(200, 0.051))
    for _ in range(0):
        sync(d, r)
        if m:
            drive(d, square(40, 0.2))
    sync(d, r)
    if m:
        drive(d, square(40, 0.3))


@pulse.kernel
def the_loop_variable(q):
    d = get_drive_line(q)
    i = 5
    for i in range(0):  # noqa: B007
        drive(d, square(40, 0.2))
    drive(d, square(40 + i, 0.1))


@pulse.kernel
def a_list_of_lines(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    lines = [d, r]
    for _ in range(0):
        drive(lines[0], square(40, 0.2))
        lines[0] = lines[0]
    drive(lines[0], square(40, 0.1))
    readout(lines[1], square(200, 0.05))


@pulse.kernel
def a_line_taken_in_the_body(q):
    r = get_readout_line(q)
    readout(r, square(200, 0.05))
    for _ in range(0):
        d = get_drive_line(q)
        drive(d, square(40, 0.2))
    d = get_drive_line(q)
    drive(d, square(40, 0.1))


@pulse.kernel
def rounds(q, n):
    d = get_drive_line(q)
    r = get_readout_line(q)
    for _ in range(n):
        shift_phase(d.tone, 0.5)
        drive(d, square(40, 0.2))
        sync(d, r)
        readout(r, square(200, 0.051))


@pulse.kernel
def a_called_kernel(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(200, 0.05))
    sync(d, r)
    rounds(q, 0)
    if m:
        drive(d, square(40, 0.1))


@pulse.kernel
def counts_that_come_to_none(q):
    d = get_drive_line(q)
    pulses = []
    for _ in range(len(pulses)):
        drive(d, square(40, 0.2))
    for _ in range(3, 3):
        drive(d, square(40, 0.2))
    for _ in range(5, 2):
        drive(d, square(40, 0.2))
    for _ in range(0, -4, 2):
        drive(d, square(40, 0.2))
    drive(d, square(40, 0.1))


@pulse.kernel
def rounds_given_at_the_call(q, n: int):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(200, 0.05))
    for _ in range(n):
        sync(d, r)
        shift_phase(d.tone, 0.5)
        if m:
            drive(d, square(40, 0.2))
        sync(d, r)
        m = readout(r, square(200, 0.051))
    sync(d, r)
    if m:
        drive(d, square(40, 0.1))


@pulse.kernel
def left_at_run_time(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(200, 0.05))
    for _ in range(0):
        sync(d, r)
        if m:
            break
        drive(d, square(40, 0.2))
        sync(d, r)
        m = readout(r, square(200, 0.051))
    sync(d, r)
    if m:
        drive(d, square(40, 0.1))


@pulse.kernel
def inside_a_kept_loop(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(200, 0.05))
    for _ in range(3):
        sync(d, r)
        drive(d, square(40, 0.1))
        for _ in range(0):
            drive(d, square(40, 0.2))
            m = readout(r, square(200, 0.051))
    sync(d, r)
    if m:
        drive(d, square(40, 0.3))


@pulse.kernel
def the_kept_loop_alone(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(200, 0.05))
    for _ in range(3):
        sync(d, r)
        drive(d, square(40, 0.1))
    sync(d, r)
    if m:
        drive(d, square(40, 0.3))


@pulse.kernel
def another_qudits_line(q0, q1):
    d = get_drive_line(q0)
    for _ in range(0):
        other = get_drive_line(q1)
        drive(other, square(16, 0.05))
    drive(d, square(16, 0.05))


@pulse.kernel
def one_round(q):
    d = get_drive_line(q)
    for _ in range(1):
        drive(d, square(40, 0.2))
    drive(d, square(40, 0.1))


# A count of no rounds given at the call: given two, the loop is kept.
for label, options in KEPT.items():
    ahead = pulse.compile(rounds_given_at_the_call, quantum_system=QS, schedule="asap", **options)
    case(f"given_two_{label}", ahead.lower(Q[0], 2).mlir())
# CHECK-LABEL: // CASE: given_two_unroll_threshold_0{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: given_two_loop_exit_run_out{{$}}
# CHECK:       scf.for

# A loop of no rounds that would be left at run time is no loop.
LEFT = {**KEPT, "both": {"loop_exit": "run_out", "unroll_threshold": 0}, "default": {}}
for label, options in LEFT.items():
    case(f"left_{label}", lowered(left_at_run_time, schedule="asap", **options).mlir())
# CHECK-LABEL: // CASE: left_unroll_threshold_0{{$}}
# CHECK-NOT:   pulse.leave_if
# CHECK-LABEL: // CASE: left_loop_exit_run_out{{$}}
# CHECK-NOT:   pulse.leave_if
# CHECK-LABEL: // CASE: left_both{{$}}
# CHECK-NOT:   pulse.leave_if
# CHECK-LABEL: // CASE: left_default{{$}}
# CHECK-NOT:   pulse.leave_if

# A loop of no rounds inside a kept loop: the kept loop is the only loop.
for schedule in SCHEDULES:
    for label, options in KEPT.items():
        text = lowered(inside_a_kept_loop, schedule=schedule, **options).mlir()
        case(f"inside_{schedule}_{label}", text)
# CHECK-LABEL: // CASE: inside_asap_unroll_threshold_0{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: inside_asap_loop_exit_run_out{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: inside_alap_unroll_threshold_0{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: inside_alap_loop_exit_run_out{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: inside_rcp_unroll_threshold_0{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: inside_rcp_loop_exit_run_out{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: inside_alap_rcp_unroll_threshold_0{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: inside_alap_rcp_loop_exit_run_out{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for

# No line is taken for a kept loop of no rounds: one get_drive_line, with
# the passes and without them.
for label, options in KEPT.items():
    compiled = pulse.compile(another_qudits_line, quantum_system=QS, **options)
    case(f"one_line_{label}", compiled.lower(Q[0], Q[1]).mlir())
    raw = pulse.compile(another_qudits_line, quantum_system=QS, passes=(), **options)
    case(f"one_line_raw_{label}", raw.lower(Q[0], Q[1]).mlir())
# CHECK-LABEL: // CASE: one_line_unroll_threshold_0{{$}}
# CHECK:       pulse.get_drive_line
# CHECK-NOT:   pulse.get_drive_line
# CHECK-LABEL: // CASE: one_line_raw_unroll_threshold_0{{$}}
# CHECK:       pulse.get_drive_line
# CHECK-NOT:   pulse.get_drive_line
# CHECK-LABEL: // CASE: one_line_loop_exit_run_out{{$}}
# CHECK:       pulse.get_drive_line
# CHECK-NOT:   pulse.get_drive_line
# CHECK-LABEL: // CASE: one_line_raw_loop_exit_run_out{{$}}
# CHECK:       pulse.get_drive_line
# CHECK-NOT:   pulse.get_drive_line

# The traced ops of each kernel kept, one kind a line: no scf.for.
TRACED = {
    "python_values": python_values,
    "a_result_made_again": a_result_made_again,
    "a_result_held_twice": a_result_held_twice,
    "two_results_exchanged": two_results_exchanged,
    "tone_changes": tone_changes,
    "a_python_break": a_python_break,
    "an_else_of_the_loop": an_else_of_the_loop,
    "a_loop_in_it": a_loop_in_it,
    "a_loop_of_no_rounds_in_it": a_loop_of_no_rounds_in_it,
    "two_of_them": two_of_them,
    "the_loop_variable": the_loop_variable,
    "a_list_of_lines": a_list_of_lines,
    "a_line_taken_in_the_body": a_line_taken_in_the_body,
    "a_called_kernel": a_called_kernel,
    "counts_that_come_to_none": counts_that_come_to_none,
}
for name, kernel in TRACED.items():
    kinds = [op.kind for op in python_ir(kernel, Q[0], unroll_threshold=0).ops]
    case(f"traced_{name}", "\n".join(kinds))
# CHECK-LABEL: // CASE: traced_python_values{{$}}
# CHECK-NOT:   {{^}}scf.for{{$}}
# CHECK-LABEL: // CASE: traced_a_result_made_again{{$}}
# CHECK-NOT:   {{^}}scf.for{{$}}
# CHECK-LABEL: // CASE: traced_a_result_held_twice{{$}}
# CHECK-NOT:   {{^}}scf.for{{$}}
# CHECK-LABEL: // CASE: traced_two_results_exchanged{{$}}
# CHECK-NOT:   {{^}}scf.for{{$}}
# CHECK-LABEL: // CASE: traced_tone_changes{{$}}
# CHECK-NOT:   {{^}}scf.for{{$}}
# CHECK-LABEL: // CASE: traced_a_python_break{{$}}
# CHECK-NOT:   {{^}}scf.for{{$}}
# CHECK-LABEL: // CASE: traced_an_else_of_the_loop{{$}}
# CHECK-NOT:   {{^}}scf.for{{$}}
# CHECK-LABEL: // CASE: traced_a_loop_in_it{{$}}
# CHECK-NOT:   {{^}}scf.for{{$}}
# CHECK-LABEL: // CASE: traced_a_loop_of_no_rounds_in_it{{$}}
# CHECK-NOT:   {{^}}scf.for{{$}}
# CHECK-LABEL: // CASE: traced_two_of_them{{$}}
# CHECK-NOT:   {{^}}scf.for{{$}}
# CHECK-LABEL: // CASE: traced_the_loop_variable{{$}}
# CHECK-NOT:   {{^}}scf.for{{$}}
# CHECK-LABEL: // CASE: traced_a_list_of_lines{{$}}
# CHECK-NOT:   {{^}}scf.for{{$}}
# CHECK-LABEL: // CASE: traced_a_line_taken_in_the_body{{$}}
# CHECK-NOT:   {{^}}scf.for{{$}}
# CHECK-LABEL: // CASE: traced_a_called_kernel{{$}}
# CHECK-NOT:   {{^}}scf.for{{$}}
# CHECK-LABEL: // CASE: traced_counts_that_come_to_none{{$}}
# CHECK-NOT:   {{^}}scf.for{{$}}

# A loop of one round stays one loop where every loop is kept, and is
# written out otherwise; without passes.
for label, options in KEPT.items():
    case(f"one_round_{label}", lowered(one_round, passes=(), **options).mlir())
case("one_round_written_out", lowered(one_round, passes=(), **WRITTEN_OUT).mlir())
# CHECK-LABEL: // CASE: one_round_unroll_threshold_0{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: one_round_loop_exit_run_out{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: one_round_written_out{{$}}
# CHECK-NOT:   scf.for
