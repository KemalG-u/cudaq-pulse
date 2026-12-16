# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Kernels that call other kernels inside loops: the traced ops (one kind a
# line, or the op kinds directly inside each scf.for) and a compiled module.
# Replaces, from tests/test_kernel_calls_in_loops.py, the op checks of:
#   test_callee_in_a_range_loop_stays_rolled
#   test_loop_variable_as_a_wait_duration_unrolls
#   test_qudit_indexed_by_the_loop_variable_unrolls
#   test_tones_retuned_in_a_list_through_nested_loops
#   test_lines_gathered_in_a_list_in_a_rolled_body
#   test_lines_gathered_in_a_list_through_nested_loops
#   test_a_qudit_name_keeps_its_value_after_a_loop_that_does_not_run
#   test_callee_with_its_own_loop_nests_the_loops
#   test_same_callee_twice_per_iteration
#   test_different_callees_in_one_body
#   test_measurement_feedback_inside_a_called_kernel
#   test_a_callee_that_acquires_its_own_line_each_iteration
#   test_callee_that_syncs_two_lines
#   test_kernels_nested_three_deep
#   test_zero_iterations
#   test_callee_consuming_a_global_list_follows_python
#   test_bounded_recursion_unrolls
#   test_symbolic_kernel_parameters_reach_the_callee

import math
import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import MicrowaveDrive, PhysicalQudit
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q, ladder_target  # noqa: E402
from tests._ir import python_ir  # noqa: E402

# As the suite does, the process quantum system is the ladder of 8192 qudits.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")

FREQ_HZ = 5.0e9
AMP = 0.05
ROLLED = 0
DETUNE_HZ = 20.0e6
_PI = math.pi / 8.0


def target(n):
    return pulse.quantum_system(
        name="loop-calls",
        qudits={
            q: PhysicalQudit(
                index=q,
                frequency_hz=FREQ_HZ + 0.1e9 * q,
                anharmonicity_hz=-200.0e6,
                t1_us=0.0,
                t2_star_us=0.0,
                drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
            )
            for q in range(n)
        },
    )


def qudits(n, qvec, dev=None):
    handles = Q if dev is None else dev.qudits
    return [handles[0:n]] if qvec else [handles[i] for i in range(n)]


def trace(kernel, n=1, qvec=False):
    return python_ir(kernel, *qudits(n, qvec), unroll_threshold=ROLLED).ops


def compile_(kernel, n=1, qvec=False):
    dev = target(n)
    compiled = pulse.compile(kernel, quantum_system=dev, unroll_threshold=ROLLED)
    return compiled.lower(*qudits(n, qvec, dev))


def loop_bodies(ops):
    """The op kinds directly inside each scf.for, outermost first."""
    bodies, open_ = [], []
    for op in ops:
        if open_:
            open_[-1].append(op.kind)
        if op.kind == "scf.for":
            body = []
            bodies.append(body)
            open_.append(body)
        elif op.kind == "scf.for_end":
            open_.pop()
    return [[k for k in body if k != "scf.for_end"] for body in bodies]


def kinds(ops):
    return "\n".join(op.kind if hasattr(op, "kind") else op for op in ops)


def waits_of(ops):
    return repr([float(op.attrs["duration"]) for op in ops if op.kind == "pulse.wait"])


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


@pulse.kernel
def pulse16(d):
    drive(d, square(16, AMP))


@pulse.kernel
def idle(d, n):
    wait(d, n)


@pulse.kernel
def rotate(d, t, phase):
    t = shift_phase(t, phase)
    drive(d, square(16, AMP), tone=t)


@pulse.kernel
def on_qudit(q):
    d = get_drive_line(q)
    drive(d, square(16, AMP))


@pulse.kernel
def measure_and_reset(d, r):
    sync(d, r)
    bit = readout(r, square(64, 0.05))
    if bit:
        drive(d, square(16, _PI))


@pulse.kernel
def staggered(d0, d1):
    drive(d0, square(32, AMP))
    sync(d0, d1)
    drive(d1, square(16, AMP))


@pulse.kernel
def inner_b(d):
    shift_phase(d.tone, 0.3)
    drive(d, square(16, AMP))


@pulse.kernel
def middle_a(d):
    inner_b(d)
    wait(d, 8)
    inner_b(d)


def _retuned(q):
    return FREQ_HZ + 0.1e9 * q + DETUNE_HZ


def callee_in_a_range_loop_stays_rolled():
    @pulse.kernel
    def looped(q):
        d = get_drive_line(q)
        for _ in range(4):
            pulse16(d)

    ops = trace(looped)
    case("rolled_bodies", repr(loop_bodies(ops)))
    case("rolled_drives", kinds(ops))


# CHECK-LABEL: // CASE: rolled_bodies{{$}}
# CHECK-NEXT:  {{^}}{{\[\[}}'pulse.square', 'pulse.drive', 'scf.yield']]{{$}}
# CHECK-LABEL: // CASE: rolled_drives{{$}}
# CHECK:       {{^}}pulse.drive{{$}}
# CHECK-NOT:   {{^}}pulse.drive{{$}}


def loop_variable_as_a_wait_duration_unrolls():
    @pulse.kernel
    def looped(q):
        d = get_drive_line(q)
        for i in range(4):
            idle(d, 8 * (i + 1))
            pulse16(d)

    case("wait_durations", waits_of(trace(looped)))


# CHECK-LABEL: // CASE: wait_durations{{$}}
# CHECK-NEXT:  {{^}}[8.0, 16.0, 24.0, 32.0]{{$}}


def qudit_indexed_by_the_loop_variable_unrolls():
    @pulse.kernel
    def looped(qs):
        for i in range(len(qs)):
            on_qudit(qs[i])

    case("indexed_lines", kinds(trace(looped, 3, True)))


# CHECK-LABEL: // CASE: indexed_lines{{$}}
# CHECK-COUNT-3: {{^}}pulse.get_drive_line{{$}}
# CHECK-NOT:   {{^}}pulse.get_drive_line{{$}}


def tones_retuned_in_a_list_through_nested_loops():
    @pulse.kernel
    def looped(qs):
        lines = [get_drive_line(q) for q in qs]
        for d, f in zip(lines, (_retuned(0), _retuned(1)), strict=True):
            set_frequency(d.tone, f)
        for _ in range(2):
            for _ in range(3):
                for d in lines:
                    drive(d, square(16, AMP))
            for d in lines:
                wait(d, 8)

    outer, inner = loop_bodies(trace(looped, 2, True))
    case("retuned_outer", kinds(outer))
    case("retuned_inner", kinds(inner))
    text = compile_(looped, 2, True).mlir()
    case("retuned_module_loops", text)
    case("retuned_module_retunes", text)


# CHECK-LABEL: // CASE: retuned_outer{{$}}
# CHECK:       {{^}}scf.for{{$}}
# CHECK-LABEL: // CASE: retuned_inner{{$}}
# CHECK-COUNT-2: {{^}}pulse.drive{{$}}
# CHECK-NOT:   {{^}}pulse.drive{{$}}
# CHECK-LABEL: // CASE: retuned_module_loops{{$}}
# CHECK-COUNT-2: scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: retuned_module_retunes{{$}}
# CHECK:       pulse.set_frequency


def lines_gathered_in_a_list_in_a_rolled_body():
    @pulse.kernel
    def looped(qs):
        for _ in range(3):
            drives = []
            for q in qs:
                d = get_drive_line(q)
                drive(d, square(16, AMP))
                drives.append(d)
            sync(*drives)

    (body,) = loop_bodies(trace(looped, 3, True))
    case("gathered_body_drives", kinds(body))
    case("gathered_body_not", kinds(body))


# CHECK-LABEL: // CASE: gathered_body_drives{{$}}
# CHECK-COUNT-3: {{^}}pulse.drive{{$}}
# CHECK-NOT:   {{^}}pulse.drive{{$}}
# CHECK-LABEL: // CASE: gathered_body_not{{$}}
# CHECK-NOT:   {{^}}pulse.get_drive_line{{$}}


def lines_gathered_in_a_list_through_nested_loops():
    @pulse.kernel
    def looped(qs):
        for _ in range(2):
            for _ in range(3):
                drives = []
                for q in qs:
                    d = get_drive_line(q)
                    drive(d, square(16, AMP))
                    drives.append(d)
                sync(*drives)
            for q in qs[::-1]:
                d = get_drive_line(q)
                wait(d, 8)

    outer, inner = loop_bodies(trace(looped, 2, True))
    case("gathered_outer", kinds(outer))
    case("gathered_inner", kinds(inner))


# CHECK-LABEL: // CASE: gathered_outer{{$}}
# CHECK:       {{^}}scf.for{{$}}
# CHECK-LABEL: // CASE: gathered_inner{{$}}
# CHECK-COUNT-2: {{^}}pulse.drive{{$}}
# CHECK-NOT:   {{^}}pulse.drive{{$}}


def a_qudit_name_keeps_its_value_after_a_loop_that_does_not_run():
    @pulse.kernel
    def looped(qs):
        q = qs[0]
        for _ in range(0):
            for q in qs:
                d = get_drive_line(q)
                drive(d, square(16, AMP))
        d = get_drive_line(q)
        drive(d, square(16, AMP))

    case("name_kept_lines", kinds(trace(looped, 2, True)))


# CHECK-LABEL: // CASE: name_kept_lines{{$}}
# CHECK:       {{^}}pulse.get_drive_line{{$}}
# CHECK-NOT:   {{^}}pulse.get_drive_line{{$}}


def callee_with_its_own_loop_nests_the_loops():
    @pulse.kernel
    def train(d):
        for _ in range(3):
            shift_phase(d.tone, 0.4)
            drive(d, square(16, AMP))

    @pulse.kernel
    def looped(q):
        d = get_drive_line(q)
        for _ in range(2):
            train(d)
            wait(d, 8)

    outer, inner = loop_bodies(trace(looped))
    case("nests_outer_loops", kinds(outer))
    case("nests_outer_wait", kinds(outer))
    case("nests_inner", repr(inner))


# CHECK-LABEL: // CASE: nests_outer_loops{{$}}
# CHECK:       {{^}}scf.for{{$}}
# CHECK-NOT:   {{^}}scf.for{{$}}
# CHECK-LABEL: // CASE: nests_outer_wait{{$}}
# CHECK:       {{^}}pulse.wait{{$}}
# CHECK-LABEL: // CASE: nests_inner{{$}}
# CHECK-NEXT:  {{^}}['pulse.shift_phase', 'pulse.square', 'pulse.drive', 'scf.yield']{{$}}


def same_callee_twice_per_iteration():
    @pulse.kernel
    def looped(q):
        d = get_drive_line(q)
        for _ in range(3):
            rotate(d, d.tone, 0.6)
            rotate(d, d.tone, -0.2)

    case("twice_drives", kinds(trace(looped)))


# CHECK-LABEL: // CASE: twice_drives{{$}}
# CHECK-COUNT-2: {{^}}pulse.drive{{$}}
# CHECK-NOT:   {{^}}pulse.drive{{$}}


def different_callees_in_one_body():
    @pulse.kernel
    def looped(q):
        d = get_drive_line(q)
        for _ in range(3):
            pulse16(d)
            idle(d, 8)
            rotate(d, d.tone, 0.9)

    case("different_body_drives", kinds(loop_bodies(trace(looped))[0]))


# CHECK-LABEL: // CASE: different_body_drives{{$}}
# CHECK-COUNT-2: {{^}}pulse.drive{{$}}
# CHECK-NOT:   {{^}}pulse.drive{{$}}


def measurement_feedback_inside_a_called_kernel():
    @pulse.kernel
    def looped(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        for _ in range(2):
            drive(d, square(16, _PI / 2))
            measure_and_reset(d, r)

    body = loop_bodies(trace(looped))[0]
    case("feedback_body_readouts", kinds(body))
    case("feedback_body_ifs", kinds(body))


# CHECK-LABEL: // CASE: feedback_body_readouts{{$}}
# CHECK:       {{^}}pulse.readout{{$}}
# CHECK-NOT:   {{^}}pulse.readout{{$}}
# CHECK-LABEL: // CASE: feedback_body_ifs{{$}}
# CHECK:       {{^}}scf.if{{$}}
# CHECK-NOT:   {{^}}scf.if{{$}}


def a_callee_that_acquires_its_own_line_each_iteration():
    @pulse.kernel
    def fresh(q):
        d = get_drive_line(q)
        shift_phase(d.tone, 0.5)
        drive(d, square(16, AMP))

    @pulse.kernel
    def looped(q):
        for _ in range(2):
            fresh(q)

    case("own_line_lines", kinds(trace(looped)))


# CHECK-LABEL: // CASE: own_line_lines{{$}}
# CHECK:       {{^}}pulse.get_drive_line{{$}}
# CHECK-NOT:   {{^}}pulse.get_drive_line{{$}}


def callee_that_syncs_two_lines():
    @pulse.kernel
    def looped(q0, q1):
        d0 = get_drive_line(q0)
        d1 = get_drive_line(q1)
        for _ in range(3):
            staggered(d0, d1)

    case("syncs_body", kinds(loop_bodies(trace(looped, 2))[0]))


# CHECK-LABEL: // CASE: syncs_body{{$}}
# CHECK:       {{^}}pulse.sync{{$}}
# CHECK-NOT:   {{^}}pulse.sync{{$}}


def kernels_nested_three_deep():
    @pulse.kernel
    def looped(q):
        d = get_drive_line(q)
        for _ in range(3):
            middle_a(d)

    case("three_deep_drives", kinds(trace(looped)))


# CHECK-LABEL: // CASE: three_deep_drives{{$}}
# CHECK-COUNT-2: {{^}}pulse.drive{{$}}
# CHECK-NOT:   {{^}}pulse.drive{{$}}


def zero_iterations():
    @pulse.kernel
    def looped(q):
        d = get_drive_line(q)
        for _ in range(0):
            rotate(d, d.tone, 0.5)
        drive(d, square(16, AMP))

    case("zero_iterations", kinds(trace(looped)))


# CHECK-LABEL: // CASE: zero_iterations{{$}}
# CHECK-NOT:   {{^}}pulse.shift_phase{{$}}


def callee_consuming_a_global_list_follows_python():
    waits = [8, 16, 24]

    @pulse.kernel
    def next_wait(d):
        wait(d, waits.pop())

    @pulse.kernel
    def looped(q):
        d = get_drive_line(q)
        for _ in range(3):
            next_wait(d)
            pulse16(d)

    ops = trace(looped)
    case("global_list_loops", kinds(ops))
    case("global_list_waits", waits_of(ops))


# CHECK-LABEL: // CASE: global_list_loops{{$}}
# CHECK-NOT:   {{^}}scf.for{{$}}
# CHECK-LABEL: // CASE: global_list_waits{{$}}
# CHECK-NEXT:  {{^}}[24.0, 16.0, 8.0]{{$}}


def bounded_recursion_unrolls():
    @pulse.kernel
    def repeat(d, t, n):
        if n:
            drive(d, square(16, AMP), tone=t)
            repeat(d, t, n - 1)

    @pulse.kernel
    def looped(q):
        d = get_drive_line(q)
        for _ in range(2):
            repeat(d, d.tone, 3)

    case("recursion_body", kinds(loop_bodies(trace(looped))[0]))


# CHECK-LABEL: // CASE: recursion_body{{$}}
# CHECK-COUNT-3: {{^}}pulse.drive{{$}}
# CHECK-NOT:   {{^}}pulse.drive{{$}}


def symbolic_kernel_parameters_reach_the_callee():
    @pulse.kernel
    def looped(q, amp: float, n: int):
        d = get_drive_line(q)
        for _ in range(3):
            shaped(d, d.tone, amp, n)

    @pulse.kernel
    def shaped(d, t, amp, n):
        drive(d, square(n, amp), tone=t)

    compiled = pulse.compile(looped, quantum_system=target(1), unroll_threshold=ROLLED)
    concrete = compiled.lower(compiled.quantum_system.qudits[0], 0.1, 24)
    case("symbolic_module", concrete.mlir())


# CHECK-LABEL: // CASE: symbolic_module{{$}}
# CHECK:       scf.for


callee_in_a_range_loop_stays_rolled()
loop_variable_as_a_wait_duration_unrolls()
qudit_indexed_by_the_loop_variable_unrolls()
tones_retuned_in_a_list_through_nested_loops()
lines_gathered_in_a_list_in_a_rolled_body()
lines_gathered_in_a_list_through_nested_loops()
a_qudit_name_keeps_its_value_after_a_loop_that_does_not_run()
callee_with_its_own_loop_nests_the_loops()
same_callee_twice_per_iteration()
different_callees_in_one_body()
measurement_feedback_inside_a_called_kernel()
a_callee_that_acquires_its_own_line_each_iteration()
callee_that_syncs_two_lines()
kernels_nested_three_deep()
zero_iterations()
callee_consuming_a_global_list_follows_python()
bounded_recursion_unrolls()
symbolic_kernel_parameters_reach_the_callee()
