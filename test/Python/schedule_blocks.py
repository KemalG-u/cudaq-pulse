# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Kernels called with their own schedule=, in rolled loops and with a float
# parameter. Replaces the IR checks of, from tests/test_schedule_blocks.py:
#   test_block_in_a_rolled_loop_keeps_the_loop
#   test_a_float_parameter_does_not_change_a_blocks_schedule
#   test_native_scheduler_rejects_resource_limits_with_blocks
#   test_a_block_in_a_rolled_loop_keeps_its_timing_each_iteration
#   test_a_callee_that_acquires_its_lines_in_a_rolled_loop_stays_rolled

import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.compiler import PulseModuleBuilder
from cudaq_pulse.kernel.bytecode_bridge import _trace_kernel_with_builder
from cudaq_pulse.kernel.packed_ir_builder import PackedIRBuilder

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q  # noqa: E402


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


def _qudits(n):
    return [Q[i] for i in range(n)]


# test_block_in_a_rolled_loop_keeps_the_loop
@pulse.kernel(schedule="asap")
def echo(d):
    drive(d, square(40, 0.1))
    wait(d, 60)


@pulse.kernel
def top(q):
    d = get_drive_line(q)
    for _ in range(8):
        echo(d)


case("rolled_block", pulse.compile(top, schedule="asap", unroll_threshold=0).lower(Q[0]).mlir())


# test_a_float_parameter_does_not_change_a_blocks_schedule
@pulse.kernel(schedule="asap")
def pulse_pair(db, dc, amp: float):
    drive(db, square(100, amp))
    drive(dc, square(40, amp))


@pulse.kernel
def top(qa, qb, qc, amp: float):
    da = get_drive_line(qa)
    db = get_drive_line(qb)
    dc = get_drive_line(qc)
    drive(da, square(200, 0.1))
    pulse_pair(db, dc, amp)


case("float_parameter", pulse.compile(top).lower(*_qudits(3), 0.2).generic.mlir())


# test_native_scheduler_rejects_resource_limits_with_blocks
@pulse.kernel(schedule="asap")
def asap_pair(db, tb, dc, tc):
    drive(db, square(100, 0.1), tone=tb)
    drive(dc, square(40, 0.1), tone=tc)


@pulse.kernel
def top(qa, qb, qc):
    da = get_drive_line(qa)
    db = get_drive_line(qb)
    dc = get_drive_line(qc)
    drive(da, square(200, 0.1))
    asap_pair(db, db.tone, dc, dc.tone)


builder = PackedIRBuilder()
_trace_kernel_with_builder(top.__wrapped__, builder, _qudits(3))
module = PulseModuleBuilder().build_from_packed(
    builder.get_buffer(), 2.0, builder.qudit_count, builder.get_freq_array()
)
case("native_blocks", module.print())


# test_a_block_in_a_rolled_loop_keeps_its_timing_each_iteration
@pulse.kernel(schedule="asap")
def asap_layer(d0, d1):
    drive(d0, square(40, 0.1))
    drive(d1, square(16, 0.1))


@pulse.kernel(unroll_threshold=0)
def repeated(q0, q1, n: int):
    d0 = get_drive_line(q0)
    d1 = get_drive_line(q1)
    for _ in range(n):
        asap_layer(d0, d1)


for n in (2, 8):
    case(f"timing_each_iteration_{n}", repeated.lower(*_qudits(2), n).mlir())


# test_a_callee_that_acquires_its_lines_in_a_rolled_loop_stays_rolled
@pulse.kernel(schedule="asap")
def layer(q0, q1):
    d0 = get_drive_line(q0)
    d1 = get_drive_line(q1)
    drive(d0, square(40, 0.1))
    drive(d1, square(16, 0.1))


@pulse.kernel(unroll_threshold=0)
def repeated(q0, q1, n: int):
    for _ in range(n):
        layer(q0, q1)


case("callee_acquires_lines", repeated.lower(*_qudits(2), 4).mlir())

# CHECK-LABEL: // CASE: rolled_block{{$}}
# CHECK:       scf.for

# CHECK-LABEL: // CASE: float_parameter{{$}}
# CHECK:       %arg0: f64

# CHECK-LABEL: // CASE: native_blocks{{$}}
# CHECK:       pulse.schedule_block

# CHECK-LABEL: // CASE: timing_each_iteration_2{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for

# CHECK-LABEL: // CASE: timing_each_iteration_8{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for

# CHECK-LABEL: // CASE: callee_acquires_lines{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for
