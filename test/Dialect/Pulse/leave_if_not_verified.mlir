// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --pulse-schedule-asap --pulse-verify | FileCheck %s

// pulse-verify takes a loop that is left at run time once it is placed:
// the leave point is no earlier than the ops of its round on the lines the
// loop holds, nor than the readout its flag reads, and what follows the
// loop is free on each line from the cycle pulse.leave_ready gives it.

// CHECK-LABEL: func.func @reset_until_zero
// CHECK: pulse.leave_if

!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
!m = !pulse.measurement

func.func @reset_until_zero() {
  %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
  %r0, %u0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
  %amp = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %c400 = arith.constant 400 : i64
  %c40 = arith.constant 40 : i64
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %true = arith.constant true
  %ro = pulse.square %c400, %amp, %zero : i64, f64, f64 -> !w
  %x = pulse.square %c40, %amp, %zero : i64, f64, f64 -> !w
  %d9, %t9, %r9, %u9 = scf.for %i = %c0 to %c16 step %c1 iter_args(%d = %d0, %t = %t0, %r = %r0, %u = %u0) -> (!d, !t, !r, !t) {
    %r1, %u1, %m = pulse.readout %r, %ro, %u, iq : !r, !w, !t -> !r, !t, !m
    %d1, %r2 = pulse.sync %d, %r1 : !d, !r -> !d, !r
    %one = pulse.is_set %m : !m -> i1
    %zero_read = arith.xori %one, %true : i1
    %d5, %t5, %r5, %u5 = pulse.leave_if %zero_read, %d1, %t, %r2, %u1 : !d, !t, !r, !t
    %d3, %t3 = pulse.drive %d5, %x, %t5 : !d, !w, !t -> !d, !t
    %d4, %r3 = pulse.sync %d3, %r5 : !d, !r -> !d, !r
    scf.yield %d4, %t3, %r3, %u5 : !d, !t, !r, !t
  }
  %d10, %t10 = pulse.drive %d9, %x, %t9 : !d, !w, !t -> !d, !t
  return
}
