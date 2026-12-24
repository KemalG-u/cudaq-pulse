// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --pulse-schedule-asap --pulse-verify | FileCheck %s
// RUN: cudaq-pulse-opt %s --pulse-schedule-alap --pulse-verify | FileCheck %s
// RUN: cudaq-pulse-opt %s --verify-diagnostics --pulse-schedule-rcp

// The schedule passes place a loop that is left at run time: the leave
// point once the readout its flag reads is in and every line the loop
// holds is free, and what follows the loop for the loop left in its first
// round (pulse.leave_ready, a cycle per value the loop carries). rcp does
// not place one yet, and refuses it by name.

// CHECK-LABEL: func.func @reset_until_zero
// CHECK: pulse.leave_if {{.*}}start_cycles = 400 : i64}> {pulse.leave_ready = array<i64: 400, 400, 400, 400>
// CHECK: scf.yield
// CHECK: pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 400 : i64}>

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
    // expected-error @+1 {{a loop that is left at run time (pulse.leave_if) under rcp or alap_rcp is not scheduled yet}}
    %d5, %t5, %r5, %u5 = pulse.leave_if %zero_read, %d1, %t, %r2, %u1 : !d, !t, !r, !t
    %d3, %t3 = pulse.drive %d5, %x, %t5 : !d, !w, !t -> !d, !t
    %d4, %r3 = pulse.sync %d3, %r5 : !d, !r -> !d, !r
    scf.yield %d4, %t3, %r3, %u5 : !d, !t, !r, !t
  }
  %d10, %t10 = pulse.drive %d9, %x, %t9 : !d, !w, !t -> !d, !t
  return
}
