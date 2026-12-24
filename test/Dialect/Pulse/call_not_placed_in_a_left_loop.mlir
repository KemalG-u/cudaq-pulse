// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --verify-diagnostics --pulse-schedule-asap
// RUN: cudaq-pulse-opt %s --verify-diagnostics --pulse-schedule-alap

// A loop that is left at run time in a kernel that calls another with
// pulse.call is not scheduled yet: the schedule pass on a module that holds
// calls refuses the loop where it is left, and places no call of the
// function.

!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
!m = !pulse.measurement

func.func private @x(%d: !d, %t: !t) -> (!d, !t) attributes {pulse.length_cycles = 40 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  %n = arith.constant 40 : i64
  %amp = arith.constant 0.25 : f64
  %zero = arith.constant 0.0 : f64
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !w
  %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !d, !w, !t -> !d, !t
  return %d1, %t1 : !d, !t
}

func.func @main(%q: !pulse.qudit) {
  %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
  %r0, %u0 = pulse.get_readout_line %q : (!pulse.qudit) -> (!r, !t)
  %amp = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %c400 = arith.constant 400 : i64
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %true = arith.constant true
  %ro = pulse.square %c400, %amp, %zero : i64, f64, f64 -> !w
  %d9, %t9, %r9, %u9 = scf.for %i = %c0 to %c16 step %c1 iter_args(%d = %d0, %t = %t0, %r = %r0, %u = %u0) -> (!d, !t, !r, !t) {
    %r1, %u1, %m = pulse.readout %r, %ro, %u, iq : !r, !w, !t -> !r, !t, !m
    %d1, %r2 = pulse.sync %d, %r1 : !d, !r -> !d, !r
    %one = pulse.is_set %m : !m -> i1
    %zero_read = arith.xori %one, %true : i1
    // expected-error @+1 {{a loop that is left at run time (pulse.leave_if) in a kernel that calls another with pulse.call is not scheduled yet}}
    %d5, %t5, %r5, %u5 = pulse.leave_if %zero_read, %d1, %t, %r2, %u1 : !d, !t, !r, !t
    %d3, %t3 = pulse.call @x(%d5, %t5) : (!d, !t) -> (!d, !t)
    %d4, %r3 = pulse.sync %d3, %r5 : !d, !r -> !d, !r
    scf.yield %d4, %t3, %r3, %u5 : !d, !t, !r, !t
  }
  %d10, %t10 = pulse.call @x(%d9, %t9) : (!d, !t) -> (!d, !t)
  return
}
