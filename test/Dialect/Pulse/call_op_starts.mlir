// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s | FileCheck %s
// RUN: cudaq-pulse-opt %s --pulse-expand-calls | FileCheck %s --check-prefix=WRITTEN

// A call that states op_starts gives the operations its callee places (its
// two drives and its tone change, in their order) those starts, relative
// to its own: written out, they start there and not where the callee has
// them. The starts print in the call's timing, in their sorted place.

!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform

func.func private @g(%a: !d, %at: !t, %b: !d, %bt: !t) -> (!d, !t, !d, !t) attributes {pulse.length_cycles = 40 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  %n = arith.constant 40 : i64
  %m = arith.constant 10 : i64
  %amp = arith.constant 0.25 : f64
  %zero = arith.constant 0.0 : f64
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !w
  %v = pulse.square %m, %amp, %zero : i64, f64, f64 -> !w
  %a1, %at1 = pulse.drive %a, %w, %at <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !d, !w, !t -> !d, !t
  %bt1 = pulse.shift_phase %bt, %amp <{duration_cycles = 0 : i64, start_cycles = 0 : i64}> : !t, f64 -> !t
  %b1, %bt2 = pulse.drive %b, %v, %bt1 <{duration_cycles = 10 : i64, start_cycles = 0 : i64}> : !d, !w, !t -> !d, !t
  return %a1, %at1, %b1, %bt2 : !d, !t, !d, !t
}

// CHECK-LABEL: func.func @placed(
// CHECK: pulse.call @g({{.*}}<{duration_cycles = 40 : i64, op_starts = array<i64: 0, 30, 30>, start_cycles = 8 : i64}>
// WRITTEN-LABEL: func.func @placed(
// WRITTEN: pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 8 : i64}>
// WRITTEN: pulse.shift_phase {{.*}}<{duration_cycles = 0 : i64, start_cycles = 38 : i64}>
// WRITTEN: pulse.drive {{.*}}<{duration_cycles = 10 : i64, start_cycles = 38 : i64}>
func.func @placed(%a: !d, %at: !t, %b: !d, %bt: !t) -> (!d, !t, !d, !t) {
  %r:4 = pulse.call @g(%a, %at, %b, %bt) <{duration_cycles = 40 : i64, op_starts = array<i64: 0, 30, 30>, start_cycles = 8 : i64}> : (!d, !t, !d, !t) -> (!d, !t, !d, !t)
  return %r#0, %r#1, %r#2, %r#3 : !d, !t, !d, !t
}
