// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --pulse-schedule-asap --pulse-verify | FileCheck %s --check-prefixes=CHECK,ASAP
// RUN: cudaq-pulse-opt %s --pulse-schedule-alap --pulse-verify | FileCheck %s --check-prefixes=CHECK,ALAP
// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=2" --pulse-verify | FileCheck %s --check-prefixes=CHECK,ASAP
// RUN: cudaq-pulse-opt %s --pulse-schedule-asap --pulse-expand-calls --pulse-verify | FileCheck %s --check-prefix=WRITTEN

// Qudit 0's drive line plays 3 cycles late. Each call is placed as its
// operations written where it is applied: those on that line, and the
// changes of its tone, start 3 cycles later than they are scheduled. A call
// starts at its first operation and states each operation's start in
// op_starts; @cx stays as it is and no copy of it is made. Written out,
// each line plays the operations where they would play written in place.

!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform

module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], delay_cycles = 3>, #pulse.line<drive, qudits = [1]>]>} {
  // CHECK-LABEL: func.func private @cx(
  // CHECK-SAME: pulse.length_cycles = 50 : i64, pulse.schedule_state = #pulse.schedule_state<timed>
  // CHECK: pulse.drive {{.*}}start_cycles = 0 : i64
  // CHECK: pulse.drive {{.*}}start_cycles = 20 : i64
  // CHECK: pulse.shift_phase {{.*}}start_cycles = 40 : i64
  // CHECK: pulse.drive {{.*}}start_cycles = 40 : i64
  func.func private @cx(%a: !d, %at: !t, %b: !d, %bt: !t) -> (!d, !t, !d, !t) attributes {pulse.length_cycles = 50 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
    %n = arith.constant 20 : i64
    %n10 = arith.constant 10 : i64
    %amp = arith.constant 0.25 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !w
    %w10 = pulse.square %n10, %amp, %zero : i64, f64, f64 -> !w
    %a1, %at1 = pulse.drive %a, %w, %at <{duration_cycles = 20 : i64, start_cycles = 0 : i64}> : !d, !w, !t -> !d, !t
    %s:2 = pulse.sync %a1, %b : !d, !d -> !d, !d
    %b1, %bt1 = pulse.drive %s#1, %w, %bt <{duration_cycles = 20 : i64, start_cycles = 20 : i64}> : !d, !w, !t -> !d, !t
    %at2 = pulse.shift_phase %at1, %amp <{duration_cycles = 0 : i64, start_cycles = 40 : i64}> : !t, f64 -> !t
    %a2, %at3 = pulse.drive %s#0, %w10, %at2 <{duration_cycles = 10 : i64, start_cycles = 40 : i64}> : !d, !w, !t -> !d, !t
    return %a2, %at3, %b1, %bt1 : !d, !t, !d, !t
  }
  // CHECK-NOT: @cx.delay

  // The second call has the line with the delay as its second line.
  // CHECK-LABEL: func.func @kept(
  // CHECK-SAME: pulse.schedule_state = #pulse.schedule_state<placed>
  // ASAP: pulse.call @cx({{.*}}<{duration_cycles = 37 : i64, op_starts = array<i64: 0, 17, 20, 20>, start_cycles = 3 : i64}>
  // ASAP: pulse.call @cx({{.*}}<{duration_cycles = 43 : i64, op_starts = array<i64: 0, 23, 20, 20>, start_cycles = 40 : i64}>
  // ASAP: pulse.call @cx({{.*}}<{duration_cycles = 37 : i64, op_starts = array<i64: 0, 17, 20, 20>, start_cycles = 83 : i64}>
  // ALAP: pulse.call @cx({{.*}}<{duration_cycles = 60 : i64, op_starts = array<i64: 0, 17, 50, 50>, start_cycles = 3 : i64}>
  // ALAP: pulse.call @cx({{.*}}<{duration_cycles = 60 : i64, op_starts = array<i64: 0, 23, 50, 50>, start_cycles = 40 : i64}>
  // ALAP: pulse.call @cx({{.*}}<{duration_cycles = 40 : i64, op_starts = array<i64: 0, 17, 30, 30>, start_cycles = 83 : i64}>
  // CHECK-NOT: @cx.delay
  // WRITTEN-LABEL: func.func @kept(
  // WRITTEN: pulse.drive {{.*}}start_cycles = 3 : i64
  // WRITTEN: pulse.drive {{.*}}start_cycles = 20 : i64
  // WRITTEN: pulse.shift_phase {{.*}}start_cycles = 23 : i64
  // WRITTEN: pulse.drive {{.*}}start_cycles = 23 : i64
  // WRITTEN: pulse.drive {{.*}}start_cycles = 40 : i64
  // WRITTEN: pulse.drive {{.*}}start_cycles = 63 : i64
  // WRITTEN: pulse.shift_phase {{.*}}start_cycles = 60 : i64
  // WRITTEN: pulse.drive {{.*}}start_cycles = 60 : i64
  // WRITTEN: pulse.drive {{.*}}start_cycles = 83 : i64
  // WRITTEN: pulse.drive {{.*}}start_cycles = 100 : i64
  // WRITTEN: pulse.shift_phase {{.*}}start_cycles = 103 : i64
  // WRITTEN: pulse.drive {{.*}}start_cycles = 103 : i64
  func.func @kept() {
    %qa = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %qb = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> (!d, !t)
    %b, %bt = pulse.get_drive_line %qb : (!pulse.qudit) -> (!d, !t)
    %g:4 = pulse.call @cx(%a, %at, %b, %bt) : (!d, !t, !d, !t) -> (!d, !t, !d, !t)
    %h:4 = pulse.call @cx(%g#2, %g#3, %g#0, %g#1) : (!d, !t, !d, !t) -> (!d, !t, !d, !t)
    %k:4 = pulse.call @cx(%h#2, %h#3, %h#0, %h#1) : (!d, !t, !d, !t) -> (!d, !t, !d, !t)
    return
  }
}
