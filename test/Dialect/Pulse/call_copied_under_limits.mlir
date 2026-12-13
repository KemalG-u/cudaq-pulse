// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --pulse-schedule-asap | FileCheck %s --check-prefixes=CHECK,ASAP
// RUN: cudaq-pulse-opt %s --pulse-schedule-alap | FileCheck %s --check-prefixes=CHECK,ALAP
// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=1" | FileCheck %s --check-prefixes=CHECK,COPY,RCP
// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=1 alap" | FileCheck %s --check-prefixes=CHECK,COPY,ALAPRCP
// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=1 switch-penalty=4" | FileCheck %s --check-prefix=PENALTY
// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=2" | FileCheck %s --check-prefix=FITS
// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=1" --pulse-verify --pulse-expand-calls --pulse-verify | FileCheck %s --check-prefix=WRITTEN
// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=1 alap" --pulse-verify > /dev/null

// Under resource limits a function with more pulses at once than may run
// at once is scheduled again under the limits, as a copy beside it, and the
// calls of it run the copy. Without limits, or where it keeps them, the
// function runs as it is written.

!d = !pulse.drive_line
!t = !pulse.tone

// Two drives at once, then a phase change of the second tone where its
// drive ends. The function itself is never changed.
// CHECK-LABEL: func.func private @both(
// CHECK-SAME: attributes {pulse.length_cycles = 40 : i64, pulse.schedule_state = #pulse.schedule_state<timed>}
// CHECK: pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
// CHECK: pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
// CHECK: pulse.shift_phase {{.*}}<{duration_cycles = 0 : i64, start_cycles = 40 : i64}>
func.func private @both(%a: !d, %at: !t, %b: !d, %bt: !t) -> (!d, !t, !d, !t) attributes {pulse.length_cycles = 40 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  %n = arith.constant 40 : i64
  %amp = arith.constant 0.25 : f64
  %zero = arith.constant 0.0 : f64
  %half = arith.constant 0.5 : f64
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %a1, %at1 = pulse.drive %a, %w, %at <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !d, !pulse.waveform, !t -> !d, !t
  %b1, %bt1 = pulse.drive %b, %w, %bt <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !d, !pulse.waveform, !t -> !d, !t
  %bt2 = pulse.shift_phase %bt1, %half <{duration_cycles = 0 : i64, start_cycles = 40 : i64}> : !t, f64 -> !t
  return %a1, %at1, %b1, %bt2 : !d, !t, !d, !t
}

// The copy, directly after it: the same operations, each line in the same
// order, the second drive after the first, and the change after it. It is
// scheduled forward under alap_rcp too, so both policies make the same copy.
// ASAP-NOT: limit
// ALAP-NOT: limit
// COPY-LABEL: func.func private @both.limit1.2(
// COPY-SAME: attributes {pulse.lane_limits = array<i64: 1, 2, 0, 0>, pulse.length_cycles = 80 : i64, pulse.schedule_state = #pulse.schedule_state<timed>, pulse.scheduled_from = @both}
// COPY: pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
// COPY: pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 40 : i64}>
// COPY: pulse.shift_phase {{.*}}<{duration_cycles = 0 : i64, start_cycles = 80 : i64}>
// COPY-NOT: func.func private @both.

// A switch penalty is the third number of the name.
// PENALTY-LABEL: func.func private @both.limit1.2.4(
// PENALTY-SAME: pulse.lane_limits = array<i64: 1, 2, 4, 0>, pulse.length_cycles = 84 : i64
// PENALTY: pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
// PENALTY: pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 44 : i64}>

// Where it keeps the limits, no copy is made.
// FITS-NOT: limit

// One drive: it keeps every limit, and runs as it is written.
// CHECK-LABEL: func.func private @x(
func.func private @x(%d: !d, %t: !t) -> (!d, !t) attributes {pulse.length_cycles = 40 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  %n = arith.constant 40 : i64
  %amp = arith.constant 0.25 : f64
  %zero = arith.constant 0.0 : f64
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !d, !pulse.waveform, !t -> !d, !t
  return %d1, %t1 : !d, !t
}

// Both calls of @both run the one copy, and last its length. As soon as
// possible each @both drives its second line where that line is free, as
// written in place: from cycle 0, beside @x, its first line after @x.
// CHECK-LABEL: func.func @main(
// ASAP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
// ASAP: pulse.call @both({{.*}}<{duration_cycles = 80 : i64, op_starts = array<i64: 40, 0, 40>, start_cycles = 0 : i64}>
// ASAP: pulse.call @both({{.*}}<{duration_cycles = 80 : i64, op_starts = array<i64: 40, 0, 40>, start_cycles = 40 : i64}>
// ALAP: pulse.call @both({{.*}}<{duration_cycles = 40 : i64, start_cycles = 80 : i64}>
// RCP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
// RCP: pulse.call @both.limit1.2({{.*}}<{duration_cycles = 80 : i64, start_cycles = 40 : i64}>
// RCP: pulse.call @both.limit1.2({{.*}}<{duration_cycles = 80 : i64, start_cycles = 120 : i64}>
// ALAPRCP: pulse.call @both.limit1.2({{.*}}duration_cycles = 80 : i64
// ALAPRCP: pulse.call @both.limit1.2({{.*}}duration_cycles = 80 : i64
func.func @main(%q0: !pulse.qudit, %q1: !pulse.qudit) {
  %a, %at = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
  %b, %bt = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %x:2 = pulse.call @x(%a, %at) : (!d, !t) -> (!d, !t)
  %r:4 = pulse.call @both(%x#0, %x#1, %b, %bt) : (!d, !t, !d, !t) -> (!d, !t, !d, !t)
  %s:4 = pulse.call @both(%r#0, %r#1, %r#2, %r#3) : (!d, !t, !d, !t) -> (!d, !t, !d, !t)
  return
}

// A second function that calls it shares the same copy.
// CHECK-LABEL: func.func @again(
// RCP: pulse.call @both.limit1.2({{.*}}<{duration_cycles = 80 : i64, start_cycles = 0 : i64}>
func.func @again(%q0: !pulse.qudit, %q1: !pulse.qudit) {
  %a, %at = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
  %b, %bt = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %r:4 = pulse.call @both(%a, %at, %b, %bt) : (!d, !t, !d, !t) -> (!d, !t, !d, !t)
  return
}

// Written out, no function a call ran is left, the copy's source included,
// and the drives are where the copy put them.
// WRITTEN-NOT: func.func private
// WRITTEN-LABEL: func.func @main(
// WRITTEN: pulse.drive {{.*}}start_cycles = 0 : i64
// WRITTEN: pulse.drive {{.*}}start_cycles = 40 : i64
// WRITTEN: pulse.drive {{.*}}start_cycles = 80 : i64
// WRITTEN: pulse.drive {{.*}}start_cycles = 120 : i64
// WRITTEN: pulse.drive {{.*}}start_cycles = 160 : i64
// WRITTEN-NOT: func.func private
