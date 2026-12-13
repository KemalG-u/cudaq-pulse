// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --pulse-schedule-asap | FileCheck %s --check-prefixes=CHECK,ASAP
// RUN: cudaq-pulse-opt %s --pulse-schedule-alap | FileCheck %s --check-prefixes=CHECK,ALAP
// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=1" | FileCheck %s --check-prefixes=CHECK,RCP
// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=1 alap" | FileCheck %s --check-prefixes=CHECK,ALAPRCP
// RUN: cudaq-pulse-opt %s --pulse-schedule-asap --pulse-verify --pulse-expand-calls --pulse-verify | FileCheck %s --check-prefix=WRITTEN
// RUN: cudaq-pulse-opt %s --pulse-schedule-alap --pulse-verify > /dev/null
// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=1" --pulse-verify > /dev/null
// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=1 alap" --pulse-verify > /dev/null

// The schedule passes place a pulse.call that states no start by the
// footprint of the function it runs, and the call stays a call: the
// function's operations are not copied to where it is called.

!d = !pulse.drive_line
!t = !pulse.tone

// A function a call runs is scheduled on its own and keeps that schedule.
// CHECK-LABEL: func.func private @x(
// CHECK: pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
func.func private @x(%d: !d, %t: !t) -> (!d, !t) attributes {pulse.length_cycles = 40 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  %n = arith.constant 40 : i64
  %amp = arith.constant 0.25 : f64
  %zero = arith.constant 0.0 : f64
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !d, !pulse.waveform, !t -> !d, !t
  return %d1, %t1 : !d, !t
}

// Its second line is driven first, its first line only from its cycle 40:
// the first line is free for the caller until then.
// CHECK-LABEL: func.func private @late(
func.func private @late(%c: !d, %ct: !t, %u: !d, %ut: !t) -> (!d, !t, !d, !t) attributes {pulse.length_cycles = 64 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  %n40 = arith.constant 40 : i64
  %n24 = arith.constant 24 : i64
  %amp = arith.constant 0.2 : f64
  %zero = arith.constant 0.0 : f64
  %w40 = pulse.square %n40, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %w24 = pulse.square %n24, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %u1, %ut1 = pulse.drive %u, %w40, %ut <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !d, !pulse.waveform, !t -> !d, !t
  %s:2 = pulse.sync %c, %u1 : !d, !d -> !d, !d
  %c1, %ct1 = pulse.drive %s#0, %w24, %ct <{duration_cycles = 24 : i64, start_cycles = 40 : i64}> : !d, !pulse.waveform, !t -> !d, !t
  return %c1, %ct1, %s#1, %ut1 : !d, !t, !d, !t
}

// @late starts beside the first @x, whose line it needs only from its cycle
// 40, and the second @x starts where @late returns its second line. As late
// as possible @late drives its first line last, where that line's drive
// ends with the program, as written in place. With one drive at a time,
// each pulse of a call takes the lane in its turn.
// CHECK-LABEL: func.func @straight(
// CHECK-SAME: pulse.schedule_state = #pulse.schedule_state<timed>
// CHECK: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
// ASAP: pulse.call @late({{.*}}<{duration_cycles = 64 : i64, start_cycles = 0 : i64}>
// ASAP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 40 : i64}>
// ALAP: pulse.call @late({{.*}}<{duration_cycles = 80 : i64, op_starts = array<i64: 0, 56>, start_cycles = 0 : i64}>
// ALAP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 40 : i64}>
// RCP: pulse.call @late({{.*}}<{duration_cycles = 64 : i64, start_cycles = 40 : i64}>
// RCP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 104 : i64}>
// ALAPRCP: pulse.call @late({{.*}}<{duration_cycles = 64 : i64, start_cycles = 40 : i64}>
// ALAPRCP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 104 : i64}>
// CHECK-NOT: {{pulse\.drive %}}
// CHECK-NOT: pulse.schedule_block

// With its calls written out the program passes every check, and holds the
// drives where the calls put them.
// WRITTEN-LABEL: func.func @straight(
// WRITTEN-NOT: pulse.call
// WRITTEN: pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
// WRITTEN: pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
// WRITTEN: pulse.drive {{.*}}<{duration_cycles = 24 : i64, start_cycles = 40 : i64}>
// WRITTEN: pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 40 : i64}>
// WRITTEN-NOT: pulse.call
func.func @straight(%qa: !pulse.qudit, %qb: !pulse.qudit) {
  %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> (!d, !t)
  %b, %bt = pulse.get_drive_line %qb : (!pulse.qudit) -> (!d, !t)
  %a1, %at1 = pulse.call @x(%a, %at) : (!d, !t) -> (!d, !t)
  %r:4 = pulse.call @late(%a1, %at1, %b, %bt) : (!d, !t, !d, !t) -> (!d, !t, !d, !t)
  %b2, %bt2 = pulse.call @x(%r#2, %r#3) : (!d, !t) -> (!d, !t)
  return
}

// A call in a loop states the loop's period, as a timed operation does. A
// round is 64 cycles though its two calls last 104: the next round's @late
// drives its second line while this round's @x drives the first. As soon
// as possible, written in place, that drive starts from cycle 40 of the
// round before, where the second line is free: the first round differs
// from the others and is placed before the loop, and in the rest @late
// drives its first line 64 cycles after its second.
// CHECK-LABEL: func.func @rolled(
// ASAP: pulse.call @late({{.*}}<{duration_cycles = 64 : i64, start_cycles = 0 : i64}>
// ASAP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 64 : i64}>
// CHECK: scf.for
// ASAP: pulse.call @late({{.*}}<{duration_cycles = 88 : i64, op_starts = array<i64: 0, 64>, period_cycles = array<i64: 64>, start_cycles = 40 : i64}>
// ASAP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, period_cycles = array<i64: 64>, start_cycles = 128 : i64}>
// ALAP: pulse.call @late({{.*}}<{duration_cycles = 64 : i64, period_cycles = array<i64: 64>, start_cycles = 0 : i64}>
// ALAP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, period_cycles = array<i64: 64>, start_cycles = 64 : i64}>
// RCP: pulse.call @late({{.*}}<{duration_cycles = 64 : i64, period_cycles = array<i64: 104>, start_cycles = 0 : i64}>
// RCP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, period_cycles = array<i64: 104>, start_cycles = 64 : i64}>
// ALAPRCP: pulse.call @late({{.*}}<{duration_cycles = 64 : i64, period_cycles = array<i64: 104>, start_cycles = 0 : i64}>
// ALAPRCP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, period_cycles = array<i64: 104>, start_cycles = 64 : i64}>
// CHECK-NOT: pulse.schedule_block
func.func @rolled(%qa: !pulse.qudit, %qb: !pulse.qudit) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> (!d, !t)
  %b, %bt = pulse.get_drive_line %qb : (!pulse.qudit) -> (!d, !t)
  %out:4 = scf.for %i = %c0 to %c3 step %c1 iter_args(%l = %a, %lt = %at, %m = %b, %mt = %bt) -> (!d, !t, !d, !t) {
    %r:4 = pulse.call @late(%l, %lt, %m, %mt) : (!d, !t, !d, !t) -> (!d, !t, !d, !t)
    %l2, %lt2 = pulse.call @x(%r#0, %r#1) : (!d, !t) -> (!d, !t)
    scf.yield %l2, %lt2, %r#2, %r#3 : !d, !t, !d, !t
  }
  return
}

// Two calls on lines of their own: together unless one drive may run at a
// time.
// CHECK-LABEL: func.func @two_lines(
// CHECK: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
// ASAP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
// ALAP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
// RCP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 40 : i64}>
// ALAPRCP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 40 : i64}>
func.func @two_lines(%qa: !pulse.qudit, %qb: !pulse.qudit) {
  %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> (!d, !t)
  %b, %bt = pulse.get_drive_line %qb : (!pulse.qudit) -> (!d, !t)
  %a1, %at1 = pulse.call @x(%a, %at) : (!d, !t) -> (!d, !t)
  %b1, %bt1 = pulse.call @x(%b, %bt) : (!d, !t) -> (!d, !t)
  return
}

// One call on the first line, two on the second: as late as possible the
// first line's call ends with the program.
// CHECK-LABEL: func.func @uneven(
// ASAP: pulse.call @x({{.*}}start_cycles = 0 : i64}>
// ALAP: pulse.call @x({{.*}}start_cycles = 40 : i64}>
// RCP: pulse.call @x({{.*}}start_cycles = 0 : i64}>
// ALAPRCP: pulse.call @x({{.*}}start_cycles = 0 : i64}>
// ASAP: pulse.call @x({{.*}}start_cycles = 0 : i64}>
// ALAP: pulse.call @x({{.*}}start_cycles = 0 : i64}>
// RCP: pulse.call @x({{.*}}start_cycles = 40 : i64}>
// ALAPRCP: pulse.call @x({{.*}}start_cycles = 40 : i64}>
// ASAP: pulse.call @x({{.*}}start_cycles = 40 : i64}>
// ALAP: pulse.call @x({{.*}}start_cycles = 40 : i64}>
// RCP: pulse.call @x({{.*}}start_cycles = 80 : i64}>
// ALAPRCP: pulse.call @x({{.*}}start_cycles = 80 : i64}>
func.func @uneven(%qa: !pulse.qudit, %qb: !pulse.qudit) {
  %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> (!d, !t)
  %b, %bt = pulse.get_drive_line %qb : (!pulse.qudit) -> (!d, !t)
  %a1, %at1 = pulse.call @x(%a, %at) : (!d, !t) -> (!d, !t)
  %b1, %bt1 = pulse.call @x(%b, %bt) : (!d, !t) -> (!d, !t)
  %b2, %bt2 = pulse.call @x(%b1, %bt1) : (!d, !t) -> (!d, !t)
  return
}
