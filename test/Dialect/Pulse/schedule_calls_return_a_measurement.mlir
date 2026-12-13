// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --split-input-file "--pulse-schedule-asap=readout-latency=10" --pulse-verify | FileCheck %s --check-prefixes=CHECK,ASAP
// RUN: cudaq-pulse-opt %s --split-input-file "--pulse-schedule-alap=readout-latency=10" --pulse-verify | FileCheck %s --check-prefixes=CHECK,ALAP
// RUN: cudaq-pulse-opt %s --split-input-file "--pulse-schedule-rcp=readout-latency=10 max-drives=1" --pulse-verify | FileCheck %s --check-prefixes=CHECK,RCP
// RUN: cudaq-pulse-opt %s --split-input-file "--pulse-schedule-rcp=readout-latency=10 max-drives=1 alap" --pulse-verify | FileCheck %s --check-prefixes=CHECK,ALAPRCP
// RUN: cudaq-pulse-opt %s --split-input-file "--pulse-schedule-asap=readout-latency=10" --pulse-verify --pulse-expand-calls --pulse-verify | FileCheck %s --check-prefix=WRITTEN
// RUN: cudaq-pulse-opt %s --split-input-file "--pulse-schedule-alap=readout-latency=10" "--pulse-frame-changes=readout-latency=10" --pulse-verify | FileCheck %s --check-prefix=TONE

// A function a pulse.call runs may return the measurements its readouts
// make. The schedule passes place the call and keep it, and what reads the
// measurement waits for it as for a readout written in place: the readout's
// end, then the feedback latency (10 cycles here).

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

// A readout of a qudit takes both its lines. The sync of the two lines is
// the definition's own: the call waits for the drive line, so the readout
// follows the qudit's gates.
func.func private @read(%d: !d, %dt: !t, %r: !r, %rt: !t) -> (!d, !t, !r, !t, !m) attributes {pulse.length_cycles = 64 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  %n = arith.constant 64 : i64
  %amp = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !w
  %s:2 = pulse.sync %d, %r : !d, !r -> !d, !r
  %r1, %rt1, %m = pulse.readout %s#1, %w, %rt, iq <{duration_cycles = 64 : i64, start_cycles = 0 : i64}> : !r, !w, !t -> !r, !t, !m
  return %s#0, %dt, %r1, %rt1, %m : !d, !t, !r, !t, !m
}

// A sync after the readout as well holds the drive line to its end.
func.func private @read_held(%d: !d, %dt: !t, %r: !r, %rt: !t) -> (!d, !t, !r, !t, !m) attributes {pulse.length_cycles = 64 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  %n = arith.constant 64 : i64
  %amp = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !w
  %s:2 = pulse.sync %d, %r : !d, !r -> !d, !r
  %r1, %rt1, %m = pulse.readout %s#1, %w, %rt, iq <{duration_cycles = 64 : i64, start_cycles = 0 : i64}> : !r, !w, !t -> !r, !t, !m
  %e:2 = pulse.sync %s#0, %r1 : !d, !r -> !d, !r
  return %e#0, %dt, %e#1, %rt1, %m : !d, !t, !r, !t, !m
}

// A readout definition that takes the drive line and does nothing with it
// orders nothing: the call hands the line on untouched and does not hold
// it, so the readout starts beside the qudit's gate. The sync is what
// orders a readout after its qudit's gates.
func.func private @read_alone(%d: !d, %dt: !t, %r: !r, %rt: !t) -> (!d, !t, !r, !t, !m) attributes {pulse.length_cycles = 64 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  %n = arith.constant 64 : i64
  %amp = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !w
  %r1, %rt1, %m = pulse.readout %r, %w, %rt, iq <{duration_cycles = 64 : i64, start_cycles = 0 : i64}> : !r, !w, !t -> !r, !t, !m
  return %d, %dt, %r1, %rt1, %m : !d, !t, !r, !t, !m
}

// The readout follows the gate on its qudit, and the gate the branch on its
// measurement applies starts 10 cycles after the readout ends.
// CHECK-LABEL: func.func @after_its_gates(
// CHECK: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
// CHECK: pulse.call @read({{.*}}<{duration_cycles = 64 : i64, start_cycles = 40 : i64}>
// CHECK: scf.if
// CHECK: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 114 : i64}>
// CHECK-NOT: {{pulse\.(drive|readout) %}}
// CHECK-NOT: pulse.schedule_block
// WRITTEN-LABEL: func.func @after_its_gates(
// WRITTEN-NOT: pulse.call
// WRITTEN: pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
// WRITTEN: pulse.sync
// WRITTEN: pulse.readout {{.*}}<{duration_cycles = 64 : i64, start_cycles = 40 : i64}>
// WRITTEN: scf.if
// WRITTEN: pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 114 : i64}>
func.func @after_its_gates(%q0: !pulse.qudit, %q1: !pulse.qudit) {
  %d0, %dt0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
  %r0, %rt0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
  %d1, %dt1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %a:2 = pulse.call @x(%d0, %dt0) : (!d, !t) -> (!d, !t)
  %b:5 = pulse.call @read(%a#0, %a#1, %r0, %rt0) : (!d, !t, !r, !t) -> (!d, !t, !r, !t, !m)
  %bit = pulse.is_set %b#4 : !m -> i1
  %c:2 = scf.if %bit -> (!d, !t) {
    %e:2 = pulse.call @x(%d1, %dt1) : (!d, !t) -> (!d, !t)
    scf.yield %e#0, %e#1 : !d, !t
  } else {
    scf.yield %d1, %dt1 : !d, !t
  }
  return
}

// A change of a tone in the arm of a branch on a measurement a call
// returns is placed where it is with the readout written in place: once the
// outcome is usable, the readout's end plus the latency (104 + 10), not where
// the tone was free before the readout (0).
// TONE-LABEL: func.func @a_tone_change_in_the_arm(
// TONE: pulse.call @read({{.*}}<{duration_cycles = 64 : i64, start_cycles = 40 : i64}>
// TONE: scf.if
// TONE: pulse.shift_phase {{.*}}<{duration_cycles = 0 : i64, start_cycles = 114 : i64}>
// TONE: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 114 : i64}>
func.func @a_tone_change_in_the_arm(%q0: !pulse.qudit, %q1: !pulse.qudit) {
  %d0, %dt0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
  %r0, %rt0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
  %d1, %dt1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %quarter = arith.constant 0.25 : f64
  %a:2 = pulse.call @x(%d0, %dt0) : (!d, !t) -> (!d, !t)
  %b:5 = pulse.call @read(%a#0, %a#1, %r0, %rt0) : (!d, !t, !r, !t) -> (!d, !t, !r, !t, !m)
  %bit = pulse.is_set %b#4 : !m -> i1
  %c:2 = scf.if %bit -> (!d, !t) {
    %turned = pulse.shift_phase %dt1, %quarter : !t, f64 -> !t
    %e:2 = pulse.call @x(%d1, %turned) : (!d, !t) -> (!d, !t)
    scf.yield %e#0, %e#1 : !d, !t
  } else {
    scf.yield %d1, %dt1 : !d, !t
  }
  return
}

// CHECK-LABEL: func.func @without_the_sync(
// ASAP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
// ALAP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 74 : i64}>
// RCP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
// ALAPRCP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 34 : i64}>
// CHECK: pulse.call @read_alone({{.*}}<{duration_cycles = 64 : i64, start_cycles = 0 : i64}>
// CHECK: scf.if
// CHECK: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 74 : i64}>
func.func @without_the_sync(%q0: !pulse.qudit, %q1: !pulse.qudit) {
  %d0, %dt0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
  %r0, %rt0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
  %d1, %dt1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %a:2 = pulse.call @x(%d0, %dt0) : (!d, !t) -> (!d, !t)
  %b:5 = pulse.call @read_alone(%a#0, %a#1, %r0, %rt0) : (!d, !t, !r, !t) -> (!d, !t, !r, !t, !m)
  %bit = pulse.is_set %b#4 : !m -> i1
  %c:2 = scf.if %bit -> (!d, !t) {
    %e:2 = pulse.call @x(%d1, %dt1) : (!d, !t) -> (!d, !t)
    scf.yield %e#0, %e#1 : !d, !t
  } else {
    scf.yield %d1, %dt1 : !d, !t
  }
  return
}

// With the sync after the readout the next gate on the qudit waits for the
// readout's end; with one sync it starts at once. Under the policies with
// resource limits the readout line is held for the latency after the
// readout, and the sync after it waits for that, as in place (74).
// CHECK-LABEL: func.func @held_to_its_end(
// CHECK: pulse.call @read_held({{.*}}<{duration_cycles = 64 : i64, start_cycles = 0 : i64}>
// ASAP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 64 : i64}>
// ASAP: pulse.call @read({{.*}}<{duration_cycles = 64 : i64, start_cycles = 104 : i64}>
// ASAP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 104 : i64}>
// ALAP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 64 : i64}>
// ALAP: pulse.call @read({{.*}}<{duration_cycles = 64 : i64, start_cycles = 104 : i64}>
// RCP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 74 : i64}>
// RCP: pulse.call @read({{.*}}<{duration_cycles = 64 : i64, start_cycles = 114 : i64}>
// RCP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 114 : i64}>
// ALAPRCP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 74 : i64}>
// ALAPRCP: pulse.call @read({{.*}}<{duration_cycles = 64 : i64, start_cycles = 114 : i64}>
func.func @held_to_its_end(%q0: !pulse.qudit) {
  %d0, %dt0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
  %r0, %rt0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
  %a:5 = pulse.call @read_held(%d0, %dt0, %r0, %rt0) : (!d, !t, !r, !t) -> (!d, !t, !r, !t, !m)
  %b:2 = pulse.call @x(%a#0, %a#1) : (!d, !t) -> (!d, !t)
  %c:5 = pulse.call @read(%b#0, %b#1, %a#2, %a#3) : (!d, !t, !r, !t) -> (!d, !t, !r, !t, !m)
  %e:2 = pulse.call @x(%c#0, %c#1) : (!d, !t) -> (!d, !t)
  return
}

// A kept loop whose round reads out with a call and branches on the
// measurement of the round before, carried in its iteration arguments: the
// loop stays rolled, and each round's branch waits for the readout before.
// CHECK-LABEL: func.func @a_carried_measurement(
// CHECK: pulse.call @read({{.*}}<{duration_cycles = 64 : i64, start_cycles = 0 : i64}>
// CHECK: scf.for
// CHECK: scf.if
// CHECK: pulse.call @x({{.*}}period_cycles = array<i64: 114>, start_cycles = 74 : i64}>
// CHECK: pulse.call @read({{.*}}period_cycles = array<i64: 114>, start_cycles = 114 : i64}>
// CHECK-NOT: {{pulse\.(drive|readout) %}}
func.func @a_carried_measurement(%q0: !pulse.qudit) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %d0, %dt0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
  %r0, %rt0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
  %a:5 = pulse.call @read(%d0, %dt0, %r0, %rt0) : (!d, !t, !r, !t) -> (!d, !t, !r, !t, !m)
  %out:5 = scf.for %i = %c0 to %c3 step %c1 iter_args(%d = %a#0, %dt = %a#1, %r = %a#2, %rt = %a#3, %m = %a#4) -> (!d, !t, !r, !t, !m) {
    %bit = pulse.is_set %m : !m -> i1
    %e:2 = scf.if %bit -> (!d, !t) {
      %f:2 = pulse.call @x(%d, %dt) : (!d, !t) -> (!d, !t)
      scf.yield %f#0, %f#1 : !d, !t
    } else {
      scf.yield %d, %dt : !d, !t
    }
    %g:5 = pulse.call @read(%e#0, %e#1, %r, %rt) : (!d, !t, !r, !t) -> (!d, !t, !r, !t, !m)
    scf.yield %g#0, %g#1, %g#2, %g#3, %g#4 : !d, !t, !r, !t, !m
  }
  return
}

// The measurement of a kept loop's last round, read after the loop: the
// branch waits for the third round's readout (192 to 256), then the
// latency. Under the policies with resource limits a round's readout line
// is held for the latency, so the rounds are 74 apart (222 to 286).
// CHECK-LABEL: func.func @the_last_round_read_after_the_loop(
// CHECK: scf.for
// ASAP: pulse.call @x({{.*}}period_cycles = array<i64: 64>, start_cycles = 0 : i64}>
// ALAP: pulse.call @x({{.*}}period_cycles = array<i64: 64>, start_cycles = 24 : i64}>
// RCP: pulse.call @x({{.*}}period_cycles = array<i64: 74>, start_cycles = 0 : i64}>
// ALAPRCP: pulse.call @x({{.*}}period_cycles = array<i64: 74>, start_cycles = 34 : i64}>
// ASAP: pulse.call @read({{.*}}period_cycles = array<i64: 64>, start_cycles = 64 : i64}>
// ALAP: pulse.call @read({{.*}}period_cycles = array<i64: 64>, start_cycles = 64 : i64}>
// RCP: pulse.call @read({{.*}}period_cycles = array<i64: 74>, start_cycles = 74 : i64}>
// ALAPRCP: pulse.call @read({{.*}}period_cycles = array<i64: 74>, start_cycles = 74 : i64}>
// CHECK: scf.if
// ASAP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 266 : i64}>
// ALAP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 266 : i64}>
// RCP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 296 : i64}>
// ALAPRCP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 296 : i64}>
func.func @the_last_round_read_after_the_loop(%q0: !pulse.qudit, %q1: !pulse.qudit) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %d0, %dt0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
  %r0, %rt0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
  %d1, %dt1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %first:5 = pulse.call @read(%d0, %dt0, %r0, %rt0) : (!d, !t, !r, !t) -> (!d, !t, !r, !t, !m)
  %out:5 = scf.for %i = %c0 to %c3 step %c1 iter_args(%d = %first#0, %dt = %first#1, %r = %first#2, %rt = %first#3, %m = %first#4) -> (!d, !t, !r, !t, !m) {
    %a:2 = pulse.call @x(%d, %dt) : (!d, !t) -> (!d, !t)
    %b:5 = pulse.call @read(%a#0, %a#1, %r, %rt) : (!d, !t, !r, !t) -> (!d, !t, !r, !t, !m)
    scf.yield %b#0, %b#1, %b#2, %b#3, %b#4 : !d, !t, !r, !t, !m
  }
  %bit = pulse.is_set %out#4 : !m -> i1
  %c:2 = scf.if %bit -> (!d, !t) {
    %e:2 = pulse.call @x(%d1, %dt1) : (!d, !t) -> (!d, !t)
    scf.yield %e#0, %e#1 : !d, !t
  } else {
    scf.yield %d1, %dt1 : !d, !t
  }
  return
}

// -----

// A readout line whose readouts end late (a fine delay, 1 cycle on qudit
// 0's): a measurement a call returns is ready later by the delay of the
// qudit it is called on, not that of the qudit the definition was first
// called on.

!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
!m = !pulse.measurement

module attributes {pulse.qudit_count = 3 : i64,
    pulse.control_system = #pulse.control_system<clock_period_fs = 500000,
      lines = [#pulse.line<readout, qudits = [0], fine_cycles = 1>]>} {

func.func private @x(%d: !d, %t: !t) -> (!d, !t) attributes {pulse.length_cycles = 40 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  %n = arith.constant 40 : i64
  %amp = arith.constant 0.25 : f64
  %zero = arith.constant 0.0 : f64
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !w
  %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !d, !w, !t -> !d, !t
  return %d1, %t1 : !d, !t
}

func.func private @read(%d: !d, %dt: !t, %r: !r, %rt: !t) -> (!d, !t, !r, !t, !m) attributes {pulse.length_cycles = 64 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  %n = arith.constant 64 : i64
  %amp = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !w
  %s:2 = pulse.sync %d, %r : !d, !r -> !d, !r
  %r1, %rt1, %m = pulse.readout %s#1, %w, %rt, iq <{duration_cycles = 64 : i64, start_cycles = 0 : i64}> : !r, !w, !t -> !r, !t, !m
  return %s#0, %dt, %r1, %rt1, %m : !d, !t, !r, !t, !m
}

// CHECK-LABEL: func.func @per_qudit(
// ASAP: pulse.call @read({{.*}}<{duration_cycles = 64 : i64, start_cycles = 0 : i64}>
// ALAP: pulse.call @read({{.*}}<{duration_cycles = 64 : i64, start_cycles = 51 : i64}>
// RCP: pulse.call @read({{.*}}<{duration_cycles = 64 : i64, start_cycles = 0 : i64}>
// ALAPRCP: pulse.call @read({{.*}}<{duration_cycles = 64 : i64, start_cycles = 41 : i64}>
// CHECK: pulse.call @read({{.*}}<{duration_cycles = 64 : i64, start_cycles = 0 : i64}>
// CHECK: scf.if
// CHECK: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 75 : i64}>
// WRITTEN-LABEL: func.func @per_qudit(
// WRITTEN: pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 75 : i64}>
func.func @per_qudit() {
  %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %q2 = pulse.qudit_alloc {qudit = 2 : i64} : !pulse.qudit
  %d0, %dt0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
  %r0, %rt0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
  %d1, %dt1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %r1, %rt1 = pulse.get_readout_line %q1 : (!pulse.qudit) -> (!r, !t)
  %d2, %dt2 = pulse.get_drive_line %q2 : (!pulse.qudit) -> (!d, !t)
  %a:5 = pulse.call @read(%d1, %dt1, %r1, %rt1) : (!d, !t, !r, !t) -> (!d, !t, !r, !t, !m)
  %b:5 = pulse.call @read(%d0, %dt0, %r0, %rt0) : (!d, !t, !r, !t) -> (!d, !t, !r, !t, !m)
  %bit = pulse.is_set %b#4 : !m -> i1
  %c:2 = scf.if %bit -> (!d, !t) {
    %e:2 = pulse.call @x(%d2, %dt2) : (!d, !t) -> (!d, !t)
    scf.yield %e#0, %e#1 : !d, !t
  } else {
    scf.yield %d2, %dt2 : !d, !t
  }
  return
}
}

// -----

// A definition may return one measurement more than once; the pass that
// places phase and frequency changes stands in for its readout once.
// Under the policies with resource limits a readout call's line is free
// the feedback latency after its readout ends, as a readout's in place; the
// fine delay of the line (3 cycles on qudit 0's) moves its measurement, not
// the line.

!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
!m = !pulse.measurement

module attributes {pulse.qudit_count = 2 : i64,
    pulse.control_system = #pulse.control_system<clock_period_fs = 500000,
      lines = [#pulse.line<readout, qudits = [0], fine_cycles = 3>]>} {

func.func private @x(%d: !d, %t: !t) -> (!d, !t) attributes {pulse.length_cycles = 40 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  %n = arith.constant 40 : i64
  %amp = arith.constant 0.25 : f64
  %zero = arith.constant 0.0 : f64
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !w
  %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !d, !w, !t -> !d, !t
  return %d1, %t1 : !d, !t
}

func.func private @read(%d: !d, %dt: !t, %r: !r, %rt: !t) -> (!d, !t, !r, !t, !m) attributes {pulse.length_cycles = 64 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  %n = arith.constant 64 : i64
  %amp = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !w
  %s:2 = pulse.sync %d, %r : !d, !r -> !d, !r
  %r1, %rt1, %m = pulse.readout %s#1, %w, %rt, iq <{duration_cycles = 64 : i64, start_cycles = 0 : i64}> : !r, !w, !t -> !r, !t, !m
  return %s#0, %dt, %r1, %rt1, %m : !d, !t, !r, !t, !m
}

func.func private @dup(%d: !d, %dt: !t, %r: !r, %rt: !t) -> (!d, !t, !r, !t, !m, !m) attributes {pulse.length_cycles = 64 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  %n = arith.constant 64 : i64
  %amp = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !w
  %s:2 = pulse.sync %d, %r : !d, !r -> !d, !r
  %r1, %rt1, %m = pulse.readout %s#1, %w, %rt, iq <{duration_cycles = 64 : i64, start_cycles = 0 : i64}> : !r, !w, !t -> !r, !t, !m
  return %s#0, %dt, %r1, %rt1, %m, %m : !d, !t, !r, !t, !m, !m
}

// The branch's tone change is placed with the readout stood in for, as
// where the measurement is returned once, not before the measurement: once
// the outcome is usable, 104 + the latency 10 + the line's fine delay 3.
// CHECK-LABEL: func.func @a_measurement_returned_twice(
// CHECK: pulse.call @dup({{.*}}<{duration_cycles = 64 : i64, start_cycles = 40 : i64}>
// CHECK: scf.if
// CHECK: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 117 : i64}>
// TONE-LABEL: func.func @a_measurement_returned_twice(
// TONE: pulse.call @dup({{.*}}<{duration_cycles = 64 : i64, start_cycles = 40 : i64}>
// TONE: scf.if
// TONE: pulse.shift_phase {{.*}}<{duration_cycles = 0 : i64, start_cycles = 117 : i64}>
// TONE: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 117 : i64}>
func.func @a_measurement_returned_twice() {
  %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %d0, %dt0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
  %r0, %rt0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
  %d1, %dt1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %ph = arith.constant 0.25 : f64
  %a:2 = pulse.call @x(%d0, %dt0) : (!d, !t) -> (!d, !t)
  %b:6 = pulse.call @dup(%a#0, %a#1, %r0, %rt0) : (!d, !t, !r, !t) -> (!d, !t, !r, !t, !m, !m)
  %bit = pulse.is_set %b#5 : !m -> i1
  %c:2 = scf.if %bit -> (!d, !t) {
    %turned = pulse.shift_phase %dt1, %ph : !t, f64 -> !t
    %e:2 = pulse.call @x(%d1, %turned) : (!d, !t) -> (!d, !t)
    scf.yield %e#0, %e#1 : !d, !t
  } else {
    scf.yield %d1, %dt1 : !d, !t
  }
  return
}

// Two readouts of one qudit, then a gate on it: each starts where it does
// in place (the second readout at 64, and 74 under the policies with
// resource limits; under alap_rcp the gate ends with the last pulse, 98),
// the fine delay aside.
// CHECK-LABEL: func.func @two_readouts_on_one_line(
// CHECK: pulse.call @read({{.*}}<{duration_cycles = 64 : i64, start_cycles = 0 : i64}>
// ASAP: pulse.call @read({{.*}}<{duration_cycles = 64 : i64, start_cycles = 64 : i64}>
// ASAP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 64 : i64}>
// ALAP: pulse.call @read({{.*}}<{duration_cycles = 64 : i64, start_cycles = 64 : i64}>
// ALAP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 88 : i64}>
// RCP: pulse.call @read({{.*}}<{duration_cycles = 64 : i64, start_cycles = 74 : i64}>
// RCP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 74 : i64}>
// ALAPRCP: pulse.call @read({{.*}}<{duration_cycles = 64 : i64, start_cycles = 74 : i64}>
// ALAPRCP: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 98 : i64}>
func.func @two_readouts_on_one_line() {
  %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %dt0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
  %r0, %rt0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
  %a:5 = pulse.call @read(%d0, %dt0, %r0, %rt0) : (!d, !t, !r, !t) -> (!d, !t, !r, !t, !m)
  %b:5 = pulse.call @read(%a#0, %a#1, %a#2, %a#3) : (!d, !t, !r, !t) -> (!d, !t, !r, !t, !m)
  %c:2 = pulse.call @x(%b#0, %b#1) : (!d, !t) -> (!d, !t)
  return
}

// CHECK-LABEL: func.func @two_readouts_on_one_line_in_place(
// CHECK: pulse.readout {{.*}}<{duration_cycles = 64 : i64, start_cycles = 0 : i64}>
// ASAP: pulse.readout {{.*}}<{duration_cycles = 64 : i64, start_cycles = 64 : i64}>
// ASAP: pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 64 : i64}>
// ALAP: pulse.readout {{.*}}<{duration_cycles = 64 : i64, start_cycles = 64 : i64}>
// ALAP: pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 88 : i64}>
// RCP: pulse.readout {{.*}}<{duration_cycles = 64 : i64, start_cycles = 74 : i64}>
// RCP: pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 74 : i64}>
// ALAPRCP: pulse.readout {{.*}}<{duration_cycles = 64 : i64, start_cycles = 74 : i64}>
// ALAPRCP: pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 98 : i64}>
func.func @two_readouts_on_one_line_in_place() {
  %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %dt0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
  %r0, %rt0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
  %n = arith.constant 64 : i64
  %n40 = arith.constant 40 : i64
  %amp = arith.constant 0.1 : f64
  %amp2 = arith.constant 0.25 : f64
  %zero = arith.constant 0.0 : f64
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !w
  %wx = pulse.square %n40, %amp2, %zero : i64, f64, f64 -> !w
  %s:2 = pulse.sync %d0, %r0 : !d, !r -> !d, !r
  %r1, %rt1, %m = pulse.readout %s#1, %w, %rt0, iq : !r, !w, !t -> !r, !t, !m
  %u:2 = pulse.sync %s#0, %r1 : !d, !r -> !d, !r
  %r2, %rt2, %m2 = pulse.readout %u#1, %w, %rt1, iq : !r, !w, !t -> !r, !t, !m
  %d1, %t1 = pulse.drive %u#0, %wx, %dt0 : !d, !w, !t -> !d, !t
  return
}
}
