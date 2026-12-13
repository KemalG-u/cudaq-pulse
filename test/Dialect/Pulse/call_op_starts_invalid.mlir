// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --split-input-file --verify-diagnostics --pulse-expand-calls

// The op_starts a call states lie within its duration, on a placed call,
// one for each operation its callee places.
!d = !pulse.drive_line
!t = !pulse.tone

func.func private @x(%d: !d, %t: !t) -> (!d, !t) attributes {pulse.length_cycles = 0 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  return %d, %t : !d, !t
}

func.func @outside(%d: !d, %t: !t) -> (!d, !t) {
  // expected-error @+1 {{states an op_start of 50 cycles, outside its 40 cycles}}
  %r:2 = pulse.call @x(%d, %t) <{duration_cycles = 40 : i64, op_starts = array<i64: 50>, start_cycles = 0 : i64}> : (!d, !t) -> (!d, !t)
  return %r#0, %r#1 : !d, !t
}

// -----

!d = !pulse.drive_line
!t = !pulse.tone

func.func private @x(%d: !d, %t: !t) -> (!d, !t) attributes {pulse.length_cycles = 0 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  return %d, %t : !d, !t
}

func.func @unplaced(%d: !d, %t: !t) -> (!d, !t) {
  // expected-error @+1 {{states op_starts but is not placed}}
  %r:2 = pulse.call @x(%d, %t) <{op_starts = array<i64: 0>}> : (!d, !t) -> (!d, !t)
  return %r#0, %r#1 : !d, !t
}

// -----

!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform

func.func private @one(%d: !d, %t: !t) -> (!d, !t) attributes {pulse.length_cycles = 40 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  %n = arith.constant 40 : i64
  %amp = arith.constant 0.25 : f64
  %zero = arith.constant 0.0 : f64
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !w
  %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !d, !w, !t -> !d, !t
  return %d1, %t1 : !d, !t
}

func.func @counted(%d: !d, %t: !t) -> (!d, !t) {
  // expected-error @+1 {{gives 2 op_starts to @one, which places another number of operations}}
  %r:2 = pulse.call @one(%d, %t) <{duration_cycles = 40 : i64, op_starts = array<i64: 0, 0>, start_cycles = 0 : i64}> : (!d, !t) -> (!d, !t)
  return %r#0, %r#1 : !d, !t
}
