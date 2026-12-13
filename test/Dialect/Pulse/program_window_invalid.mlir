// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --split-input-file --verify-diagnostics --pulse-program-window="start=20 end=300"

// A window whose edge falls inside a drive is refused.

!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform

// expected-error @+1 {{pulse-program-window: an operation runs from cycle 0 to 40, across the edge of the window [20, 300)}}
func.func @across() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
  %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q0 {frequency_hz = 5.0e9 : f64} : (!pulse.qudit) -> (!d, !t)
  %n = arith.constant 40 : i64
  %a = arith.constant 0.1 : f64
  %z = arith.constant 0.0 : f64
  %w = pulse.square %n, %a, %z : i64, f64, f64 -> !w
  %d1, %t1 = pulse.drive %d0, %w, %t0 <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !d, !w, !t -> !d, !t
  return
}

// -----

// A change of a tone that the schedule starts before the window, after one
// in the window that comes before it in the program: a walk in program
// order would make them in the other order, so the cut is refused.

!d = !pulse.drive_line
!t = !pulse.tone

// expected-error @+1 {{pulse-program-window: an operation on a tone starts at cycle 10, before one that comes before it in the program at cycle 50, and the cut lies between them}}
func.func @before_one_that_comes_before_it() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
  %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q0 {frequency_hz = 5.0e9 : f64} : (!pulse.qudit) -> (!d, !t)
  %p = arith.constant 0.5 : f64
  %t1 = pulse.shift_phase %t0, %p <{duration_cycles = 0 : i64, start_cycles = 50 : i64}> : !t, f64 -> !t
  %t2 = pulse.set_phase %t1, %p <{duration_cycles = 0 : i64, start_cycles = 10 : i64}> : !t, f64 -> !t
  return
}
