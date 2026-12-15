// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A readout's result waits by line (pulse.result_waits: line kind, qudit and
// cycles after the readout ends, which the compiler sets from a backend's
// result_ready_cycles): a branch on it starts on qudit 9's drive line 100
// cycles after the readout ends and on qudit 10's 300, each its own. Late,
// the readout ends as late as the line that needs it soonest lets it.
// RUN: cudaq-pulse-opt --pulse-schedule-asap %s | FileCheck %s --check-prefixes=CHECK,ASAP
// RUN: cudaq-pulse-opt --pulse-schedule-alap %s | FileCheck %s --check-prefixes=CHECK,ALAP

// CHECK-LABEL: func.func @waits
// ASAP: pulse.readout {{.*}}<{duration_cycles = 100 : i64, start_cycles = 0 : i64}>
// ALAP: pulse.readout {{.*}}<{duration_cycles = 100 : i64, start_cycles = 0 : i64}>
// CHECK: scf.if
// ASAP: pulse.drive {{.*}}<{duration_cycles = 20 : i64, start_cycles = 200 : i64}>
// ASAP: pulse.drive {{.*}}<{duration_cycles = 20 : i64, start_cycles = 400 : i64}>
// ALAP: pulse.drive {{.*}}<{duration_cycles = 20 : i64, start_cycles = 400 : i64}>
// ALAP: pulse.drive {{.*}}<{duration_cycles = 20 : i64, start_cycles = 400 : i64}>
module attributes {pulse.result_waits} {
  func.func @waits() {
    %cst = arith.constant 2.000000e-01 : f64
    %c20 = arith.constant 20 : i64
    %zero = arith.constant 0.000000e+00 : f64
    %amp = arith.constant 1.000000e-01 : f64
    %c100 = arith.constant 100 : i64
    %q9 = pulse.qudit_alloc {qudit = 9 : i64} : !pulse.qudit
    %d9, %t9 = pulse.get_drive_line %q9 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %q10 = pulse.qudit_alloc {qudit = 10 : i64} : !pulse.qudit
    %d10, %t10 = pulse.get_drive_line %q10 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %r9, %rt9 = pulse.get_readout_line %q9 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %w100 = pulse.square %c100, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %r, %rt, %m = pulse.readout %r9, %w100, %rt9, iq {pulse.result_waits = array<i64: 0, 9, 100, 0, 10, 300>} : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %s:3 = pulse.sync %r, %d9, %d10 : !pulse.readout_line, !pulse.drive_line, !pulse.drive_line -> !pulse.readout_line, !pulse.drive_line, !pulse.drive_line
    %set = pulse.is_set %m : !pulse.measurement -> i1
    %out:4 = scf.if %set -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone) {
      %w20 = pulse.square %c20, %cst, %zero : i64, f64, f64 -> !pulse.waveform
      %a, %ta = pulse.drive %s#1, %w20, %t9 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %w20b = pulse.square %c20, %cst, %zero : i64, f64, f64 -> !pulse.waveform
      %b, %tb = pulse.drive %s#2, %w20b, %t10 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      scf.yield %a, %ta, %b, %tb : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
    } else {
      scf.yield %s#1, %t9, %s#2, %t10 : !pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone
    }
    return
  }
}
