// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A loaded program's acquisition of a line its control system does not
// have, or of a line whose list entry says why it is refused, is an error;
// so is a list of another shape, or a list that is not one.
// RUN: cudaq-pulse-opt --split-input-file --verify-diagnostics --pulse-loaded-lines %s

module attributes {pulse.loaded_lines = [{readout = false, qudit = 0 : i64, line = 0 : i64}]} {
  func.func @main() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    // expected-error @+1 {{takes line 5 of qudit 0's drive lines (line = 5), which the control system does not have}}
    %d, %t = pulse.get_drive_line %q0 {frequency_hz = 5.000000e+09 : f64, line = 5 : i64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    return
  }
}

// -----

module attributes {pulse.loaded_lines = [{readout = false, qudit = 0 : i64, line = 0 : i64, qudits = [0 : i64, 1 : i64, 2 : i64], lowest_line = 0 : i64, frequency_hz = 5.1e9 : f64}]} {
  func.func @main() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    // expected-error @+1 {{a drive line of several qudits names qudits [0, 1], which are not those of a broadcast drive line of the control system, lowest first}}
    %d, %t = pulse.get_drive_line %q0, %q1 {frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit, !pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    return
  }
}

// -----

module attributes {pulse.loaded_lines = [{readout = false, qudit = 0 : i64, line = 0 : i64, qudits = [0 : i64, 1 : i64], lowest_line = 0 : i64, refused = "the line's tone has no frequency"}]} {
  func.func @main() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    // expected-error @+1 {{the line's tone has no frequency}}
    %d, %t = pulse.get_drive_line %q0 {frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    return
  }
}

// -----

// expected-error @+1 {{pulse.loaded_lines lists lines as {readout = a bool, qudit = an index, line = its place among its qudit's lines, ...}}}
module attributes {pulse.loaded_lines = [{qudit = 0 : i64}]} {
  func.func @main() {
    return
  }
}

// -----

// expected-error @+1 {{pulse.loaded_lines is a list of lines}}
module attributes {pulse.loaded_lines = 3 : i64} {
  func.func @main() {
    return
  }
}
