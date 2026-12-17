// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The lines of a loaded program, from the list pulse.load gives the module:
// a named line gets its tone's frequency, Rabi scale and transition; a
// broadcast line acquired from any of its qudits gets all of them and its
// tone's frequency; a line the list does not have is an error. The list
// goes.
// RUN: cudaq-pulse-opt --split-input-file --pulse-loaded-lines %s | FileCheck %s

// CHECK-LABEL: module @named
// CHECK-NOT: pulse.loaded_lines
// CHECK: pulse.get_drive_line %{{.*}} {drive_scale_rad_per_ns = 8.000000e-02 : f64, frequency_hz = 4.750000e+09 : f64, line = 1 : i64, transition = array<i64: 1, 2>}
// CHECK: pulse.get_drive_line %{{.*}} {frequency_hz = 5.000000e+09 : f64}
module @named attributes {pulse.loaded_lines = [{readout = false, qudit = 0 : i64, line = 0 : i64}, {readout = false, qudit = 0 : i64, line = 1 : i64, frequency_hz = 4.75e9 : f64, drive_scale_rad_per_ns = 0.08 : f64, transition = array<i64: 1, 2>}]} {
  func.func @main() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %d1, %t1 = pulse.get_drive_line %q0 {frequency_hz = 5.000000e+09 : f64, line = 1 : i64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %d0, %t0 = pulse.get_drive_line %q0 {frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    return
  }
}

// -----

// CHECK-LABEL: module @broadcast
// CHECK: %[[Q1:.*]] = pulse.qudit_alloc {qudit = 1 : i64}
// CHECK: %[[Q0:.*]] = pulse.qudit_alloc {qudit = 0 : i64}
// CHECK: %[[Q2:.*]] = pulse.qudit_alloc {qudit = 2 : i64}
// CHECK: pulse.get_drive_line %[[Q0]], %[[Q1]], %[[Q2]] {frequency_hz = 5.100000e+09 : f64}
module @broadcast attributes {pulse.loaded_lines = [{readout = false, qudit = 0 : i64, line = 0 : i64, qudits = [0 : i64, 1 : i64, 2 : i64], lowest_line = 0 : i64, frequency_hz = 5.1e9 : f64}, {readout = false, qudit = 1 : i64, line = 0 : i64, qudits = [0 : i64, 1 : i64, 2 : i64], lowest_line = 0 : i64, frequency_hz = 5.1e9 : f64}, {readout = false, qudit = 2 : i64, line = 0 : i64, qudits = [0 : i64, 1 : i64, 2 : i64], lowest_line = 0 : i64, frequency_hz = 5.1e9 : f64}]} {
  func.func @main() {
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %d, %t = pulse.get_drive_line %q1 {frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    return
  }
}
