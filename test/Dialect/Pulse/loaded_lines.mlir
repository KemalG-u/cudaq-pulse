// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The lines of a loaded program, from the list pulse.load gives the module:
// a named line gets its tone's frequency, Rabi scale and transition; a
// broadcast line acquired from any of its qudits gets all of them and its
// tone's frequency; a line the list does not have is an error. The list
// goes, and so does a line 0, which a compiled program does not state.
// RUN: cudaq-pulse-opt --split-input-file --pulse-loaded-lines %s | FileCheck %s

// CHECK-LABEL: module @named
// CHECK-NOT: pulse.loaded_lines
// CHECK: pulse.get_drive_line %{{.*}} {drive_scale_rad_per_ns = 8.000000e-02 : f64, frequency_hz = 4.750000e+09 : f64, line = 1 : i64, transition = array<i64: 1, 2>}
// CHECK: pulse.get_drive_line %{{.*}} {frequency_hz = 5.000000e+09 : f64}
// CHECK: pulse.get_drive_line %{{.*}} {frequency_hz = 5.000000e+09 : f64}
module @named attributes {pulse.loaded_lines = [{readout = false, qudit = 0 : i64, line = 0 : i64}, {readout = false, qudit = 0 : i64, line = 1 : i64, frequency_hz = 4.75e9 : f64, drive_scale_rad_per_ns = 0.08 : f64, transition = array<i64: 1, 2>}]} {
  func.func @main() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %d1, %t1 = pulse.get_drive_line %q0 {frequency_hz = 5.000000e+09 : f64, line = 1 : i64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %d0, %t0 = pulse.get_drive_line %q0 {frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %d2, %t2 = pulse.get_drive_line %q0 {frequency_hz = 5.000000e+09 : f64, line = 0 : i64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    return
  }
}

// -----

// CHECK-LABEL: module @broadcast
// CHECK-DAG: %[[Q1:.*]] = pulse.qudit_alloc {qudit = 1 : i64}
// CHECK-DAG: %[[Q0:.*]] = pulse.qudit_alloc {qudit = 0 : i64}
// CHECK-DAG: %[[Q2:.*]] = pulse.qudit_alloc {qudit = 2 : i64}
// CHECK: pulse.get_drive_line %[[Q0]], %[[Q1]], %[[Q2]] {frequency_hz = 5.100000e+09 : f64}
module @broadcast attributes {pulse.loaded_lines = [{readout = false, qudit = 0 : i64, line = 0 : i64, qudits = [0 : i64, 1 : i64, 2 : i64], lowest_line = 0 : i64, frequency_hz = 5.1e9 : f64}, {readout = false, qudit = 1 : i64, line = 0 : i64, qudits = [0 : i64, 1 : i64, 2 : i64], lowest_line = 0 : i64, frequency_hz = 5.1e9 : f64}, {readout = false, qudit = 2 : i64, line = 0 : i64, qudits = [0 : i64, 1 : i64, 2 : i64], lowest_line = 0 : i64, frequency_hz = 5.1e9 : f64}]} {
  func.func @main() {
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %d, %t = pulse.get_drive_line %q1 {frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    return
  }
}

// -----

// A broadcast line on a qudit where it is not the first drive line: the
// acquisition takes the line's place on its lowest qudit.
// CHECK-LABEL: module @lowest_line
// CHECK: pulse.get_drive_line %{{.*}}, %{{.*}} {frequency_hz = 5.100000e+09 : f64, line = 1 : i64}
module @lowest_line attributes {pulse.loaded_lines = [{readout = false, qudit = 0 : i64, line = 1 : i64, qudits = [0 : i64, 1 : i64], lowest_line = 1 : i64, frequency_hz = 5.1e9 : f64}, {readout = false, qudit = 1 : i64, line = 2 : i64, qudits = [0 : i64, 1 : i64], lowest_line = 1 : i64, frequency_hz = 5.1e9 : f64}]} {
  func.func @main() {
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %d, %t = pulse.get_drive_line %q1 {frequency_hz = 5.000000e+09 : f64, line = 2 : i64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    return
  }
}

// -----

// A readout line with a transition, and a drive line on a model that drives
// one transition.
// CHECK-LABEL: module @readout
// CHECK: pulse.get_readout_line %{{.*}} {frequency_hz = 7.000000e+09 : f64, line = 1 : i64, transition = array<i64: 0, 2>}
// CHECK: pulse.get_drive_line %{{.*}} {drives_one_transition, frequency_hz = 5.000000e+09 : f64, transition = array<i64: 0, 1>}
module @readout attributes {pulse.loaded_lines = [{readout = true, qudit = 0 : i64, line = 0 : i64}, {readout = true, qudit = 0 : i64, line = 1 : i64, transition = array<i64: 0, 2>}, {readout = false, qudit = 0 : i64, line = 0 : i64, transition = array<i64: 0, 1>, drives_one_transition}]} {
  func.func @main() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %r, %rt = pulse.get_readout_line %q0 {frequency_hz = 7.000000e+09 : f64, line = 1 : i64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %d, %t = pulse.get_drive_line %q0 {frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    return
  }
}

// -----

// A broadcast line acquired in a branch names the function's allocations
// of its other qudits: one before the branch as it is, one after it moved to
// the top, and a new one at the top; none is allocated twice.
// CHECK-LABEL: module @branch
// CHECK: func.func @main
// CHECK-NEXT: %[[Q3:.*]] = pulse.qudit_alloc {qudit = 3 : i64}
// CHECK-NEXT: %[[Q2:.*]] = pulse.qudit_alloc {qudit = 2 : i64}
// CHECK-NEXT: %[[Q0:.*]] = pulse.qudit_alloc {qudit = 0 : i64}
// CHECK-NEXT: scf.if
// CHECK-NEXT: %[[Q1:.*]] = pulse.qudit_alloc {qudit = 1 : i64}
// CHECK-NEXT: pulse.get_drive_line %[[Q0]], %[[Q1]], %[[Q2]], %[[Q3]] {frequency_hz = 5.100000e+09 : f64}
// CHECK: }
// CHECK-NOT: pulse.qudit_alloc
// CHECK: return
module @branch attributes {pulse.loaded_lines = [{readout = false, qudit = 1 : i64, line = 0 : i64, qudits = [0 : i64, 1 : i64, 2 : i64, 3 : i64], lowest_line = 0 : i64, frequency_hz = 5.1e9 : f64}]} {
  func.func @main(%bit : i1) {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    scf.if %bit {
      %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
      %d, %t = pulse.get_drive_line %q1 {frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    }
    %q3 = pulse.qudit_alloc {qudit = 3 : i64} : !pulse.qudit
    return
  }
}
