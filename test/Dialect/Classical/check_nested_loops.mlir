// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --split-input-file --pulse-classical-check --verify-diagnostics

// The classical check of loops of calls inside loops, as it runs (loops of
// 64 trips or more kept): each long loop is taken from one copy of its body.
// Replaces test_rounds_of_repeats_hold_what_one_round_holds and
// test_a_call_whose_loops_carry_it_past_the_cycles_counted_is_reported
// (tests/classical/test_check_nested_loops.py).

// 1,000 rounds of 1,000 repeats, a call a repeat held for three of them:
// four in flight from the fourth repeat of the first round, and no more a
// million calls later. Three slots are too few: one error, nothing else.
module attributes {
    classical.links = {"0" = {bytes_per_ns = 0.0 : f64, feedback_ns = 0.0 : f64, fixed_ns = 0.0 : f64, slot_bytes = 1024 : i64, slots = 3 : i64}},
    pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>} {
  classical.callable @f30 {dispatch_key = 31 : i64, device = 0 : i64, args = [], results = ["f64"], latency_min_ns = 0.0, latency_nominal_ns = 30.0, latency_max_ns = 30.0, mode = "bounded", submit = "eager", dispatch_key_override}
  func.func @test() {
    %l = classical.get_link {device = 0 : i64} : !classical.link
    %lb = arith.constant 0 : index
    %step = arith.constant 1 : index
    %yes = arith.constant true
    %ub1 = arith.constant 1000 : index
    scf.for %i1 = %lb to %ub1 step %step {
      %ub2 = arith.constant 1000 : index
      scf.for %i2 = %lb to %ub2 step %step {
        // expected-error @+1 {{link 0 holds 4 requests at once at 30, more than its 3 slots}}
        %c3, %h3 = classical.submit %l, @f30() <{duration_cycles = 1 : i64, period_cycles = array<i64: 10000, 10>, start_cycles = 0 : i64}> : () -> (!classical.link, !classical.future)
      }
    }
    return
  }
}

// -----

// The same on four slots: no error.
module attributes {
    classical.links = {"0" = {bytes_per_ns = 0.0 : f64, feedback_ns = 0.0 : f64, fixed_ns = 0.0 : f64, slot_bytes = 1024 : i64, slots = 4 : i64}},
    pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>} {
  classical.callable @f30 {dispatch_key = 31 : i64, device = 0 : i64, args = [], results = ["f64"], latency_min_ns = 0.0, latency_nominal_ns = 30.0, latency_max_ns = 30.0, mode = "bounded", submit = "eager", dispatch_key_override}
  func.func @test() {
    %l = classical.get_link {device = 0 : i64} : !classical.link
    %lb = arith.constant 0 : index
    %step = arith.constant 1 : index
    %yes = arith.constant true
    %ub1 = arith.constant 1000 : index
    scf.for %i1 = %lb to %ub1 step %step {
      %ub2 = arith.constant 1000 : index
      scf.for %i2 = %lb to %ub2 step %step {
        %c3, %h3 = classical.submit %l, @f30() <{duration_cycles = 1 : i64, period_cycles = array<i64: 10000, 10>, start_cycles = 0 : i64}> : () -> (!classical.link, !classical.future)
      }
    }
    return
  }
}

// -----

// 4,096 rounds 2^51 cycles apart: the last is past 2^61 cycles.
module attributes {
    classical.links = {"0" = {bytes_per_ns = 0.0 : f64, feedback_ns = 0.0 : f64, fixed_ns = 0.0 : f64, slot_bytes = 1024 : i64, slots = 1 : i64}},
    pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>} {
  classical.callable @f1 {dispatch_key = 2 : i64, device = 0 : i64, args = [], results = ["f64"], latency_min_ns = 0.0, latency_nominal_ns = 1.0, latency_max_ns = 1.0, mode = "bounded", submit = "eager", dispatch_key_override}
  func.func @test() {
    %l = classical.get_link {device = 0 : i64} : !classical.link
    %lb = arith.constant 0 : index
    %step = arith.constant 1 : index
    %yes = arith.constant true
    %ub1 = arith.constant 4096 : index
    scf.for %i1 = %lb to %ub1 step %step {
      %ub2 = arith.constant 100 : index
      scf.for %i2 = %lb to %ub2 step %step {
        // expected-error @+1 {{the call of 'f1' starts at 0 and moves with each of the 2 loops around it: in their last iterations it is past the cycles a schedule counts in}}
        %c3, %h3 = classical.submit %l, @f1() <{duration_cycles = 1 : i64, period_cycles = array<i64: 2251799813685248, 10>, start_cycles = 0 : i64}> : () -> (!classical.link, !classical.future)
      }
    }
    return
  }
}
