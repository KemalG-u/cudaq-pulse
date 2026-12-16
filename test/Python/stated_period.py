# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck %s

# A loop that states its period (pulse.period_cycles on an scf.for), loaded
# with pulse.load(schedule=) under each policy: round k starts one period
# after round k - 1, each line leaves the loop once its last round is done
# with it, and a line the loop does not use stays free. Replaces these
# tests of tests/test_stated_period.py:
# test_rounds_start_one_stated_period_apart,
# test_each_line_leaves_the_loop_once_its_last_round_is_done_with_it,
# test_a_line_the_loop_does_not_use_stays_free.

import cudaq_pulse as pulse

T = "!pulse.drive_line, !pulse.tone"
TIMED = "pulse.schedule_state = #pulse.schedule_state<timed>"


def _gate(name, cycles, amplitude):
    return f"""
  func.func private @{name}(%d: !pulse.drive_line, %t: !pulse.tone) -> ({T})
      attributes {{pulse.length_cycles = {cycles} : i64, {TIMED}}} {{
    %n = arith.constant {cycles} : i64
    %amp = arith.constant {amplitude} : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{{duration_cycles = {cycles} : i64, start_cycles = 0 : i64}}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {T}
    return %d1, %t1 : {T}
  }}"""


def shot(period, beside=False):
    """Three rounds of x (40 cycles) on qudit a and y (16) on qudit b, then
    each once more; with *beside*, y on qudit c, which the loop does not use."""
    stated = "" if period is None else f" {{pulse.period_cycles = {period} : i64}}"
    third = ", %qc: !pulse.qudit" if beside else ""
    fetch = f"    %c, %ct = pulse.get_drive_line %qc : (!pulse.qudit) -> ({T})\n" if beside else ""
    alone = f"    %c9, %ct9 = pulse.call @y(%c, %ct) : ({T}) -> ({T})\n" if beside else ""
    return f"""
module {{
{_gate("x", 40, 0.25)}
{_gate("y", 16, 0.1)}
  func.func @shot(%qa: !pulse.qudit, %qb: !pulse.qudit{third}) {{
    %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> ({T})
    %b, %bt = pulse.get_drive_line %qb : (!pulse.qudit) -> ({T})
{fetch}    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cn = arith.constant 3 : index
    %o:4 = scf.for %i = %c0 to %cn step %c1
        iter_args(%a0 = %a, %at0 = %at, %b0 = %b, %bt0 = %bt) -> ({T}, {T}) {{
      %a1, %at1 = pulse.call @x(%a0, %at0) : ({T}) -> ({T})
      %b1, %bt1 = pulse.call @y(%b0, %bt0) : ({T}) -> ({T})
      scf.yield %a1, %at1, %b1, %bt1 : {T}, {T}
    }}{stated}
{alone}    %a9, %at9 = pulse.call @x(%o#0, %o#1) : ({T}) -> ({T})
    %b9, %bt9 = pulse.call @y(%o#2, %o#3) : ({T}) -> ({T})
    return
  }}
}}
"""


system = pulse.quantum_system("transmon_surface17")

# Without the period x repeats every 40 cycles and y every 16; stated, both
# repeat every 72.
for policy in ("asap", "alap", "rcp", "alap_rcp"):
    for period in (72, None):
        print(f"// CASE: period={period} (policy={policy})")
        program = pulse.load(shot(period), entry="shot", qudits=system.qudits[:2], schedule=policy)
        print(program.mlir())

# A line the loop does not use stays free: y on qudit c starts at 0 beside
# the loop under asap.
for policy in ("asap", "rcp"):
    print(f"// CASE: beside (policy={policy})")
    program = pulse.load(
        shot(72, beside=True), entry="shot", qudits=system.qudits[:3], schedule=policy
    )
    print(program.mlir())

# CHECK-LABEL: // CASE: period=72 (policy=asap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       scf.for %{{.*}} = %c0 to %c3 step %c1
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{[^<]*}}<{duration_cycles = 40 : i64, period_cycles = array<i64: 72>, start_cycles = 0 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{[^<]*}}<{duration_cycles = 16 : i64, period_cycles = array<i64: 72>, start_cycles = 0 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       } {pulse.period_cycles = 72 : i64}
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{[^<]*}}<{duration_cycles = 40 : i64, start_cycles = 184 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{[^<]*}}<{duration_cycles = 16 : i64, start_cycles = 160 : i64}>
# CHECK-NOT:   = pulse.drive %

# CHECK-LABEL: // CASE: period=None (policy=asap)
# CHECK:       scf.for %{{.*}} = %c0 to %c3 step %c1
# CHECK:       = pulse.drive %{{[^<]*}}<{duration_cycles = 16 : i64, period_cycles = array<i64:
# CHECK-NOT:   {{^ 72$}}
# CHECK-SAME:  >, start_cycles =

# CHECK-LABEL: // CASE: period=72 (policy=alap)
# CHECK-NOT:   = pulse.drive %
# CHECK:       scf.for %{{.*}} = %c0 to %c3 step %c1
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{[^<]*}}<{duration_cycles = 40 : i64, period_cycles = array<i64: 72>, start_cycles = 0 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{[^<]*}}<{duration_cycles = 16 : i64, period_cycles = array<i64: 72>, start_cycles = 48 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       } {pulse.period_cycles = 72 : i64}
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{[^<]*}}<{duration_cycles = 40 : i64, start_cycles = 184 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{[^<]*}}<{duration_cycles = 16 : i64, start_cycles = 208 : i64}>
# CHECK-NOT:   = pulse.drive %

# CHECK-LABEL: // CASE: period=None (policy=alap)
# CHECK:       scf.for %{{.*}} = %c0 to %c3 step %c1
# CHECK:       = pulse.drive %{{[^<]*}}<{duration_cycles = 16 : i64, period_cycles = array<i64:
# CHECK-NOT:   {{^ 72$}}
# CHECK-SAME:  >, start_cycles =

# CHECK-LABEL: // CASE: period=72 (policy=rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       scf.for %{{.*}} = %c0 to %c3 step %c1
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{[^<]*}}<{duration_cycles = 40 : i64, period_cycles = array<i64: 72>, start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{[^<]*}}<{duration_cycles = 16 : i64, period_cycles = array<i64: 72>, start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       } {pulse.period_cycles = 72 : i64}
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{[^<]*}}<{duration_cycles = 40 : i64, start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{[^<]*}}<{duration_cycles = 16 : i64, start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %

# CHECK-LABEL: // CASE: period=None (policy=rcp)
# CHECK:       scf.for %{{.*}} = %c0 to %c3 step %c1
# CHECK:       = pulse.drive %{{[^<]*}}<{duration_cycles = 16 : i64, period_cycles = array<i64:
# CHECK-NOT:   {{^ 72$}}
# CHECK-SAME:  >, start_cycles =

# CHECK-LABEL: // CASE: period=72 (policy=alap_rcp)
# CHECK-NOT:   = pulse.drive %
# CHECK:       scf.for %{{.*}} = %c0 to %c3 step %c1
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{[^<]*}}<{duration_cycles = 40 : i64, period_cycles = array<i64: 72>, start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{[^<]*}}<{duration_cycles = 16 : i64, period_cycles = array<i64: 72>, start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       } {pulse.period_cycles = 72 : i64}
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{[^<]*}}<{duration_cycles = 40 : i64, start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{[^<]*}}<{duration_cycles = 16 : i64, start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %

# CHECK-LABEL: // CASE: period=None (policy=alap_rcp)
# CHECK:       scf.for %{{.*}} = %c0 to %c3 step %c1
# CHECK:       = pulse.drive %{{[^<]*}}<{duration_cycles = 16 : i64, period_cycles = array<i64:
# CHECK-NOT:   {{^ 72$}}
# CHECK-SAME:  >, start_cycles =

# CHECK-LABEL: // CASE: beside (policy=asap)
# CHECK:       [[Q2:%[0-9]+]] = pulse.qudit_alloc {qudit = 2 : i64}
# CHECK:       [[C:%[a-z0-9_]+]], {{%[a-z0-9_]+}} = pulse.get_drive_line [[Q2]]
# CHECK-NOT:   = pulse.drive %
# CHECK:       scf.for %{{.*}} = %c0 to %c3 step %c1
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{[^<]*}}<{duration_cycles = 40 : i64, period_cycles = array<i64: 72>, start_cycles = 0 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{[^<]*}}<{duration_cycles = 16 : i64, period_cycles = array<i64: 72>, start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive [[C]], {{[^<]*}}<{duration_cycles = 16 : i64, start_cycles = 0 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{[^<]*}}<{duration_cycles = 40 : i64, start_cycles = 184 : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{[^<]*}}<{duration_cycles = 16 : i64, start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %

# CHECK-LABEL: // CASE: beside (policy=rcp)
# CHECK:       [[Q2:%[0-9]+]] = pulse.qudit_alloc {qudit = 2 : i64}
# CHECK:       [[C:%[a-z0-9_]+]], {{%[a-z0-9_]+}} = pulse.get_drive_line [[Q2]]
# CHECK-NOT:   = pulse.drive %
# CHECK:       scf.for %{{.*}} = %c0 to %c3 step %c1
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{[^<]*}}<{duration_cycles = 40 : i64, period_cycles = array<i64: 72>, start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{[^<]*}}<{duration_cycles = 16 : i64, period_cycles = array<i64: 72>, start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive [[C]], {{[^<]*}}<{duration_cycles = 16 : i64, start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{[^<]*}}<{duration_cycles = 40 : i64, start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
# CHECK:       = pulse.drive %{{[^<]*}}<{duration_cycles = 16 : i64, start_cycles = {{[0-9]+}} : i64}>
# CHECK-NOT:   = pulse.drive %
