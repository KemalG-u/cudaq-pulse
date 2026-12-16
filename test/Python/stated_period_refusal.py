# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# A loop that states a period of 16 cycles for rounds that need 40, loaded
# with pulse.load(schedule=) under each policy: refused, naming the loop by
# its line in the module (31, the line of its scf.for). Replaces, from
# tests/test_stated_period.py:
#   test_a_round_longer_than_its_period_is_refused_naming_the_loop

from __future__ import annotations

import cudaq_pulse as pulse

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
T = "!pulse.drive_line, !pulse.tone"

TIMED = "pulse.schedule_state = #pulse.schedule_state<timed>"


def _gate(name: str, cycles: int, amplitude: float) -> str:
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


def shot(period: int | None, rounds: int = 3, beside: bool = False) -> str:
    """Rounds of x (40 cycles) on qudit a and y (16) on qudit b, then each once
    more; with *beside*, y on qudit c, which the loop does not use."""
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
    %cn = arith.constant {rounds} : index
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


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


system = pulse.quantum_system("transmon_surface17")
for policy in POLICIES:
    try:
        pulse.load(shot(16), entry="shot", qudits=system.qudits[:2], schedule=policy)
    except pulse.CompilationError as refused:
        case(f"{policy}_round", str(refused))
        case(f"{policy}_place", str(refused))
# CHECK-LABEL: // CASE: asap_round{{$}}
# CHECK:       this loop states a period of 16 cycles, and one round of it needs 40 (24 more); raise pulse.period_cycles or shorten the round
# CHECK-LABEL: // CASE: asap_place{{$}}
# CHECK:       loc("-":31:
# CHECK-LABEL: // CASE: alap_round{{$}}
# CHECK:       this loop states a period of 16 cycles, and one round of it needs 40 (24 more); raise pulse.period_cycles or shorten the round
# CHECK-LABEL: // CASE: alap_place{{$}}
# CHECK:       loc("-":31:
# CHECK-LABEL: // CASE: rcp_round{{$}}
# CHECK:       this loop states a period of 16 cycles, and one round of it needs 40 (24 more); raise pulse.period_cycles or shorten the round
# CHECK-LABEL: // CASE: rcp_place{{$}}
# CHECK:       loc("-":31:
# CHECK-LABEL: // CASE: alap_rcp_round{{$}}
# CHECK:       this loop states a period of 16 cycles, and one round of it needs 40 (24 more); raise pulse.period_cycles or shorten the round
# CHECK-LABEL: // CASE: alap_rcp_place{{$}}
# CHECK:       loc("-":31:
