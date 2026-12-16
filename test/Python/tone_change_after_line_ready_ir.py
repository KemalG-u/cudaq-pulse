# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# A tone change starts no earlier than its line is ready: after a kept call
# whose definition holds the line, and after a loop that states its period
# and does not play the tone (the rounds' changes made once, by their sum).
# Where a test pulled values out of the module with a regex, the script
# prints what follows from them. Replaces, from
# tests/test_tone_change_after_line_ready.py:
#   test_a_change_after_a_kept_call_waits_for_the_line_the_call_holds
#   test_a_change_in_a_loop_that_states_its_period_is_made_once_after_it
#   test_a_merged_growing_phase_is_exact_over_a_hundred_million_rounds

import math
import re
import sys
from decimal import Decimal, getcontext
from fractions import Fraction
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse._native import _cudaq_pulse_native as native

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.test_calls_kept import LIMITS  # noqa: E402
from tests.test_tone_change_after_line_ready import KEPT_CALL, _stated  # noqa: E402

POLICIES = ("asap", "alap", "rcp", "alap_rcp")


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# After a kept call, the change waits for the line the definition holds
# until cycle 144 of the call.
for policy in POLICIES:
    module = native.MLIRPipeline().parse_to_module(KEPT_CALL)
    module.schedule(policy, **(LIMITS if "rcp" in policy else {}))
    module.run_passes(["pulse-verify"])
    text = module.print()
    call = re.search(r"pulse\.call @gate.*start_cycles = (\d+)", text)
    after = re.search(r"pulse\.shift_frequency %\S+#1, .*start_cycles = (\d+)", text)
    case(f"kept_call_{policy}", f"after the call: {int(after[1]) - int(call[1])}")

# CHECK-LABEL: // CASE: kept_call_asap{{$}}
# CHECK-NEXT:  {{^}}after the call: 144{{$}}
# CHECK-LABEL: // CASE: kept_call_alap{{$}}
# CHECK-NEXT:  {{^}}after the call: 144{{$}}
# CHECK-LABEL: // CASE: kept_call_rcp{{$}}
# CHECK-NEXT:  {{^}}after the call: 144{{$}}
# CHECK-LABEL: // CASE: kept_call_alap_rcp{{$}}
# CHECK-NEXT:  {{^}}after the call: 144{{$}}

# A loop of five rounds that states its period and does not play b's tone:
# one shift after it, by the rounds' sum (5 * 0.25, or 5 * 0.1 + 10 * 0.25
# where the amount grows), no earlier than b's pulse before the loop ends.
system = pulse.quantum_system("transmon_surface17")
for policy in POLICIES:
    for carried in (False, True):
        for busy in (False, True):
            program = pulse.load(
                _stated(carried, busy), entry="shot", qudits=system.qudits[:2], schedule=policy
            )
            text = program.mlir()
            [(amount, stamp)] = re.findall(r"pulse\.shift_phase %\d+#3, (%\S+) <\{(.*?)\}>", text)
            [total] = re.findall(re.escape(amount) + r" = arith\.constant (\S+) : f64", text)
            want = 5 * 0.1 + 10 * 0.25 if carried else 5 * 0.25
            lines = [
                f"periods: {'period_cycles' in stamp}",
                f"sum: {math.isclose(float(total), want, rel_tol=1e-6)}",
            ]
            if busy:
                before = text[: text.index("scf.for")]
                [(length, at)] = re.findall(
                    r"pulse\.drive .*?duration_cycles = (16) : i64, start_cycles = (\d+)", before
                )
                start = int(re.search(r"start_cycles = (\d+)", stamp)[1])
                lines.append(f"after b's pulse: {start >= int(at) + int(length)}")
            name = f"stated_{policy}_{'carried' if carried else 'constant'}"
            case(f"{name}_{'busy' if busy else 'free'}", "\n".join(lines))

# CHECK-LABEL: // CASE: stated_asap_constant_free{{$}}
# CHECK-NEXT:  {{^}}periods: False{{$}}
# CHECK-NEXT:  {{^}}sum: True{{$}}
# CHECK-LABEL: // CASE: stated_asap_constant_busy{{$}}
# CHECK-NEXT:  {{^}}periods: False{{$}}
# CHECK-NEXT:  {{^}}sum: True{{$}}
# CHECK-NEXT:  {{^}}after b's pulse: True{{$}}
# CHECK-LABEL: // CASE: stated_asap_carried_free{{$}}
# CHECK-NEXT:  {{^}}periods: False{{$}}
# CHECK-NEXT:  {{^}}sum: True{{$}}
# CHECK-LABEL: // CASE: stated_asap_carried_busy{{$}}
# CHECK-NEXT:  {{^}}periods: False{{$}}
# CHECK-NEXT:  {{^}}sum: True{{$}}
# CHECK-NEXT:  {{^}}after b's pulse: True{{$}}
# CHECK-LABEL: // CASE: stated_alap_constant_free{{$}}
# CHECK-NEXT:  {{^}}periods: False{{$}}
# CHECK-NEXT:  {{^}}sum: True{{$}}
# CHECK-LABEL: // CASE: stated_alap_constant_busy{{$}}
# CHECK-NEXT:  {{^}}periods: False{{$}}
# CHECK-NEXT:  {{^}}sum: True{{$}}
# CHECK-NEXT:  {{^}}after b's pulse: True{{$}}
# CHECK-LABEL: // CASE: stated_alap_carried_free{{$}}
# CHECK-NEXT:  {{^}}periods: False{{$}}
# CHECK-NEXT:  {{^}}sum: True{{$}}
# CHECK-LABEL: // CASE: stated_alap_carried_busy{{$}}
# CHECK-NEXT:  {{^}}periods: False{{$}}
# CHECK-NEXT:  {{^}}sum: True{{$}}
# CHECK-NEXT:  {{^}}after b's pulse: True{{$}}
# CHECK-LABEL: // CASE: stated_rcp_constant_free{{$}}
# CHECK-NEXT:  {{^}}periods: False{{$}}
# CHECK-NEXT:  {{^}}sum: True{{$}}
# CHECK-LABEL: // CASE: stated_rcp_constant_busy{{$}}
# CHECK-NEXT:  {{^}}periods: False{{$}}
# CHECK-NEXT:  {{^}}sum: True{{$}}
# CHECK-NEXT:  {{^}}after b's pulse: True{{$}}
# CHECK-LABEL: // CASE: stated_rcp_carried_free{{$}}
# CHECK-NEXT:  {{^}}periods: False{{$}}
# CHECK-NEXT:  {{^}}sum: True{{$}}
# CHECK-LABEL: // CASE: stated_rcp_carried_busy{{$}}
# CHECK-NEXT:  {{^}}periods: False{{$}}
# CHECK-NEXT:  {{^}}sum: True{{$}}
# CHECK-NEXT:  {{^}}after b's pulse: True{{$}}
# CHECK-LABEL: // CASE: stated_alap_rcp_constant_free{{$}}
# CHECK-NEXT:  {{^}}periods: False{{$}}
# CHECK-NEXT:  {{^}}sum: True{{$}}
# CHECK-LABEL: // CASE: stated_alap_rcp_constant_busy{{$}}
# CHECK-NEXT:  {{^}}periods: False{{$}}
# CHECK-NEXT:  {{^}}sum: True{{$}}
# CHECK-NEXT:  {{^}}after b's pulse: True{{$}}
# CHECK-LABEL: // CASE: stated_alap_rcp_carried_free{{$}}
# CHECK-NEXT:  {{^}}periods: False{{$}}
# CHECK-NEXT:  {{^}}sum: True{{$}}
# CHECK-LABEL: // CASE: stated_alap_rcp_carried_busy{{$}}
# CHECK-NEXT:  {{^}}periods: False{{$}}
# CHECK-NEXT:  {{^}}sum: True{{$}}
# CHECK-NEXT:  {{^}}after b's pulse: True{{$}}

# 0.1 rad, then 0.25 more each round, for 1e8 rounds: about 1.25e15 rad in
# all, made as one shift by that sum reduced to one turn, exactly.
rounds = 10**8
program = pulse.load(
    _stated(True, rounds=rounds), entry="shot", qudits=system.qudits[:2], schedule="alap"
)
text = program.mlir()
[(amount, _)] = re.findall(r"pulse\.shift_phase %\d+#3, (%\S+) <\{(.*?)\}>", text)
[merged] = re.findall(re.escape(amount) + r" = arith\.constant (\S+) : f64", text)
total = Fraction(0.1) * rounds + Fraction(0.25) * (rounds * (rounds - 1) // 2)
getcontext().prec = 60
two_pi = 2 * Decimal("3.14159265358979323846264338327950288419716939937510582097494")
exact = Decimal(total.numerator) / Decimal(total.denominator)
turn = exact - two_pi * (exact / two_pi).to_integral_value()
error = abs(math.remainder(float(merged) - float(turn), 2 * math.pi))
case("growing_phase_1e8_rounds", f"exact: {error < 1e-12}")

# CHECK-LABEL: // CASE: growing_phase_1e8_rounds{{$}}
# CHECK-NEXT:  {{^}}exact: True{{$}}
