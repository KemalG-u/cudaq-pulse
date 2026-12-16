# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Modules whose value goes through 3 and 100 000 operations: a selected
# amplitude lowered to a branch, and a branch condition scheduled and
# verified. Replaces, from tests/test_deep_values.py:
#   test_a_selected_value_reaches_a_waveform_through_any_number_of_operations
#   test_a_branch_condition_is_computed_through_any_number_of_operations

from cudaq_pulse._native._cudaq_pulse_native import MLIRPipeline

_DEEP = 100_000


def _selected(depth):
    """A measurement selects an amplitude, which goes through *depth*
    products to a waveform."""
    chain = "".join(f"  %a{i + 1} = arith.mulf %a{i}, %k : f64\n" for i in range(depth))
    return (
        "func.func @amplitude() {\n"
        "  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit\n"
        "  %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)\n"
        "  %r, %rt = pulse.get_readout_line %q : (!pulse.qudit) -> "
        "(!pulse.readout_line, !pulse.tone)\n"
        "  %c40 = arith.constant 40 : i64\n"
        "  %c100 = arith.constant 100 : i64\n"
        "  %zero = arith.constant 0.0 : f64\n"
        "  %low = arith.constant 0.1 : f64\n"
        "  %high = arith.constant 0.3 : f64\n"
        "  %k = arith.constant 0.99999 : f64\n"
        "  %probe = pulse.square %c100, %low, %zero : i64, f64, f64 -> !pulse.waveform\n"
        "  %r1, %rt1, %m = pulse.readout %r, %probe, %rt, iq : !pulse.readout_line, "
        "!pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement\n"
        "  %bit = pulse.is_set %m : !pulse.measurement -> i1\n"
        "  %a0 = arith.select %bit, %high, %low : f64\n"
        f"{chain}"
        f"  %wf = pulse.square %c40, %a{depth}, %zero : i64, f64, f64 -> !pulse.waveform\n"
        "  %d1, %t1 = pulse.drive %d, %wf, %t : !pulse.drive_line, !pulse.waveform, !pulse.tone "
        "-> !pulse.drive_line, !pulse.tone\n"
        "  return\n"
        "}\n"
    )


def _branched(depth):
    """A branch on a bit computed from two measurements through *depth*
    exclusive ors."""
    line = "!pulse.drive_line, !pulse.tone"
    read = "!pulse.readout_line, !pulse.waveform, !pulse.tone"
    chain = "".join(f"  %b{i + 1} = arith.xori %b{i}, %other : i1\n" for i in range(depth))
    return (
        "func.func @condition() {\n"
        "  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit\n"
        f"  %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({line})\n"
        "  %r, %rt = pulse.get_readout_line %q : (!pulse.qudit) -> "
        "(!pulse.readout_line, !pulse.tone)\n"
        "  %c40 = arith.constant 40 : i64\n"
        "  %c100 = arith.constant 100 : i64\n"
        "  %zero = arith.constant 0.0 : f64\n"
        "  %low = arith.constant 0.1 : f64\n"
        "  %probe = pulse.square %c100, %low, %zero : i64, f64, f64 -> !pulse.waveform\n"
        "  %wf = pulse.square %c40, %low, %zero : i64, f64, f64 -> !pulse.waveform\n"
        f"  %r1, %rt1, %m0 = pulse.readout %r, %probe, %rt, iq : {read} -> "
        "!pulse.readout_line, !pulse.tone, !pulse.measurement\n"
        f"  %r2, %rt2, %m1 = pulse.readout %r1, %probe, %rt1, iq : {read} -> "
        "!pulse.readout_line, !pulse.tone, !pulse.measurement\n"
        # The later readout is at the far end of the chain: a walk that
        # stopped short of it would place the branch too early.
        "  %b0 = pulse.is_set %m1 : !pulse.measurement -> i1\n"
        "  %other = pulse.is_set %m0 : !pulse.measurement -> i1\n"
        f"{chain}"
        f"  %d2, %t2 = scf.if %b{depth} -> ({line}) {{\n"
        "    %d1, %t1 = pulse.drive %d, %wf, %t : !pulse.drive_line, !pulse.waveform, "
        f"!pulse.tone -> {line}\n"
        f"    scf.yield %d1, %t1 : {line}\n"
        "  } else {\n"
        f"    scf.yield %d, %t : {line}\n"
        "  }\n"
        "  return\n"
        "}\n"
    )


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# test_a_selected_value_reaches_a_waveform_through_any_number_of_operations:
# the pulse the value shapes drives in both arms of a branch, each arm with
# its own copy of the operations.
for depth in (3, _DEEP):
    module = MLIRPipeline().parse_to_module(_selected(depth))
    module.lower_selects([])
    text = module.print()
    for check in ("select", "if", "drive", "mulf"):
        case(f"selected_{depth}_{check}", text)
# CHECK-LABEL: // CASE: selected_3_select{{$}}
# CHECK-NOT:   arith.select
# CHECK-LABEL: // CASE: selected_3_if{{$}}
# CHECK:       scf.if
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: selected_3_drive{{$}}
# CHECK-COUNT-2: pulse.drive{{ }}
# CHECK-NOT:   pulse.drive{{ }}
# CHECK-LABEL: // CASE: selected_3_mulf{{$}}
# CHECK-COUNT-6: arith.mulf
# CHECK-NOT:   arith.mulf
# CHECK-LABEL: // CASE: selected_100000_select{{$}}
# CHECK-NOT:   arith.select
# CHECK-LABEL: // CASE: selected_100000_if{{$}}
# CHECK:       scf.if
# CHECK-NOT:   scf.if
# CHECK-LABEL: // CASE: selected_100000_drive{{$}}
# CHECK-COUNT-2: pulse.drive{{ }}
# CHECK-NOT:   pulse.drive{{ }}
# CHECK-LABEL: // CASE: selected_100000_mulf{{$}}
# CHECK-COUNT-200000: arith.mulf
# CHECK-NOT:   arith.mulf

# test_a_branch_condition_is_computed_through_any_number_of_operations: the
# scheduler and the verifier each find the measurements a branch waits for
# through the operations its condition is computed by. The first start of
# each line with a drive or a readout: three of them, the same at both
# depths.
for policy in ("asap", "alap"):
    for depth in (3, _DEEP):
        module = MLIRPipeline().parse_to_module(_branched(depth))
        module.schedule(policy)
        module.run_passes(["pulse-verify"])
        case(f"branched_{policy}_{depth}", module.print())
# CHECK-LABEL: // CASE: branched_asap_3{{$}}
# CHECK-NOT:   {{pulse\.(drive|readout) }}
# CHECK:       {{pulse\.(drive|readout) .*start_cycles = }}[[S_asap_1:[^ ]*]]{{( |$)}}
# CHECK-NOT:   {{pulse\.(drive|readout) }}
# CHECK:       {{pulse\.(drive|readout) .*start_cycles = }}[[S_asap_2:[^ ]*]]{{( |$)}}
# CHECK-NOT:   {{pulse\.(drive|readout) }}
# CHECK:       {{pulse\.(drive|readout) .*start_cycles = }}[[S_asap_3:[^ ]*]]{{( |$)}}
# CHECK-NOT:   {{pulse\.(drive|readout) }}
# CHECK-LABEL: // CASE: branched_asap_100000{{$}}
# CHECK-NOT:   {{pulse\.(drive|readout) }}
# CHECK:       {{pulse\.(drive|readout) .*start_cycles = }}[[S_asap_1]]{{( |$)}}
# CHECK-NOT:   {{pulse\.(drive|readout) }}
# CHECK:       {{pulse\.(drive|readout) .*start_cycles = }}[[S_asap_2]]{{( |$)}}
# CHECK-NOT:   {{pulse\.(drive|readout) }}
# CHECK:       {{pulse\.(drive|readout) .*start_cycles = }}[[S_asap_3]]{{( |$)}}
# CHECK-NOT:   {{pulse\.(drive|readout) }}
# CHECK-LABEL: // CASE: branched_alap_3{{$}}
# CHECK-NOT:   {{pulse\.(drive|readout) }}
# CHECK:       {{pulse\.(drive|readout) .*start_cycles = }}[[S_alap_1:[^ ]*]]{{( |$)}}
# CHECK-NOT:   {{pulse\.(drive|readout) }}
# CHECK:       {{pulse\.(drive|readout) .*start_cycles = }}[[S_alap_2:[^ ]*]]{{( |$)}}
# CHECK-NOT:   {{pulse\.(drive|readout) }}
# CHECK:       {{pulse\.(drive|readout) .*start_cycles = }}[[S_alap_3:[^ ]*]]{{( |$)}}
# CHECK-NOT:   {{pulse\.(drive|readout) }}
# CHECK-LABEL: // CASE: branched_alap_100000{{$}}
# CHECK-NOT:   {{pulse\.(drive|readout) }}
# CHECK:       {{pulse\.(drive|readout) .*start_cycles = }}[[S_alap_1]]{{( |$)}}
# CHECK-NOT:   {{pulse\.(drive|readout) }}
# CHECK:       {{pulse\.(drive|readout) .*start_cycles = }}[[S_alap_2]]{{( |$)}}
# CHECK-NOT:   {{pulse\.(drive|readout) }}
# CHECK:       {{pulse\.(drive|readout) .*start_cycles = }}[[S_alap_3]]{{( |$)}}
# CHECK-NOT:   {{pulse\.(drive|readout) }}
