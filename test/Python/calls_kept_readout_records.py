# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Shots whose readouts are calls that return their measurements, written by
# tests/test_calls_kept_records.py (imported from the source tree), under
# each policy: the calls the shot and the loaded or scheduled module hold.
# Counts are printed one a line and compared with FileCheck variables.
# Replaces, from that file, the module checks of:
#   test_a_shot_of_readout_calls_loads_as_its_gates_written_out
#   test_the_schedule_read_through_readout_calls_is_the_schedule_written_out
#   test_rounds_of_a_codes_size_load_as_their_gates_written_out

import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse._native import _cudaq_pulse_native as native
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import ladder_target  # noqa: E402
from tests.test_calls_kept_records import (  # noqa: E402
    LINKED,
    POLICIES,
    SHOTS,
    SYNDROMES,
    loaded,
    rounds_of_checks,
    write,
)

# As the suite does, the process quantum system is the ladder of 8192 qudits.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")

system = pulse.quantum_system("transmon_surface17")


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


for build in SHOTS:
    for policy in POLICIES:
        kept, _ = write(build, 2)
        case(f"loads_kept_{build.__name__}_{policy}", kept)
        case(f"loads_program_{build.__name__}_{policy}", loaded(kept, system, policy, 2).mlir())

for policy in POLICIES:
    for build in SHOTS:
        kept, _ = write(build, 2)
        module = native.MLIRPipeline().parse_to_module(kept)
        module.schedule(policy)
        module.run_passes(["pulse-verify"])
        text = module.print()
        counts = [
            text.count("pulse.call @"),
            kept.count("pulse.call @"),
            text.count("pulse.call @"),
            text.count("scf.for"),
            kept.count("scf.for"),
        ]
        case(f"read_through_counts_{build.__name__}_{policy}", "\n".join(map(str, counts)))
        case(f"read_through_entry_{build.__name__}_{policy}", text.split("func.func @shot")[1])

for policy in POLICIES:
    kept, _ = write(rounds_of_checks, 17, head=SYNDROMES, attributes=LINKED)
    case(f"code_rounds_{policy}", kept)

# A shot of readout calls loads as its gates written out: the shot holds a
# call of the readout, and the loaded program none.
# CHECK-LABEL: // CASE: loads_kept_rounds_of_gates_and_a_readout_asap{{$}}
# CHECK:       pulse.call @read(
# CHECK-LABEL: // CASE: loads_program_rounds_of_gates_and_a_readout_asap{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: loads_kept_rounds_of_gates_and_a_readout_alap{{$}}
# CHECK:       pulse.call @read(
# CHECK-LABEL: // CASE: loads_program_rounds_of_gates_and_a_readout_alap{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: loads_kept_rounds_of_gates_and_a_readout_rcp{{$}}
# CHECK:       pulse.call @read(
# CHECK-LABEL: // CASE: loads_program_rounds_of_gates_and_a_readout_rcp{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: loads_kept_rounds_of_gates_and_a_readout_alap_rcp{{$}}
# CHECK:       pulse.call @read(
# CHECK-LABEL: // CASE: loads_program_rounds_of_gates_and_a_readout_alap_rcp{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: loads_kept_a_correction_in_each_round_asap{{$}}
# CHECK:       pulse.call @read(
# CHECK-LABEL: // CASE: loads_program_a_correction_in_each_round_asap{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: loads_kept_a_correction_in_each_round_alap{{$}}
# CHECK:       pulse.call @read(
# CHECK-LABEL: // CASE: loads_program_a_correction_in_each_round_alap{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: loads_kept_a_correction_in_each_round_rcp{{$}}
# CHECK:       pulse.call @read(
# CHECK-LABEL: // CASE: loads_program_a_correction_in_each_round_rcp{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: loads_kept_a_correction_in_each_round_alap_rcp{{$}}
# CHECK:       pulse.call @read(
# CHECK-LABEL: // CASE: loads_program_a_correction_in_each_round_alap_rcp{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: loads_kept_the_round_before_decides_asap{{$}}
# CHECK:       pulse.call @read(
# CHECK-LABEL: // CASE: loads_program_the_round_before_decides_asap{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: loads_kept_the_round_before_decides_alap{{$}}
# CHECK:       pulse.call @read(
# CHECK-LABEL: // CASE: loads_program_the_round_before_decides_alap{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: loads_kept_the_round_before_decides_rcp{{$}}
# CHECK:       pulse.call @read(
# CHECK-LABEL: // CASE: loads_program_the_round_before_decides_rcp{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: loads_kept_the_round_before_decides_alap_rcp{{$}}
# CHECK:       pulse.call @read(
# CHECK-LABEL: // CASE: loads_program_the_round_before_decides_alap_rcp{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: loads_kept_the_last_round_read_after_asap{{$}}
# CHECK:       pulse.call @read(
# CHECK-LABEL: // CASE: loads_program_the_last_round_read_after_asap{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: loads_kept_the_last_round_read_after_alap{{$}}
# CHECK:       pulse.call @read(
# CHECK-LABEL: // CASE: loads_program_the_last_round_read_after_alap{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: loads_kept_the_last_round_read_after_rcp{{$}}
# CHECK:       pulse.call @read(
# CHECK-LABEL: // CASE: loads_program_the_last_round_read_after_rcp{{$}}
# CHECK-NOT:   pulse.call
# CHECK-LABEL: // CASE: loads_kept_the_last_round_read_after_alap_rcp{{$}}
# CHECK:       pulse.call @read(
# CHECK-LABEL: // CASE: loads_program_the_last_round_read_after_alap_rcp{{$}}
# CHECK-NOT:   pulse.call

# Scheduled on the module: as many calls as the shot or more, as many
# loops, and no drive or readout in the entry.
# CHECK-LABEL: // CASE: read_through_counts_rounds_of_gates_and_a_readout_asap{{$}}
# CHECK-NEXT:  {{^}}[[#CALLS1:]]{{$}}
# CHECK-NEXT:  {{^}}[[#KEPT1:]]{{$}}
# CHECK-NEXT:  {{^}}[[#max(CALLS1,KEPT1)]]{{$}}
# CHECK-NEXT:  {{^}}[[#LOOPS1:]]{{$}}
# CHECK-NEXT:  {{^}}[[#LOOPS1]]{{$}}
# CHECK-LABEL: // CASE: read_through_entry_rounds_of_gates_and_a_readout_asap{{$}}
# CHECK-NOT:   pulse.drive{{ }}
# CHECK-NOT:   pulse.readout{{ }}
# CHECK-LABEL: // CASE: read_through_counts_a_correction_in_each_round_asap{{$}}
# CHECK-NEXT:  {{^}}[[#CALLS2:]]{{$}}
# CHECK-NEXT:  {{^}}[[#KEPT2:]]{{$}}
# CHECK-NEXT:  {{^}}[[#max(CALLS2,KEPT2)]]{{$}}
# CHECK-NEXT:  {{^}}[[#LOOPS2:]]{{$}}
# CHECK-NEXT:  {{^}}[[#LOOPS2]]{{$}}
# CHECK-LABEL: // CASE: read_through_entry_a_correction_in_each_round_asap{{$}}
# CHECK-NOT:   pulse.drive{{ }}
# CHECK-NOT:   pulse.readout{{ }}
# CHECK-LABEL: // CASE: read_through_counts_the_round_before_decides_asap{{$}}
# CHECK-NEXT:  {{^}}[[#CALLS3:]]{{$}}
# CHECK-NEXT:  {{^}}[[#KEPT3:]]{{$}}
# CHECK-NEXT:  {{^}}[[#max(CALLS3,KEPT3)]]{{$}}
# CHECK-NEXT:  {{^}}[[#LOOPS3:]]{{$}}
# CHECK-NEXT:  {{^}}[[#LOOPS3]]{{$}}
# CHECK-LABEL: // CASE: read_through_entry_the_round_before_decides_asap{{$}}
# CHECK-NOT:   pulse.drive{{ }}
# CHECK-NOT:   pulse.readout{{ }}
# CHECK-LABEL: // CASE: read_through_counts_the_last_round_read_after_asap{{$}}
# CHECK-NEXT:  {{^}}[[#CALLS4:]]{{$}}
# CHECK-NEXT:  {{^}}[[#KEPT4:]]{{$}}
# CHECK-NEXT:  {{^}}[[#max(CALLS4,KEPT4)]]{{$}}
# CHECK-NEXT:  {{^}}[[#LOOPS4:]]{{$}}
# CHECK-NEXT:  {{^}}[[#LOOPS4]]{{$}}
# CHECK-LABEL: // CASE: read_through_entry_the_last_round_read_after_asap{{$}}
# CHECK-NOT:   pulse.drive{{ }}
# CHECK-NOT:   pulse.readout{{ }}
# CHECK-LABEL: // CASE: read_through_counts_rounds_of_gates_and_a_readout_alap{{$}}
# CHECK-NEXT:  {{^}}[[#CALLS5:]]{{$}}
# CHECK-NEXT:  {{^}}[[#KEPT5:]]{{$}}
# CHECK-NEXT:  {{^}}[[#max(CALLS5,KEPT5)]]{{$}}
# CHECK-NEXT:  {{^}}[[#LOOPS5:]]{{$}}
# CHECK-NEXT:  {{^}}[[#LOOPS5]]{{$}}
# CHECK-LABEL: // CASE: read_through_entry_rounds_of_gates_and_a_readout_alap{{$}}
# CHECK-NOT:   pulse.drive{{ }}
# CHECK-NOT:   pulse.readout{{ }}
# CHECK-LABEL: // CASE: read_through_counts_a_correction_in_each_round_alap{{$}}
# CHECK-NEXT:  {{^}}[[#CALLS6:]]{{$}}
# CHECK-NEXT:  {{^}}[[#KEPT6:]]{{$}}
# CHECK-NEXT:  {{^}}[[#max(CALLS6,KEPT6)]]{{$}}
# CHECK-NEXT:  {{^}}[[#LOOPS6:]]{{$}}
# CHECK-NEXT:  {{^}}[[#LOOPS6]]{{$}}
# CHECK-LABEL: // CASE: read_through_entry_a_correction_in_each_round_alap{{$}}
# CHECK-NOT:   pulse.drive{{ }}
# CHECK-NOT:   pulse.readout{{ }}
# CHECK-LABEL: // CASE: read_through_counts_the_round_before_decides_alap{{$}}
# CHECK-NEXT:  {{^}}[[#CALLS7:]]{{$}}
# CHECK-NEXT:  {{^}}[[#KEPT7:]]{{$}}
# CHECK-NEXT:  {{^}}[[#max(CALLS7,KEPT7)]]{{$}}
# CHECK-NEXT:  {{^}}[[#LOOPS7:]]{{$}}
# CHECK-NEXT:  {{^}}[[#LOOPS7]]{{$}}
# CHECK-LABEL: // CASE: read_through_entry_the_round_before_decides_alap{{$}}
# CHECK-NOT:   pulse.drive{{ }}
# CHECK-NOT:   pulse.readout{{ }}
# CHECK-LABEL: // CASE: read_through_counts_the_last_round_read_after_alap{{$}}
# CHECK-NEXT:  {{^}}[[#CALLS8:]]{{$}}
# CHECK-NEXT:  {{^}}[[#KEPT8:]]{{$}}
# CHECK-NEXT:  {{^}}[[#max(CALLS8,KEPT8)]]{{$}}
# CHECK-NEXT:  {{^}}[[#LOOPS8:]]{{$}}
# CHECK-NEXT:  {{^}}[[#LOOPS8]]{{$}}
# CHECK-LABEL: // CASE: read_through_entry_the_last_round_read_after_alap{{$}}
# CHECK-NOT:   pulse.drive{{ }}
# CHECK-NOT:   pulse.readout{{ }}
# CHECK-LABEL: // CASE: read_through_counts_rounds_of_gates_and_a_readout_rcp{{$}}
# CHECK-NEXT:  {{^}}[[#CALLS9:]]{{$}}
# CHECK-NEXT:  {{^}}[[#KEPT9:]]{{$}}
# CHECK-NEXT:  {{^}}[[#max(CALLS9,KEPT9)]]{{$}}
# CHECK-NEXT:  {{^}}[[#LOOPS9:]]{{$}}
# CHECK-NEXT:  {{^}}[[#LOOPS9]]{{$}}
# CHECK-LABEL: // CASE: read_through_entry_rounds_of_gates_and_a_readout_rcp{{$}}
# CHECK-NOT:   pulse.drive{{ }}
# CHECK-NOT:   pulse.readout{{ }}
# CHECK-LABEL: // CASE: read_through_counts_a_correction_in_each_round_rcp{{$}}
# CHECK-NEXT:  {{^}}[[#CALLS10:]]{{$}}
# CHECK-NEXT:  {{^}}[[#KEPT10:]]{{$}}
# CHECK-NEXT:  {{^}}[[#max(CALLS10,KEPT10)]]{{$}}
# CHECK-NEXT:  {{^}}[[#LOOPS10:]]{{$}}
# CHECK-NEXT:  {{^}}[[#LOOPS10]]{{$}}
# CHECK-LABEL: // CASE: read_through_entry_a_correction_in_each_round_rcp{{$}}
# CHECK-NOT:   pulse.drive{{ }}
# CHECK-NOT:   pulse.readout{{ }}
# CHECK-LABEL: // CASE: read_through_counts_the_round_before_decides_rcp{{$}}
# CHECK-NEXT:  {{^}}[[#CALLS11:]]{{$}}
# CHECK-NEXT:  {{^}}[[#KEPT11:]]{{$}}
# CHECK-NEXT:  {{^}}[[#max(CALLS11,KEPT11)]]{{$}}
# CHECK-NEXT:  {{^}}[[#LOOPS11:]]{{$}}
# CHECK-NEXT:  {{^}}[[#LOOPS11]]{{$}}
# CHECK-LABEL: // CASE: read_through_entry_the_round_before_decides_rcp{{$}}
# CHECK-NOT:   pulse.drive{{ }}
# CHECK-NOT:   pulse.readout{{ }}
# CHECK-LABEL: // CASE: read_through_counts_the_last_round_read_after_rcp{{$}}
# CHECK-NEXT:  {{^}}[[#CALLS12:]]{{$}}
# CHECK-NEXT:  {{^}}[[#KEPT12:]]{{$}}
# CHECK-NEXT:  {{^}}[[#max(CALLS12,KEPT12)]]{{$}}
# CHECK-NEXT:  {{^}}[[#LOOPS12:]]{{$}}
# CHECK-NEXT:  {{^}}[[#LOOPS12]]{{$}}
# CHECK-LABEL: // CASE: read_through_entry_the_last_round_read_after_rcp{{$}}
# CHECK-NOT:   pulse.drive{{ }}
# CHECK-NOT:   pulse.readout{{ }}
# CHECK-LABEL: // CASE: read_through_counts_rounds_of_gates_and_a_readout_alap_rcp{{$}}
# CHECK-NEXT:  {{^}}[[#CALLS13:]]{{$}}
# CHECK-NEXT:  {{^}}[[#KEPT13:]]{{$}}
# CHECK-NEXT:  {{^}}[[#max(CALLS13,KEPT13)]]{{$}}
# CHECK-NEXT:  {{^}}[[#LOOPS13:]]{{$}}
# CHECK-NEXT:  {{^}}[[#LOOPS13]]{{$}}
# CHECK-LABEL: // CASE: read_through_entry_rounds_of_gates_and_a_readout_alap_rcp{{$}}
# CHECK-NOT:   pulse.drive{{ }}
# CHECK-NOT:   pulse.readout{{ }}
# CHECK-LABEL: // CASE: read_through_counts_a_correction_in_each_round_alap_rcp{{$}}
# CHECK-NEXT:  {{^}}[[#CALLS14:]]{{$}}
# CHECK-NEXT:  {{^}}[[#KEPT14:]]{{$}}
# CHECK-NEXT:  {{^}}[[#max(CALLS14,KEPT14)]]{{$}}
# CHECK-NEXT:  {{^}}[[#LOOPS14:]]{{$}}
# CHECK-NEXT:  {{^}}[[#LOOPS14]]{{$}}
# CHECK-LABEL: // CASE: read_through_entry_a_correction_in_each_round_alap_rcp{{$}}
# CHECK-NOT:   pulse.drive{{ }}
# CHECK-NOT:   pulse.readout{{ }}
# CHECK-LABEL: // CASE: read_through_counts_the_round_before_decides_alap_rcp{{$}}
# CHECK-NEXT:  {{^}}[[#CALLS15:]]{{$}}
# CHECK-NEXT:  {{^}}[[#KEPT15:]]{{$}}
# CHECK-NEXT:  {{^}}[[#max(CALLS15,KEPT15)]]{{$}}
# CHECK-NEXT:  {{^}}[[#LOOPS15:]]{{$}}
# CHECK-NEXT:  {{^}}[[#LOOPS15]]{{$}}
# CHECK-LABEL: // CASE: read_through_entry_the_round_before_decides_alap_rcp{{$}}
# CHECK-NOT:   pulse.drive{{ }}
# CHECK-NOT:   pulse.readout{{ }}
# CHECK-LABEL: // CASE: read_through_counts_the_last_round_read_after_alap_rcp{{$}}
# CHECK-NEXT:  {{^}}[[#CALLS16:]]{{$}}
# CHECK-NEXT:  {{^}}[[#KEPT16:]]{{$}}
# CHECK-NEXT:  {{^}}[[#max(CALLS16,KEPT16)]]{{$}}
# CHECK-NEXT:  {{^}}[[#LOOPS16:]]{{$}}
# CHECK-NEXT:  {{^}}[[#LOOPS16]]{{$}}
# CHECK-LABEL: // CASE: read_through_entry_the_last_round_read_after_alap_rcp{{$}}
# CHECK-NOT:   pulse.drive{{ }}
# CHECK-NOT:   pulse.readout{{ }}

# Rounds of a code's size: one readout call for each check.
# CHECK-LABEL: // CASE: code_rounds_asap{{$}}
# CHECK-COUNT-8: pulse.call @read(
# CHECK-NOT:   pulse.call @read(
# CHECK-LABEL: // CASE: code_rounds_alap{{$}}
# CHECK-COUNT-8: pulse.call @read(
# CHECK-NOT:   pulse.call @read(
# CHECK-LABEL: // CASE: code_rounds_rcp{{$}}
# CHECK-COUNT-8: pulse.call @read(
# CHECK-NOT:   pulse.call @read(
# CHECK-LABEL: // CASE: code_rounds_alap_rcp{{$}}
# CHECK-COUNT-8: pulse.call @read(
# CHECK-NOT:   pulse.call @read(
