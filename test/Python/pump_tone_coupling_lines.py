# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# A tone on the coupling line of two qudits whose operator turns: the
# modules of the pytest's kernels, a refusal's message, and the pass over
# test/Dialect/Pulse/swapped_tones_in_kept_loops.mlir at 3 to 40 rounds.
# Replaces, from tests/runtime/test_pump_tone.py:
#   test_the_tone_of_a_two_photon_line_is_at_the_operators_frequency
#   test_the_exchange_line_has_a_tone_at_the_detuning
#   test_a_kept_loop_follows_each_rounds_changes_at_their_times
#   test_a_change_made_while_the_pump_plays_is_refused_by_name
#   test_a_z_in_each_round_turns_the_pumps_after_it_kept_or_unrolled
#   test_a_pump_tone_changed_before_a_kept_loop_and_in_it_compiles
#   test_a_z_on_tones_a_kept_loop_swaps_each_round_is_refused_at_any_length

import shutil
import subprocess
import sys
from pathlib import Path

import cudaq_pulse as pulse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.runtime.test_pump_tone import (  # noqa: E402
    _exchange_system,
    _fock,
    _run,
    _system,
    changes_each_round,
    pump_sync_z,
    pumped,
    stepped,
    z_during_pump,
    z_pump_sync,
)


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# A two-photon line: its tone at |-2 f_s + f_b| = 2 GHz, turned by 2 x and -x.
qs = _system()
text = (
    pulse.compile(pumped, quantum_system=qs).lower(qs.qudits[0], qs.qudits[1], 0.0, 1.0, 40).mlir()
)
case("two_photon_tone", text)
case("two_photon_coupling_tone", text)
case("two_photon_hz", text)
case("two_photon_drive", text)
case("two_photon_drive_types", text)

# CHECK-LABEL: // CASE: two_photon_tone{{$}}
# CHECK:       pulse.tone %
# CHECK-LABEL: // CASE: two_photon_coupling_tone{{$}}
# CHECK:       pulse.coupling_tone = array<i64: 0, 2, 1, -1>
# CHECK-LABEL: // CASE: two_photon_hz{{$}}
# CHECK:       2.000000e+09
# CHECK-LABEL: // CASE: two_photon_drive{{$}}
# CHECK:       pulse.drive %
# CHECK-LABEL: // CASE: two_photon_drive_types{{$}}
# CHECK:       !pulse.coupling_line, !pulse.waveform, !pulse.tone

# An exchange line: its tone at the detuning.
qs = _exchange_system()
lowered = pulse.compile(pumped, quantum_system=qs).lower(qs.qudits[0], qs.qudits[1], 0.0, 0.5, 40)
case("exchange", lowered.mlir())

# CHECK-LABEL: // CASE: exchange{{$}}
# CHECK:       pulse.coupling_tone = array<i64: 0, -1, 1, 1>

# A kept loop whose rounds change the drive tone the pump follows.
qs = _system()
lowered = pulse.compile(changes_each_round, quantum_system=qs, schedule="asap").lower(
    qs.qudits[0], qs.qudits[1], 0.3, 1.0e5, 12
)
case("changes_each_round", lowered.mlir())

# CHECK-LABEL: // CASE: changes_each_round{{$}}
# CHECK:       scf.for

# A change made while the pump drives is refused by name, not by op.
try:
    _run(z_during_pump, _system(), psi0=_fock(2, 0), schedule="asap")
except pulse.CompilationError as raised:
    case("refused", str(raised))
print("// END: refused")

# CHECK-LABEL: // CASE: refused{{$}}
# CHECK-NOT:   pulse.drive

# A Z in each round, the loop kept (threshold 0) or written out (64).
for threshold in (0, 64):
    for kernel in (pump_sync_z, z_pump_sync):
        qs = _system()
        lowered = pulse.compile(kernel, quantum_system=qs, unroll_threshold=threshold).lower(
            qs.qudits[0], qs.qudits[1], 0.1
        )
        case(f"z_each_round_{kernel.__name__}_{threshold}", lowered.mlir())

# CHECK-LABEL: // CASE: z_each_round_pump_sync_z_0{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: z_each_round_z_pump_sync_0{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: z_each_round_pump_sync_z_64{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: z_each_round_z_pump_sync_64{{$}}
# CHECK-NOT:   scf.for

# The pump's tone changed before a kept loop and in it.
lowered = pulse.compile(stepped, quantum_system=qs).lower(qs.qudits[0], qs.qudits[1], 12)
case("stepped", lowered.mlir())

# CHECK-LABEL: // CASE: stepped{{$}}
# CHECK:       scf.for

# The swapped tones of test/Dialect/Pulse/swapped_tones_in_kept_loops.mlir at
# 3 to 40 rounds: one op is refused, %38, at every length.
source = (
    Path(__file__).resolve().parents[1] / "Dialect" / "Pulse" / "swapped_tones_in_kept_loops.mlir"
).read_text()
driver = shutil.which("cudaq-pulse-opt")
for rounds in range(3, 41):
    text = source.replace(
        "%c3 = arith.constant 40 : index", f"%c3 = arith.constant {rounds} : index"
    )
    out = subprocess.run(
        [driver, "--pulse-frame-changes"],
        input=text,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    ).stdout
    case(f"swapped_{rounds}", out)

# CHECK-LABEL: // CASE: swapped_3{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_4{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_5{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_6{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_7{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_8{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_9{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_10{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_11{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_12{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_13{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_14{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_15{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_16{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_17{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_18{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_19{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_20{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_21{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_22{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_23{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_24{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_25{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_26{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_27{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_28{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_29{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_30{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_31{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_32{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_33{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_34{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_35{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_36{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_37{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_38{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_39{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK-LABEL: // CASE: swapped_40{{$}}
# CHECK-NOT:   written out place it at other times in some rounds
# CHECK:       {{^[[:space:]]*%38[[:space:]]* = .*written out place it at other times in some rounds}}
# CHECK-NOT:   written out place it at other times in some rounds
