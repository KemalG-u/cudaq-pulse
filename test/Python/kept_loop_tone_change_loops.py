# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# A loop that changes a tone after a conditional drive, kept rolled
# (unroll_threshold=0) and written out (1000), with the default passes and
# none. Replaces the text checks of, from tests/test_kept_loop_tone_changes.py:
#   test_a_kept_loop_lists_a_change_after_the_conditional_drive_before_it
#   test_a_kept_loop_that_retunes_after_a_conditional_drive_simulates_as_written_out
# As the suite does, the process quantum system is the ladder of 8192 qudits.

import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.classical import Link
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q, ladder_target  # noqa: E402

register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")

ONE = pulse.ControlSystem(links={"fb": Link(fixed_ns=4, feedback_ns=8)})
PASSES = {"default_passes": None, "no_passes": []}


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


def _lowered(body, threshold, passes, *values):
    options = {} if passes is None else {"passes": passes}
    kernel = pulse.kernel(body, unroll_threshold=threshold)
    return pulse.compile(kernel, control_system=ONE, **options).lower(Q[0], Q[1], *values)


def change_after_a_conditional_drive(a, b, rounds: int):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    for _ in range(rounds):
        m = readout(rb, square(200, 0.05))
        if m:
            drive(db, square(40, 0.2))
        shift_phase(db.tone, 0.25)


def retunes_after_a_conditional_drive(a, b, rounds: int):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    for _ in range(rounds):
        m = readout(rb, square(200, 0.05))
        if m:
            drive(db, square(40, 0.2))
        shift_frequency(db.tone, 1e6)
    drive(db, square(40, 0.2))


# Kept, the loop is there; written out, it is not.
for name, passes in PASSES.items():
    for rounds in (1, 3):
        kept = _lowered(change_after_a_conditional_drive, 0, passes, rounds)
        written_out = _lowered(change_after_a_conditional_drive, 1000, passes, rounds)
        case(f"change_kept_{name}_{rounds}", kept.mlir())
        case(f"change_written_out_{name}_{rounds}", written_out.mlir())
    kept = _lowered(retunes_after_a_conditional_drive, 0, passes, 3)
    written_out = _lowered(retunes_after_a_conditional_drive, 1000, passes, 3)
    case(f"retune_kept_{name}", kept.mlir())
    case(f"retune_written_out_{name}", written_out.mlir())
# CHECK-LABEL: // CASE: change_kept_default_passes_1{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: change_written_out_default_passes_1{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: change_kept_default_passes_3{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: change_written_out_default_passes_3{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: retune_kept_default_passes{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: retune_written_out_default_passes{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: change_kept_no_passes_1{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: change_written_out_no_passes_1{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: change_kept_no_passes_3{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: change_written_out_no_passes_3{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: retune_kept_no_passes{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: retune_written_out_no_passes{{$}}
# CHECK-NOT:   scf.for
