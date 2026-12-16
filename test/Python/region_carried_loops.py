# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Rolled loops that branch on a measurement carried from the round before
# stay loops under every schedule policy. Replaces, from
# tests/test_region_scheduling.py:
#   test_a_branch_on_a_carried_measurement_waits_for_its_readout

import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q, ladder_target  # noqa: E402

# As tests/conftest.py does.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


@pulse.kernel(unroll_threshold=0)
def _carried_round(qs):
    d1 = get_drive_line(qs[1])
    r0 = get_readout_line(qs[0])
    m = readout(r0, square(400, 0.05))
    for _ in range(40):
        if m:
            drive(d1, square(40, 0.5))
        wait(d1, 600)
        m = readout(r0, square(400, 0.05))


@pulse.kernel(unroll_threshold=0)
def _rus_long_arm(qs):
    d0 = get_drive_line(qs[0])
    r0 = get_readout_line(qs[0])
    m = readout(r0, square(400, 0.05))
    for _ in range(20):
        if m:
            drive(d0, square(360, 0.5))
            sync(d0, r0)
            m = readout(r0, square(400, 0.05))


@pulse.kernel(unroll_threshold=0)
def _carried_longdrive(qs):
    d1 = get_drive_line(qs[1])
    r0 = get_readout_line(qs[0])
    m = readout(r0, square(40, 0.05))
    for _ in range(40):
        if m:
            drive(d1, square(400, 0.5))
        m = readout(r0, square(40, 0.05))


@pulse.kernel(unroll_threshold=0)
def _readout_before_branch(qs):
    d1 = get_drive_line(qs[1])
    r0 = get_readout_line(qs[0])
    m = readout(r0, square(400, 0.05))
    for _ in range(20):
        m2 = readout(r0, square(400, 0.05))
        if m:
            drive(d1, square(40, 0.5))
        m = m2


@pulse.kernel(unroll_threshold=0)
def _nested_carry(qs):
    d1 = get_drive_line(qs[1])
    r0 = get_readout_line(qs[0])
    m = readout(r0, square(40, 0.05))
    for _ in range(3):
        for _ in range(4):
            if m:
                drive(d1, square(400, 0.5))
            m = readout(r0, square(40, 0.05))


_CARRIED = {
    "carried_round": _carried_round,
    "rus_long_arm": _rus_long_arm,
    "carried_longdrive": _carried_longdrive,
    "readout_before_branch": _readout_before_branch,
    "nested": _nested_carry,
}

# None: the default policy.
for kernel in _CARRIED:
    for policy in ["asap", "alap", "rcp", "alap_rcp", None]:
        options = {"schedule": policy} if policy else {}
        compiled = pulse.compile(_CARRIED[kernel], **options).lower(Q[0:2])
        case(f"{kernel}_{policy}", compiled.mlir())
# CHECK-LABEL: // CASE: carried_round_asap{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: carried_round_alap{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: carried_round_rcp{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: carried_round_alap_rcp{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: carried_round_None{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rus_long_arm_asap{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rus_long_arm_alap{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rus_long_arm_rcp{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rus_long_arm_alap_rcp{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rus_long_arm_None{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: carried_longdrive_asap{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: carried_longdrive_alap{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: carried_longdrive_rcp{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: carried_longdrive_alap_rcp{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: carried_longdrive_None{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: readout_before_branch_asap{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: readout_before_branch_alap{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: readout_before_branch_rcp{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: readout_before_branch_alap_rcp{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: readout_before_branch_None{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: nested_asap{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: nested_alap{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: nested_rcp{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: nested_alap_rcp{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: nested_None{{$}}
# CHECK:       scf.for
