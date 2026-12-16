# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# A tone change in each round of a loop on a readout, kept and written out,
# and a shot whose readout is a call. Replaces, from
# tests/test_tone_change_after_feedback_latency.py (their IR checks):
#   test_a_kept_loop_makes_each_rounds_tone_change_once_its_outcome_is_usable
#   test_a_tone_change_in_a_branch_on_a_measurement_a_call_returns_waits_for_the_latency

import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse import Controller, ControlSystem
from cudaq_pulse.controller import ReadoutLine
from cudaq_pulse.quantum_systems import PhysicalQudit

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.test_calls_kept_records import a_correction_in_each_round, write  # noqa: E402

POLICIES = ["asap", "alap", "rcp", "alap_rcp"]
LATENCY = 400
CLOCK_GHZ = 2.0


def _qpu(latency):
    qudits = {
        i: PhysicalQudit(i, 4.5e9 + 1.0e5 * i, 37.7, 9.2, anharmonicity_hz=-215e6) for i in range(2)
    }
    extra = {"feedback_latency_cycles": latency} if latency else {}
    controller = Controller(
        clock_ghz=CLOCK_GHZ,
        drive_lines=[0, 1],
        readout_lines=[ReadoutLine([0, 1], max_concurrent_tones=2)],
        max_amplitude=1.0,
        **extra,
    )
    system = ControlSystem(
        controllers=[controller],
        reference_clock_ghz=CLOCK_GHZ,
        max_concurrent_drives=2,
        max_concurrent_readouts=2,
    )
    return pulse.quantum_system(
        name=f"tone_latency_{latency}", qudits=qudits, control_system=system, clock_ghz=CLOCK_GHZ
    )


def _lowered(kernel, latency, policy, **options):
    qpu = _qpu(latency)
    return pulse.compile(kernel, quantum_system=qpu, schedule=policy, **options).lower(
        qpu.qudits[0:2]
    )


@pulse.kernel
def retuned_in_each_round(qs):
    d = get_drive_line(qs[1])
    r = get_readout_line(qs[0])
    for _ in range(3):
        if readout(r, square(400, 0.05)):
            shift_frequency(d.tone, 1.0e6)


def a_correction_after_a_readout_call(shot):
    m = shot.read(1)

    def arm(a):
        a.shift_phase(0, 0.25)
        a.x(0)

    shot.if_set(m, 0, arm)


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


for policy in POLICIES:
    rolled = _lowered(retuned_in_each_round, LATENCY, policy, unroll_threshold=0)
    case(f"rounds_rolled_{policy}", rolled.mlir())
    written_out = _lowered(retuned_in_each_round, LATENCY, policy, unroll_threshold=10**6)
    case(f"rounds_written_out_{policy}", written_out.mlir())

for build_id, build in [
    ("once", a_correction_after_a_readout_call),
    ("rounds", a_correction_in_each_round),
]:
    for policy in POLICIES:
        kept, _ = write(build, 2)
        case(f"call_{build_id}_{policy}", kept)

# CHECK-LABEL: // CASE: rounds_rolled_asap{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rounds_written_out_asap{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds_rolled_alap{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rounds_written_out_alap{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds_rolled_rcp{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rounds_written_out_rcp{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: rounds_rolled_alap_rcp{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rounds_written_out_alap_rcp{{$}}
# CHECK-NOT:   scf.for

# CHECK-LABEL: // CASE: call_once_asap{{$}}
# CHECK:       pulse.call @read(
# CHECK-LABEL: // CASE: call_once_alap{{$}}
# CHECK:       pulse.call @read(
# CHECK-LABEL: // CASE: call_once_rcp{{$}}
# CHECK:       pulse.call @read(
# CHECK-LABEL: // CASE: call_once_alap_rcp{{$}}
# CHECK:       pulse.call @read(
# CHECK-LABEL: // CASE: call_rounds_asap{{$}}
# CHECK:       pulse.call @read(
# CHECK-LABEL: // CASE: call_rounds_alap{{$}}
# CHECK:       pulse.call @read(
# CHECK-LABEL: // CASE: call_rounds_rcp{{$}}
# CHECK:       pulse.call @read(
# CHECK-LABEL: // CASE: call_rounds_alap_rcp{{$}}
# CHECK:       pulse.call @read(
