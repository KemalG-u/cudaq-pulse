# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck %s

# Each auxiliary qudit of a surface-17 memory is read out and reset on its
# own controller: a round of the rolled loop takes on three controllers what
# it takes on one, and the rounds stay one scf.for. Replaces
# test_syndrome_rounds_with_resets_take_one_controller_s_time_on_several of
# tests/test_feedback_latency_schedules.py.

import cudaq_pulse as pulse
from cudaq_pulse import Controller, ControlSystem
from cudaq_pulse.controller import ReadoutLine
from cudaq_pulse.quantum_systems.transmon import CZ_LAYERS


def _surface17(groups):
    controllers = [
        Controller(
            clock_ghz=2.0,
            drive_lines=group,
            readout_lines=[ReadoutLine(group, max_concurrent_tones=len(group))],
            feedback_latency_cycles=400,
            **({"peer_latency_cycles": 200} if len(groups) > 1 else {}),
        )
        for group in groups
    ]
    return pulse.quantum_system(
        "transmon_surface17",
        control_system=ControlSystem(controllers=controllers, reference_clock_ghz=2.0),
    )


def _syndrome_rounds(rounds):
    auxiliaries = range(9, 17)

    @pulse.kernel(unroll_threshold=0)
    def memory(*qudits):
        d = [get_drive_line(q) for q in qudits]
        r = [get_readout_line(q) for q in qudits]
        half = drag(24 * pulse.ns, 0.25, 6 * pulse.ns, 0.5)
        flip = drag(24 * pulse.ns, 0.5, 6 * pulse.ns, 0.5)
        for _ in range(rounds):
            for a in auxiliaries:
                drive(d[a], half)
            for layer in CZ_LAYERS:
                for a, q in layer:
                    sync(d[a], d[q])
                    wait(d[a], 40 * pulse.ns)
                    wait(d[q], 40 * pulse.ns)
            for a in auxiliaries:
                drive(d[a], half)
            for a in auxiliaries:
                sync(d[a], r[a])
                if readout(r[a], square(500 * pulse.ns, 0.05)):
                    drive(d[a], flip)
            sync(*d, *r)

    return memory


one = _surface17([list(range(17))])
three = _surface17([list(range(7)), list(range(7, 14)), list(range(14, 17))])
for policy in ["asap", "alap", "rcp", "alap_rcp"]:
    took = {}
    for name, qpu in (("one", one), ("three", three)):
        for rounds in (4, 8):
            print(f"// CASE: policy={policy} controllers={name} rounds={rounds} .")
            lowered = pulse.compile(
                _syndrome_rounds(rounds), quantum_system=qpu, schedule=policy
            ).lower(*qpu.qudits)
            print(lowered.mlir())
            took[name, rounds] = lowered.duration
    print(f"// CASE: policy={policy} durations .")
    for rounds in (4, 8):
        print(
            f"three controllers take one's time, {rounds} rounds: {took['three', rounds] == took['one', rounds]}"
        )


# CHECK-LABEL: // CASE: policy=asap controllers=one rounds=4 .
# CHECK-NOT:   scf.for
# CHECK:       scf.for %{{.*}} = %c0 to %c4 step %c1
# CHECK-NOT:   scf.for

# CHECK-LABEL: // CASE: policy=asap controllers=one rounds=8 .
# CHECK-NOT:   scf.for
# CHECK:       scf.for %{{.*}} = %c0 to %c8 step %c1
# CHECK-NOT:   scf.for

# CHECK-LABEL: // CASE: policy=asap controllers=three rounds=4 .
# CHECK-NOT:   scf.for
# CHECK:       scf.for %{{.*}} = %c0 to %c4 step %c1
# CHECK-NOT:   scf.for

# CHECK-LABEL: // CASE: policy=asap controllers=three rounds=8 .
# CHECK-NOT:   scf.for
# CHECK:       scf.for %{{.*}} = %c0 to %c8 step %c1
# CHECK-NOT:   scf.for

# CHECK-LABEL: // CASE: policy=asap durations .
# CHECK-NEXT:  three controllers take one's time, 4 rounds: True
# CHECK-NEXT:  three controllers take one's time, 8 rounds: True

# CHECK-LABEL: // CASE: policy=alap controllers=one rounds=4 .
# CHECK-NOT:   scf.for
# CHECK:       scf.for %{{.*}} = %c0 to %c4 step %c1
# CHECK-NOT:   scf.for

# CHECK-LABEL: // CASE: policy=alap controllers=one rounds=8 .
# CHECK-NOT:   scf.for
# CHECK:       scf.for %{{.*}} = %c0 to %c8 step %c1
# CHECK-NOT:   scf.for

# CHECK-LABEL: // CASE: policy=alap controllers=three rounds=4 .
# CHECK-NOT:   scf.for
# CHECK:       scf.for %{{.*}} = %c0 to %c4 step %c1
# CHECK-NOT:   scf.for

# CHECK-LABEL: // CASE: policy=alap controllers=three rounds=8 .
# CHECK-NOT:   scf.for
# CHECK:       scf.for %{{.*}} = %c0 to %c8 step %c1
# CHECK-NOT:   scf.for

# CHECK-LABEL: // CASE: policy=alap durations .
# CHECK-NEXT:  three controllers take one's time, 4 rounds: True
# CHECK-NEXT:  three controllers take one's time, 8 rounds: True

# CHECK-LABEL: // CASE: policy=rcp controllers=one rounds=4 .
# CHECK-NOT:   scf.for
# CHECK:       scf.for %{{.*}} = %c0 to %c4 step %c1
# CHECK-NOT:   scf.for

# CHECK-LABEL: // CASE: policy=rcp controllers=one rounds=8 .
# CHECK-NOT:   scf.for
# CHECK:       scf.for %{{.*}} = %c0 to %c8 step %c1
# CHECK-NOT:   scf.for

# CHECK-LABEL: // CASE: policy=rcp controllers=three rounds=4 .
# CHECK-NOT:   scf.for
# CHECK:       scf.for %{{.*}} = %c0 to %c4 step %c1
# CHECK-NOT:   scf.for

# CHECK-LABEL: // CASE: policy=rcp controllers=three rounds=8 .
# CHECK-NOT:   scf.for
# CHECK:       scf.for %{{.*}} = %c0 to %c8 step %c1
# CHECK-NOT:   scf.for

# CHECK-LABEL: // CASE: policy=rcp durations .
# CHECK-NEXT:  three controllers take one's time, 4 rounds: True
# CHECK-NEXT:  three controllers take one's time, 8 rounds: True

# CHECK-LABEL: // CASE: policy=alap_rcp controllers=one rounds=4 .
# CHECK-NOT:   scf.for
# CHECK:       scf.for %{{.*}} = %c0 to %c4 step %c1
# CHECK-NOT:   scf.for

# CHECK-LABEL: // CASE: policy=alap_rcp controllers=one rounds=8 .
# CHECK-NOT:   scf.for
# CHECK:       scf.for %{{.*}} = %c0 to %c8 step %c1
# CHECK-NOT:   scf.for

# CHECK-LABEL: // CASE: policy=alap_rcp controllers=three rounds=4 .
# CHECK-NOT:   scf.for
# CHECK:       scf.for %{{.*}} = %c0 to %c4 step %c1
# CHECK-NOT:   scf.for

# CHECK-LABEL: // CASE: policy=alap_rcp controllers=three rounds=8 .
# CHECK-NOT:   scf.for
# CHECK:       scf.for %{{.*}} = %c0 to %c8 step %c1
# CHECK-NOT:   scf.for

# CHECK-LABEL: // CASE: policy=alap_rcp durations .
# CHECK-NEXT:  three controllers take one's time, 4 rounds: True
# CHECK-NEXT:  three controllers take one's time, 8 rounds: True
