# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck %s

# Loops kept rolled and scheduled per iteration, tones kept in a list and
# retuned in a rolled loop, the documented waveforms and their algebra as
# typed ops, a custom waveform sampled rather than named. Replaces these
# tests of tests/test_semantic_regressions.py:
# test_constant_loop_is_retained_and_scheduled_per_iteration,
# test_tones_kept_in_a_list_and_retuned_stay_in_a_rolled_loop,
# test_documented_waveforms_and_algebra_lower_to_typed_ops,
# test_custom_waveform_is_sampled_not_named.
# As the suite does, the process quantum system is the ladder of 8192
# qudits and the handles are those of the ladder of 256 (tests/conftest.py,
# tests/_handles.py).

import os

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import PhysicalQudit
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system


def ladder_target(n: int) -> pulse.QuantumSystem:
    return pulse.quantum_system(
        name=f"ladder:{n}",
        qudits={
            i: PhysicalQudit(i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-300e6)
            for i in range(n)
        },
    )


register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")
Q = ladder_target(256).qudits


# A loop of a constant waveform: one drive in one scf.for, scheduled at
# 0, 10, 20, 30, 40 for 10 cycles each.
@pulse.kernel
def constant_loop(q):
    line = get_drive_line(q)
    waveform = square(10, 0.2)
    for _ in range(5):
        drive(line, waveform)


compiled = pulse.compile(constant_loop, schedule="asap", passes=(), unroll_threshold=0).lower(Q[0])
print("// CASE: constant loop")
print(f"schedule: {[(e.start_cycles, e.duration_cycles) for e in compiled.schedule]}")
print("// CASE: constant loop loops")
print(compiled.mlir())
print("// CASE: constant loop drives")
print(compiled.mlir())

# CHECK-LABEL: // CASE: constant loop
# CHECK:       schedule: [(0, 10), (10, 10), (20, 10), (30, 10), (40, 10)]
# CHECK-LABEL: // CASE: constant loop loops
# CHECK:       scf.for
# CHECK-LABEL: // CASE: constant loop drives
# CHECK:       = pulse.drive{{ }}
# CHECK-NOT:   = pulse.drive{{ }}


# Tones kept in a list and retuned, from constants or from run-time
# frequencies: one scf.for, two drives and two set_frequency ops; 40 drives
# scheduled, the last ending at 20 * 20.
@pulse.kernel
def constant(qs):
    lines = [get_drive_line(q) for q in qs]
    for d, f in zip(lines, (5.0e9, 5.1e9), strict=True):
        set_frequency(d.tone, f)
    for _ in range(20):
        for d in lines:
            drive(d, square(20, 0.3))


@pulse.kernel
def runtime(qs, f0: float, f1: float):
    lines = [get_drive_line(q) for q in qs]
    for d, f in zip(lines, (f0, f1), strict=True):
        set_frequency(d.tone, f)
    for _ in range(20):
        for d in lines:
            drive(d, square(20, 0.3))


for symbolic in (False, True):
    args = (5.0e9, 5.1e9) if symbolic else ()
    compiled = pulse.compile(runtime if symbolic else constant).lower(Q[0:2], *args)
    text = compiled.mlir()
    drives = [e for e in compiled.schedule if e.kind == "drive"]
    print(f"// CASE: retuned tones symbolic={symbolic}")
    print(f"drives: {len(drives)}")
    print(f"end: {max(e.start_cycles + e.duration_cycles for e in drives)}")
    print(f"// CASE: retuned tones symbolic={symbolic} loops")
    print(text)
    print(f"// CASE: retuned tones symbolic={symbolic} drives")
    print(text)
    print(f"// CASE: retuned tones symbolic={symbolic} retunes")
    print(text)

# CHECK-LABEL: // CASE: retuned tones symbolic=False
# CHECK:       drives: 40
# CHECK:       end: 400
# CHECK-LABEL: // CASE: retuned tones symbolic=False loops
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: retuned tones symbolic=False drives
# CHECK-COUNT-2: = pulse.drive{{ }}
# CHECK-NOT:   = pulse.drive{{ }}
# CHECK-LABEL: // CASE: retuned tones symbolic=False retunes
# CHECK-COUNT-2: pulse.set_frequency
# CHECK-NOT:   pulse.set_frequency
# CHECK-LABEL: // CASE: retuned tones symbolic=True
# CHECK:       drives: 40
# CHECK:       end: 400
# CHECK-LABEL: // CASE: retuned tones symbolic=True loops
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: retuned tones symbolic=True drives
# CHECK-COUNT-2: = pulse.drive{{ }}
# CHECK-NOT:   = pulse.drive{{ }}
# CHECK-LABEL: // CASE: retuned tones symbolic=True retunes
# CHECK-COUNT-2: pulse.set_frequency
# CHECK-NOT:   pulse.set_frequency


# The documented waveforms and their algebra lower to typed ops; the one
# drive starts at 0 and lasts 4 cycles.
@pulse.kernel
def algebra(q):
    line = get_drive_line(q)
    left = cosine(4, 0.2)
    right = custom_samples([0.1, 0.2, 0.3, 0.4])
    combined = wf_add(left, right)
    scaled = wf_scale(combined, 2.0)
    negated = wf_neg(scaled)
    drive(line, negated)


print("// CASE: waveform algebra")
print(pulse.compile(algebra, passes=(), schedule="asap").lower(Q[0]).mlir())

# CHECK-LABEL: // CASE: waveform algebra
# CHECK-DAG:   pulse.cosine
# CHECK-DAG:   pulse.custom_samples
# CHECK-DAG:   pulse.add
# CHECK-DAG:   pulse.scale
# CHECK-DAG:   pulse.neg
# CHECK:       = pulse.drive{{ }}
# CHECK-SAME:  duration_cycles = 4 : i64, start_cycles = 0 : i64
# CHECK-NOT:   = pulse.drive{{ }}


# A custom waveform of a Python function is sampled, not named.
@pulse.kernel
def sampled(q):
    line = get_drive_line(q)
    drive(line, custom(8, abs))


print("// CASE: custom waveform")
print(pulse.compile(sampled, passes=()).lower(Q[0]).mlir())
print("// END")

# CHECK-LABEL: // CASE: custom waveform
# CHECK-NOT:   @abs
# CHECK:       pulse.custom_samples
# CHECK-NOT:   @abs
# CHECK-LABEL: // END
