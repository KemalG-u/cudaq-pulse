# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck %s

# A loop over range() is kept rolled by default and written out round by
# round past its unroll threshold: the same kernel, traced both ways.

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import PhysicalQudit

qpu = pulse.quantum_system(
    name="one",
    qudits={0: PhysicalQudit(0, 5.0e9, 0.0, 0.0, anharmonicity_hz=-2.0e8)},
    clock_ghz=2.0,
)


@pulse.kernel
def rounds(q):
    d = get_drive_line(q)
    for _ in range(3):
        drive(d, square(40, 0.3))
        wait(d, 8)


for threshold in (0, 10**6):
    print(f"// unroll_threshold={threshold}")
    compiled = pulse.compile(rounds, quantum_system=qpu, unroll_threshold=threshold)
    print(compiled.lower(qpu.qudits[0]).mlir())

# CHECK-LABEL: // unroll_threshold=0
# CHECK:       module @rounds
# CHECK:       scf.for
# CHECK:       = pulse.drive{{ }}
# CHECK-NOT:   = pulse.drive{{ }}
# CHECK:       scf.yield

# CHECK-LABEL: // unroll_threshold=1000000
# CHECK-NOT:   scf.for
# CHECK:       pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
# CHECK:       pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 48 : i64}>
# CHECK:       pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 96 : i64}>
# CHECK-NOT:   = pulse.drive{{ }}
