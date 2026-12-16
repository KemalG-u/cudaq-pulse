# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck %s

# A kernel traced by the frontend and scheduled: one drive line, one square
# pulse that starts at cycle 0 and lasts its 40 cycles.

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import PhysicalQudit

qpu = pulse.quantum_system(
    name="one",
    qudits={0: PhysicalQudit(0, 5.0e9, 0.0, 0.0, anharmonicity_hz=-2.0e8)},
    clock_ghz=2.0,
)


@pulse.kernel
def one_drive(q):
    d = get_drive_line(q)
    drive(d, square(40, 0.3))


print(pulse.compile(one_drive, quantum_system=qpu).lower(qpu.qudits[0]).mlir())

# CHECK-LABEL: module @one_drive
# CHECK:       func.func @main()
# CHECK:       pulse.get_drive_line
# CHECK:       pulse.square
# CHECK:       pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
# CHECK-NOT:   = pulse.drive{{ }}
# CHECK:       return
