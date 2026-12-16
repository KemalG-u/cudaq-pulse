# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Rabi, Bell and GHZ kernels as a GPU run lowers them (no GPU needed to
# lower). Replaces the IR checks of:
#   tests/runtime/test_quantum_algorithms_gpu.py::test_bell_schedule_mlir_structure
#   tests/runtime/test_quantum_algorithms_gpu.py::test_ghz_schedule_mlir_structure
#   tests/runtime/test_rabi_gpu.py::test_rabi_mlir_structure
#   tests/runtime/test_bell_gpu.py::test_bell_mlir_structure

import math
import sys
from pathlib import Path

import cudaq_pulse as pulse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q  # noqa: E402
from tests.runtime._lowering import pulse_mlir  # noqa: E402


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# test_bell_schedule_mlir_structure
@pulse.kernel
def bell(q0, q1):
    d0 = get_drive_line(q0)
    d1 = get_drive_line(q1)
    shift_phase(d0.tone, math.pi / 2)
    drive(d0, drag(40, 0.25, 10.0, 0.5))
    shift_phase(d0.tone, math.pi / 2)
    sync(d0, d1)
    drive(d0, gaussian(160, 0.05, 40.0), tone=d1.tone)  # cross-resonance
    sync(d0, d1)


mlir = pulse_mlir((bell, Q[0], Q[1]), clock_ghz=2.0, qudit_freq_hz={0: 5.0e9, 1: 5.1e9})
case("bell_schedule_allocs", mlir)
case("bell_schedule_sync", mlir)


# test_ghz_schedule_mlir_structure
@pulse.kernel
def ghz(q0, q1, q2):
    d0 = get_drive_line(q0)
    d1 = get_drive_line(q1)
    d2 = get_drive_line(q2)
    drive(d0, square(40, math.pi / 40.0))
    sync(d0, d1, d2)
    drive(d0, gaussian(160, 0.05, 40.0), tone=d1.tone)
    drive(d1, gaussian(160, 0.05, 40.0), tone=d2.tone)
    sync(d0, d1, d2)


mlir = pulse_mlir(
    (ghz, Q[0], Q[1], Q[2]), clock_ghz=2.0, qudit_freq_hz={0: 5.0e9, 1: 5.1e9, 2: 5.2e9}
)
case("ghz_allocs", mlir)


# test_rabi_mlir_structure
@pulse.kernel
def rabi(q0):
    d0 = get_drive_line(q0)
    wf = gaussian(100, 0.1, 25.0)
    drive(d0, wf)


mlir = pulse_mlir((rabi, Q[0]), clock_ghz=2.0, qudit_freq_hz={0: 5.0e9})
for name in ("alloc", "drive_line", "gaussian", "waveform"):
    case(f"rabi_{name}", mlir)


# test_bell_mlir_structure
@pulse.kernel
def bell_cr(q0, q1):
    d0 = get_drive_line(q0)
    d1 = get_drive_line(q1)
    # pi/2 X on q0
    x90 = gaussian(40, 0.25, 10.0)
    drive(d0, x90)
    sync(d0, d1)
    # CR drive on q0 at q1's frequency (simplified)
    cr = square(160, 0.05)
    drive(d0, cr)
    sync(d0, d1)
    # pi/2 X on q1
    drive(d1, x90)


mlir = pulse_mlir((bell_cr, Q[0], Q[1]), clock_ghz=2.0, qudit_freq_hz={0: 5.0e9, 1: 5.1e9})
for name in ("allocs", "drive_lines", "sync", "square", "gaussian"):
    case(f"bell_cr_{name}", mlir)

# CHECK-LABEL: // CASE: bell_schedule_allocs{{$}}
# CHECK-COUNT-2: pulse.qudit_alloc
# CHECK-NOT:   pulse.qudit_alloc

# CHECK-LABEL: // CASE: bell_schedule_sync{{$}}
# CHECK:       pulse.sync

# CHECK-LABEL: // CASE: ghz_allocs{{$}}
# CHECK-COUNT-3: pulse.qudit_alloc
# CHECK-NOT:   pulse.qudit_alloc

# CHECK-LABEL: // CASE: rabi_alloc{{$}}
# CHECK:       pulse.qudit_alloc

# CHECK-LABEL: // CASE: rabi_drive_line{{$}}
# CHECK:       pulse.get_drive_line

# CHECK-LABEL: // CASE: rabi_gaussian{{$}}
# CHECK:       pulse.gaussian

# CHECK-LABEL: // CASE: rabi_waveform{{$}}
# CHECK:       !pulse.waveform

# CHECK-LABEL: // CASE: bell_cr_allocs{{$}}
# CHECK-COUNT-2: pulse.qudit_alloc
# CHECK-NOT:   pulse.qudit_alloc

# CHECK-LABEL: // CASE: bell_cr_drive_lines{{$}}
# CHECK-COUNT-2: pulse.get_drive_line
# CHECK-NOT:   pulse.get_drive_line

# CHECK-LABEL: // CASE: bell_cr_sync{{$}}
# CHECK:       pulse.sync

# CHECK-LABEL: // CASE: bell_cr_square{{$}}
# CHECK:       pulse.square

# CHECK-LABEL: // CASE: bell_cr_gaussian{{$}}
# CHECK:       pulse.gaussian
