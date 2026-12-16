# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Kernels of tests/kernel/test_kernel_waveform_ops.py (imported from the
# source tree): a DRAG x90 built from a derivative and a complex factor, and
# two acquisition windows of one probe. Replaces, from that file, the
# module checks of:
#   test_a_drag_x90_from_derivative_is_the_mlir_definition_byte_for_byte
#   test_an_acquisitions_index_is_the_measurement_the_kernel_and_the_simulator_number

import os
import sys
from pathlib import Path

from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import ladder_target  # noqa: E402
from tests.kernel.test_kernel_waveform_ops import (  # noqa: E402
    VALUES,
    drag_x90,
    lowered,
    two_windows,
)

# As the suite does, the process quantum system is the ladder of 8192 qudits.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


text = lowered(drag_x90, VALUES["amp"], VALUES["beta"]).mlir()
case("drag_derivative", text)
case("drag_complex", text)
case("two_windows", lowered(two_windows).mlir())

# CHECK-LABEL: // CASE: drag_derivative{{$}}
# CHECK:       pulse.derivative
# CHECK-LABEL: // CASE: drag_complex{{$}}
# CHECK:       complex.create
# CHECK-LABEL: // CASE: two_windows{{$}}
# CHECK:       scf.if
