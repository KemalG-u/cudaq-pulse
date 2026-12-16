# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# A resonant square drive, lowered as a GPU run lowers it (no GPU needed to
# lower). Replaces, from tests/runtime/test_physics_validation_gpu.py:
#   test_physics_validation_mlir_structure

import math
import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q, ladder_target  # noqa: E402
from tests.runtime._lowering import pulse_mlir  # noqa: E402

# As tests/conftest.py does.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


@pulse.kernel
def rabi(q0):
    d0 = get_drive_line(q0)
    drive(d0, square(40, math.pi / 20.0))


case("rabi", pulse_mlir((rabi, Q[0]), clock_ghz=2.0, qudit_freq_hz={0: 5.0e9}))
# CHECK-LABEL: // CASE: rabi{{$}}
# CHECK:       pulse.square
