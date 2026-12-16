# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# A pi pulse then an idle, lowered as for a GPU run (no GPU needed to lower
# it): the module holds the wait. Replaces, from
# tests/runtime/test_idle_evolution_gpu.py:
#   test_idle_evolution_mlir_structure

import math
import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q, ladder_target  # noqa: E402
from tests.runtime._lowering import pulse_mlir  # noqa: E402

# As the suite does, the process quantum system is the ladder of 8192 qudits.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")


@pulse.kernel
def kernel(q0):
    d0 = get_drive_line(q0)
    drive(d0, square(40, math.pi / 20.0))
    wait(d0, 1000)


print("// CASE: idle")
print(pulse_mlir((kernel, Q[0]), clock_ghz=2.0, qudit_freq_hz={0: 5.0e9}))

# CHECK-LABEL: // CASE: idle{{$}}
# CHECK:       pulse.wait
