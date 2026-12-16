# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# The loop shapes of tests/test_rcp_rolled_loops.py (imported from the
# source tree), 300 iterations, under rcp and alap_rcp: rolled, the module
# keeps an scf.for; unrolled, none. Replaces, from that file, the module
# checks of:
#   test_a_rolled_loop_is_scheduled_as_the_loop_unrolled

import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q, ladder_target  # noqa: E402
from tests.test_rcp_rolled_loops import _kernels  # noqa: E402

# As the suite does, the process quantum system is the ladder of 8192 qudits.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


kernels = _kernels(300)
for shape in ("in_an_arm", "branch_loop", "long_in_middle", "in_a_loop", "arm_long"):
    for schedule in ("rcp", "alap_rcp"):
        handles = Q[: kernels["QUDITS"][shape]]
        for name, threshold in (("rolled", 0), ("unrolled", 10**6)):
            compiled = pulse.compile(kernels[shape], schedule=schedule, unroll_threshold=threshold)
            case(f"{shape}_{schedule}_{name}", compiled.lower(*handles).mlir())

# CHECK-LABEL: // CASE: in_an_arm_rcp_rolled{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: in_an_arm_rcp_unrolled{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: in_an_arm_alap_rcp_rolled{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: in_an_arm_alap_rcp_unrolled{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: branch_loop_rcp_rolled{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: branch_loop_rcp_unrolled{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: branch_loop_alap_rcp_rolled{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: branch_loop_alap_rcp_unrolled{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: long_in_middle_rcp_rolled{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: long_in_middle_rcp_unrolled{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: long_in_middle_alap_rcp_rolled{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: long_in_middle_alap_rcp_unrolled{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: in_a_loop_rcp_rolled{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: in_a_loop_rcp_unrolled{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: in_a_loop_alap_rcp_rolled{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: in_a_loop_alap_rcp_unrolled{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: arm_long_rcp_rolled{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: arm_long_rcp_unrolled{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: arm_long_alap_rcp_rolled{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: arm_long_alap_rcp_unrolled{{$}}
# CHECK-NOT:   scf.for
