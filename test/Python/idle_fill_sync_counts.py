# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# A fill that ends in a sync of the qudit's two lines, where the kernel
# syncs them again soon after (tests/test_idle_measuring_fills.py), under
# each policy: the filled module has the kernel's syncs and the fill's two.
# Each case prints the count of pulse.sync in the plain and in the filled
# module, compared with a FileCheck variable. Replaces, from that file, the
# sync count of:
#   test_a_fill_that_ends_in_a_sync_leaves_the_kernels_syncs_of_its_lines_ops

import os
import sys
from pathlib import Path

from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q, ladder_target  # noqa: E402

# As tests/conftest.py does, before the tests' modules are imported.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")

from tests.test_idle_measuring_fills import (  # noqa: E402
    _POLICIES,
    _added,
    _plain,
    measure,
    same_sync_after,
    to_the_cycle,
)

for fill in (measure, to_the_cycle):
    for schedule in _POLICIES:
        plain = _plain(same_sync_after, Q[0], Q[1], schedule=schedule)
        program, _ = _added(
            same_sync_after, Q[0], Q[1], fill=fill, schedule=schedule, align="end", qudits=[Q[0]]
        )
        print(f"// CASE: {fill.__name__}_{schedule}")
        print(f"plain syncs: {plain.mlir().count('pulse.sync')}")
        print(f"filled syncs: {program.mlir().count('pulse.sync')}")

# CHECK-LABEL: // CASE: measure_asap{{$}}
# CHECK-NEXT:  {{^}}plain syncs: [[#%d,SYNCS:]]{{$}}
# CHECK-NEXT:  {{^}}filled syncs: [[#SYNCS+2]]{{$}}
# CHECK-LABEL: // CASE: measure_alap{{$}}
# CHECK-NEXT:  {{^}}plain syncs: [[#%d,SYNCS:]]{{$}}
# CHECK-NEXT:  {{^}}filled syncs: [[#SYNCS+2]]{{$}}
# CHECK-LABEL: // CASE: measure_rcp{{$}}
# CHECK-NEXT:  {{^}}plain syncs: [[#%d,SYNCS:]]{{$}}
# CHECK-NEXT:  {{^}}filled syncs: [[#SYNCS+2]]{{$}}
# CHECK-LABEL: // CASE: measure_alap_rcp{{$}}
# CHECK-NEXT:  {{^}}plain syncs: [[#%d,SYNCS:]]{{$}}
# CHECK-NEXT:  {{^}}filled syncs: [[#SYNCS+2]]{{$}}
# CHECK-LABEL: // CASE: to_the_cycle_asap{{$}}
# CHECK-NEXT:  {{^}}plain syncs: [[#%d,SYNCS:]]{{$}}
# CHECK-NEXT:  {{^}}filled syncs: [[#SYNCS+2]]{{$}}
# CHECK-LABEL: // CASE: to_the_cycle_alap{{$}}
# CHECK-NEXT:  {{^}}plain syncs: [[#%d,SYNCS:]]{{$}}
# CHECK-NEXT:  {{^}}filled syncs: [[#SYNCS+2]]{{$}}
# CHECK-LABEL: // CASE: to_the_cycle_rcp{{$}}
# CHECK-NEXT:  {{^}}plain syncs: [[#%d,SYNCS:]]{{$}}
# CHECK-NEXT:  {{^}}filled syncs: [[#SYNCS+2]]{{$}}
# CHECK-LABEL: // CASE: to_the_cycle_alap_rcp{{$}}
# CHECK-NEXT:  {{^}}plain syncs: [[#%d,SYNCS:]]{{$}}
# CHECK-NEXT:  {{^}}filled syncs: [[#SYNCS+2]]{{$}}
