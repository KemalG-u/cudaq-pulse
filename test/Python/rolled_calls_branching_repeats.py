# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Rolled loops of 1100 rounds branching on answers of classical calls, the
# kernels of tests/test_controller_rolled_calls.py, under each policy: a
# loop kept rolled (an scf.for in the module) is walked with repeats, at
# most 16 iterations in each of the loop's. A case prints its module only
# when the walk has no repeat, and then the module holds no scf.for.
# Replaces, from that file, the `"scf.for" in lowered.mlir("pulse")` of:
#   test_a_rolled_loop_branching_on_answers_has_every_iteration_s_events

import os
import sys
from pathlib import Path

from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import ladder_target  # noqa: E402

# As tests/conftest.py does, before the tests' modules are imported.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")

from tests.test_controller_rolled_calls import _branches, _lowered, _summarizing  # noqa: E402

for name in _branches(1):
    for schedule in ("asap", "alap", "rcp", "alap_rcp"):
        lowered = _lowered(_branches(1100)[name], schedule)
        _, repeats = _summarizing(lowered)
        print(f"// CASE: {name}_{schedule}")
        if not repeats:
            print(lowered.mlir("pulse"))

# CHECK-LABEL: // CASE: branched_asap{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: branched_alap{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: branched_rcp{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: branched_alap_rcp{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: either_asap{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: either_alap{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: either_rcp{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: either_alap_rcp{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: overlapped_asap{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: overlapped_alap{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: overlapped_rcp{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: overlapped_alap_rcp{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: three_asap{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: three_alap{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: three_rcp{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: three_alap_rcp{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: timed_value_asap{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: timed_value_alap{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: timed_value_rcp{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: timed_value_alap_rcp{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: timed_apart_asap{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: timed_apart_alap{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: timed_apart_rcp{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: timed_apart_alap_rcp{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: nested_timed_asap{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: nested_timed_alap{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: nested_timed_rcp{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: nested_timed_alap_rcp{{$}}
# CHECK-NOT:   scf.for
