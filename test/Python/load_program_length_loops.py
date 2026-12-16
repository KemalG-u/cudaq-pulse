# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# The kernels of tests/test_load_program_length.py (imported from the source
# tree) whose drives are calls the schedule places, as the module of their
# qudits: the kernel written with a loop keeps an scf.for, the one written
# out holds none, under each policy and machine of the test. Replaces, from
# that file, the module checks of:
#   test_calls_the_schedule_places_are_held_to_the_longest_program_as_their_drives

import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q, ladder_target  # noqa: E402
from tests.test_load_program_length import _one, gates, gates_unrolled  # noqa: E402
from tests.test_load_schedule import POLICIES, module_of  # noqa: E402

# As the suite does, the process quantum system is the ladder of 8192 qudits.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# The module is the same on either machine (the kernel compiles for _one);
# the test runs it for each.
for unrolled in (True, False):
    for machine in ("undelayed", "delayed"):
        for policy in POLICIES:
            kernel = gates_unrolled if unrolled else gates
            lowered = pulse.compile(kernel, control_system=_one(), schedule=policy)
            text, _ = module_of(lowered.lower(*Q[:2]), None)
            form = "unrolled" if unrolled else "kept_loop"
            case(f"{form}_{machine}_{policy}", text)

# CHECK-LABEL: // CASE: unrolled_undelayed_asap{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: unrolled_undelayed_alap{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: unrolled_undelayed_rcp{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: unrolled_undelayed_alap_rcp{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: unrolled_delayed_asap{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: unrolled_delayed_alap{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: unrolled_delayed_rcp{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: unrolled_delayed_alap_rcp{{$}}
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: kept_loop_undelayed_asap{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: kept_loop_undelayed_alap{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: kept_loop_undelayed_rcp{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: kept_loop_undelayed_alap_rcp{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: kept_loop_delayed_asap{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: kept_loop_delayed_alap{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: kept_loop_delayed_rcp{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: kept_loop_delayed_alap_rcp{{$}}
# CHECK:       scf.for
