# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# The kernel in_turn compiled with its loop kept for a controller that does
# not run loops, under each policy: the loop stays a loop in the program.
# Replaces, from tests/test_load_instructions.py:
#   test_a_controller_that_does_not_run_loops_holds_every_round

import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse import Capability, Controller, ControlSystem

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q  # noqa: E402
from tests.test_load_program_length import in_turn  # noqa: E402
from tests.test_load_schedule import POLICIES  # noqa: E402

# Every capability but running loops.
_NO_LOOPS = [c for c in Capability if c is not Capability.LOOP]

for policy in POLICIES:
    machine = ControlSystem(controllers=[Controller(supports=_NO_LOOPS, max_instructions=None)])
    lowered = pulse.compile(in_turn, control_system=machine, schedule=policy, unroll_threshold=0)
    print(f"// CASE: {policy}")
    print(lowered.lower(*Q[:2]).mlir())
# CHECK-LABEL: // CASE: asap{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: alap{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: rcp{{$}}
# CHECK:       scf.for
# CHECK-LABEL: // CASE: alap_rcp{{$}}
# CHECK:       scf.for
