# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Rolled loops on systems of two controllers: the module of a loop kept for
# a controller without loop, and of a loop that branches on an answer. The
# kernels and systems are those of the pytest. Replaces, from
# tests/test_system.py:
#   test_a_controller_without_loop_gets_its_loops_unrolled_for_it_only
#   test_a_rolled_loop_on_two_controllers_that_branches_on_an_answer_schedules_as_unrolled

import sys
from pathlib import Path

import cudaq_pulse as pulse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.test_system import (  # noqa: E402
    _controller_events,
    _qpu,
    _two_box_qpu,
    _two_boxes,
    answered_before_a_loop,
    answered_in_each_iteration,
    two_loops,
)


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# The kernel lowered by itself on a system whose first controller has no
# loop keeps its loops.
no_loop = [c for c in pulse.Capability if c != "loop"]
_, b = _two_boxes(max_pulses=4)
roomy = _qpu(pulse.Controller(drive_lines=[0, 1], supports=no_loop), b)
case("roomy", two_loops.lower(roomy.qudits[0], roomy.qudits[2]).mlir())

# CHECK-LABEL: // CASE: roomy{{$}}
# CHECK:       scf.for

# A rolled loop on two controllers that branches on an answer stays one loop.
qpu = _two_box_qpu()
for kernel in (answered_before_a_loop, answered_in_each_iteration):
    for schedule in ("asap", "alap", "rcp", "alap_rcp"):
        rolled, _ = _controller_events(kernel, qpu, schedule)
        case(f"{kernel.__name__}_{schedule}", rolled._concrete().print())

# CHECK-LABEL:   // CASE: answered_before_a_loop_asap{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL:   // CASE: answered_before_a_loop_alap{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL:   // CASE: answered_before_a_loop_rcp{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL:   // CASE: answered_before_a_loop_alap_rcp{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL:   // CASE: answered_in_each_iteration_asap{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL:   // CASE: answered_in_each_iteration_alap{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL:   // CASE: answered_in_each_iteration_rcp{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
# CHECK-LABEL:   // CASE: answered_in_each_iteration_alap_rcp{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-NOT:     scf.for
