# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# A shot that calls a system's calibration definitions by name (the modules
# of tests/test_calibration_definitions.py): the callees the native step
# makes of them, and the copies a schedule makes for lane limits and line
# grids. Where a test pulled names out of the module with a regex, the
# script prints what that regex finds. Replaces, from that file, the module
# checks of:
#   test_a_call_by_name_runs_the_callee_of_its_definition_once
#   test_calls_of_one_definition_on_other_qudits_share_its_callee
#   test_a_callee_over_the_lane_limits_runs_its_copy_named_after_it
#   test_a_callee_off_its_lines_grids_runs_its_copy_named_after_it

import os
import re
import sys
from pathlib import Path

from cudaq_pulse._native import _cudaq_pulse_native as native
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import ladder_target  # noqa: E402
from tests.test_calibration_definitions import (  # noqa: E402
    _GRIDS,
    CX_CALL,
    DEFINITIONS,
    LATE,
    SHOT,
)

# As the suite does, the process quantum system is the ladder of 8192 qudits.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# A call by name runs the callee of its definition: x, cx and mz each get
# one, x's digest is the one the lit test of the step states, and both
# calls of x run it.
resolved = native.resolve_definitions(SHOT.encode(), DEFINITIONS).decode()
callees = sorted(re.findall(r"func\.func private @(\w+)\.([0-9a-f]{8})\(", resolved))
case("by_name_callees", repr([name for name, _ in callees]))
case("by_name_x", repr(callees[2]))
case("by_name_not", resolved)
case("by_name_calls", resolved)

# CHECK-LABEL: // CASE: by_name_callees{{$}}
# CHECK-NEXT:  {{^}}['cx', 'mz', 'x']{{$}}
# CHECK-LABEL: // CASE: by_name_x{{$}}
# CHECK-NEXT:  {{^}}('x', '1d093cdc'){{$}}
# CHECK-LABEL: // CASE: by_name_not{{$}}
# CHECK-NOT:   pulse.call @x(
# CHECK-LABEL: // CASE: by_name_calls{{$}}
# CHECK-COUNT-2: pulse.call @x.1d093cdc(
# CHECK-NOT:   pulse.call @x.1d093cdc(

# Calls of one definition on other qudits share its callee.
text = SHOT.replace(
    CX_CALL,
    "%p1, %p2 = pulse.call @x(%a, %x1, %y1) : (f64, !d, !t) -> (!d, !t)\n"
    "      %e1, %f1, %e2, %f2 = pulse.call @cx(%b, %e0, %f0, %p1, %p2)",
)
resolved = native.resolve_definitions(text.encode(), DEFINITIONS).decode()
case("shared_callee", resolved)
case("shared_calls", resolved)

# CHECK-LABEL: // CASE: shared_callee{{$}}
# CHECK:       func.func private @x.
# CHECK-NOT:   func.func private @x.
# CHECK-LABEL: // CASE: shared_calls{{$}}
# CHECK-COUNT-3: pulse.call @x.1d093cdc(
# CHECK-NOT:   pulse.call @x.1d093cdc(

# A callee over the lane limits runs its copy named after it: CX is the one
# callee of cx, and the copy the schedule makes of it is the one called.
resolved = native.resolve_definitions(SHOT.encode(), DEFINITIONS).decode()
module = native.MLIRPipeline().parse_to_module(resolved)
module.schedule("rcp", max_drives=1, max_readouts=1)
module.run_passes(["pulse-verify"])
case("lane_limits_callee", resolved)
case("lane_limits_copies", repr(sorted(module.scheduled_definitions())))
printed = module.print()
case("lane_limits_copy_called", printed)
case("lane_limits_not", printed)

# CHECK-LABEL: // CASE: lane_limits_callee{{$}}
# CHECK:       func.func private @[[CX:cx\.[0-9a-f]{8}]](
# CHECK-NOT:   {{func\.func private @cx\.[0-9a-f]{8}\(}}
# CHECK-LABEL: // CASE: lane_limits_copies{{$}}
# CHECK-NEXT:  {{^}}['[[CX]].limit1.1']{{$}}
# CHECK-LABEL: // CASE: lane_limits_copy_called{{$}}
# CHECK:       pulse.call @[[CX]].limit1.1(
# CHECK-LABEL: // CASE: lane_limits_not{{$}}
# CHECK-NOT:   pulse.call @[[CX]](

# A callee off its lines' grids runs its copy named after it (the callee,
# then the grids, then the limits), under each policy and limits of the test.
text = SHOT.replace("module attributes {", "module attributes {" + _GRIDS + ", ")
text = text.replace(", %q0: !pulse.qudit, %q1: !pulse.qudit)", ")")
text = text.replace(
    "    %c0 = arith.constant 0 : index\n",
    "    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit\n"
    "    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit\n"
    "    %c0 = arith.constant 0 : index\n",
    1,
)
text = text.replace(
    "      %e0, %f0 = pulse.call @x(%a, %x0, %y0)",
    "      %l0, %l1 = pulse.call @late(%a, %x0, %y0) : (f64, !d, !t) -> (!d, !t)\n"
    "      %e0, %f0 = pulse.call @x(%a, %l0, %l1)",
)
for policy, limits in (("asap", {}), ("rcp", {"max_drives": 1, "max_readouts": 1})):
    resolved = native.resolve_definitions(text.encode(), dict(DEFINITIONS, late=LATE)).decode()
    module = native.MLIRPipeline().parse_to_module(resolved)
    module.schedule(policy, **limits)
    module.run_passes(["pulse-verify"])
    printed = module.print()
    if policy == "asap":
        case("grids_asap_late", printed)
    else:
        case("grids_rcp_cx", printed)
        case("grids_rcp_late", printed)
    case(f"grids_{policy}_not", printed)

# CHECK-LABEL: // CASE: grids_asap_late{{$}}
# CHECK:       pulse.call @late.5c90b2c8.grid4(
# CHECK-LABEL: // CASE: grids_asap_not{{$}}
# CHECK-NOT:   pulse.call @late.5c90b2c8(
# CHECK-LABEL: // CASE: grids_rcp_cx{{$}}
# CHECK:       pulse.call @cx.2fddadb8.grid4.3.limit1.1(
# CHECK-LABEL: // CASE: grids_rcp_late{{$}}
# CHECK:       pulse.call @late.5c90b2c8.grid4.limit1.1(
# CHECK-LABEL: // CASE: grids_rcp_not{{$}}
# CHECK-NOT:   pulse.call @cx.2fddadb8(
# CHECK-NOT:   pulse.call @late.5c90b2c8(
