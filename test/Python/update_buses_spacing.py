# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Update buses that space the tone updates of their lines: the modules of
# spaced programs. The kernels are those of the pytest. Replaces, from
# tests/test_update_buses.py:
#   test_updates_in_the_two_arms_of_a_branch_need_no_spacing
#   test_three_updates_at_one_cycle_are_spaced_under_every_schedule

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.test_update_buses import POLICIES, _spaced, _under, in_arms, three_turned  # noqa: E402


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# Updates in the two arms of a branch need no spacing: no op is numbered.
case("in_arms", _spaced(in_arms).mlir())

# CHECK-LABEL: // CASE: in_arms{{$}}
# CHECK-NOT:   pulse.op_id

# Three updates at one cycle, spaced under every schedule: the module holds
# the kernel's three waits and no wait the spacing added.
for policy in POLICIES:
    text = _under(three_turned, policy).mlir()
    case(f"three_{policy}_waits", text)
    case(f"three_{policy}_not", text)

# CHECK-LABEL:   // CASE: three_asap_waits{{$}}
# CHECK-COUNT-3: pulse.wait{{ }}
# CHECK-NOT:     pulse.wait{{ }}
# CHECK-LABEL:   // CASE: three_asap_not{{$}}
# CHECK-NOT:     spacing_wait
# CHECK-LABEL:   // CASE: three_alap_waits{{$}}
# CHECK-COUNT-3: pulse.wait{{ }}
# CHECK-NOT:     pulse.wait{{ }}
# CHECK-LABEL:   // CASE: three_alap_not{{$}}
# CHECK-NOT:     spacing_wait
# CHECK-LABEL:   // CASE: three_rcp_waits{{$}}
# CHECK-COUNT-3: pulse.wait{{ }}
# CHECK-NOT:     pulse.wait{{ }}
# CHECK-LABEL:   // CASE: three_rcp_not{{$}}
# CHECK-NOT:     spacing_wait
# CHECK-LABEL:   // CASE: three_alap_rcp_waits{{$}}
# CHECK-COUNT-3: pulse.wait{{ }}
# CHECK-NOT:     pulse.wait{{ }}
# CHECK-LABEL:   // CASE: three_alap_rcp_not{{$}}
# CHECK-NOT:     spacing_wait
