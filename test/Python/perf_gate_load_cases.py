# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# The programs the perf gate's load cases measure: shots of calls of the
# database's gates, written out once loaded, and a kept loop. Replaces the
# IR checks of, from tests/test_perf_gate.py:
#   test_the_load_and_rebind_cases_measure_the_programs_they_say

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.test_perf_gate import _cases  # noqa: E402


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


cases = _cases()
by_name = {each.name: each for each in cases.CASES}
case("shot_4_4", cases._shot(4, 4))
case("load_calls_asap", by_name["load_calls_asap"].setup()(0).mlir())
case("shot_4_16", cases._shot(4, 16))
case("load_calls_delayed", by_name["load_calls_delayed"].setup()(0).mlir())
text = by_name["load_kept_loop"].setup()(0).mlir()
case("load_kept_loop_loops", text)
case("load_kept_loop_ifs", text)

# CHECK-LABEL: // CASE: shot_4_4{{$}}
# CHECK-COUNT-32: pulse.call @
# CHECK-NOT:   pulse.call @

# CHECK-LABEL: // CASE: load_calls_asap{{$}}
# CHECK-NOT:   pulse.call

# CHECK-LABEL: // CASE: shot_4_16{{$}}
# CHECK-COUNT-116: pulse.call @
# CHECK-NOT:   pulse.call @

# CHECK-LABEL: // CASE: load_calls_delayed{{$}}
# CHECK-NOT:   pulse.call

# CHECK-LABEL: // CASE: load_kept_loop_loops{{$}}
# CHECK:       scf.for
# CHECK-NOT:   scf.for

# CHECK-LABEL: // CASE: load_kept_loop_ifs{{$}}
# CHECK:       scf.if
# CHECK-NOT:   scf.if
