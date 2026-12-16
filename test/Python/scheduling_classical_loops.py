# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Classical calls scheduled with the frontend: a request on a line that
# waits on its own, and loops kept or written out around calls. The kernels
# are those of the pytest. Replaces, from tests/classical/test_scheduling.py:
#   test_requests_of_lines_that_wait_on_their_own_keep_an_order_of_their_own
#   test_a_loop_kept_as_a_loop_has_the_segments_of_its_iterations_written_out

import sys
from pathlib import Path

import cudaq_pulse as pulse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q  # noqa: E402
from tests.classical.test_scheduling import _looped, requests_of_two_timelines  # noqa: E402


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# A line that waits a run-time length keeps an order of its own.
low = pulse.compile(requests_of_two_timelines, schedule="alap", passes=()).lower(Q[0], Q[1], Q[2])
case("two_timelines", low.mlir())

# CHECK-LABEL: // CASE: two_timelines{{$}}
# CHECK:       classical.timeline

# Loops around calls, kept (threshold 0) or written out: under asap at least
# the loops written, under alap at least one, and none written out.
SHAPES = [("none", 1), ("outside", 1), ("inside", 1), ("nested", 2), ("inner", 2), ("variable", 1)]
for shape, _ in SHAPES:
    for schedule in ("asap", "alap"):
        rolled, unrolled = (
            pulse.compile(_looped(shape, 5), schedule=schedule, unroll_threshold=threshold).lower(
                Q[0], Q[1]
            )
            for threshold in (0, 10**6)
        )
        case(f"looped_{shape}_{schedule}_rolled", rolled.mlir())
        case(f"looped_{shape}_{schedule}_unrolled", unrolled.mlir())

# CHECK-LABEL:   // CASE: looped_none_asap_rolled{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-LABEL:   // CASE: looped_none_asap_unrolled{{$}}
# CHECK-NOT:     scf.for
# CHECK-LABEL:   // CASE: looped_none_alap_rolled{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-LABEL:   // CASE: looped_none_alap_unrolled{{$}}
# CHECK-NOT:     scf.for
# CHECK-LABEL:   // CASE: looped_outside_asap_rolled{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-LABEL:   // CASE: looped_outside_asap_unrolled{{$}}
# CHECK-NOT:     scf.for
# CHECK-LABEL:   // CASE: looped_outside_alap_rolled{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-LABEL:   // CASE: looped_outside_alap_unrolled{{$}}
# CHECK-NOT:     scf.for
# CHECK-LABEL:   // CASE: looped_inside_asap_rolled{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-LABEL:   // CASE: looped_inside_asap_unrolled{{$}}
# CHECK-NOT:     scf.for
# CHECK-LABEL:   // CASE: looped_inside_alap_rolled{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-LABEL:   // CASE: looped_inside_alap_unrolled{{$}}
# CHECK-NOT:     scf.for
# CHECK-LABEL:   // CASE: looped_nested_asap_rolled{{$}}
# CHECK-COUNT-2: scf.for
# CHECK-LABEL:   // CASE: looped_nested_asap_unrolled{{$}}
# CHECK-NOT:     scf.for
# CHECK-LABEL:   // CASE: looped_nested_alap_rolled{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-LABEL:   // CASE: looped_nested_alap_unrolled{{$}}
# CHECK-NOT:     scf.for
# CHECK-LABEL:   // CASE: looped_inner_asap_rolled{{$}}
# CHECK-COUNT-2: scf.for
# CHECK-LABEL:   // CASE: looped_inner_asap_unrolled{{$}}
# CHECK-NOT:     scf.for
# CHECK-LABEL:   // CASE: looped_inner_alap_rolled{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-LABEL:   // CASE: looped_inner_alap_unrolled{{$}}
# CHECK-NOT:     scf.for
# CHECK-LABEL:   // CASE: looped_variable_asap_rolled{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-LABEL:   // CASE: looped_variable_asap_unrolled{{$}}
# CHECK-NOT:     scf.for
# CHECK-LABEL:   // CASE: looped_variable_alap_rolled{{$}}
# CHECK-COUNT-1: scf.for
# CHECK-LABEL:   // CASE: looped_variable_alap_unrolled{{$}}
# CHECK-NOT:     scf.for
