# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Long loops on two lanes after a wait whose length is an answer: kept as a
# loop at unroll_threshold=0, written out at 10**6. Replaces the IR checks
# of, from tests/test_sliding_limits.py:
#   test_a_long_loop_on_two_lanes_is_counted_as_the_loop_written_out
#   test_a_long_loop_within_two_lanes_keeps_its_alap_schedule

import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse import Controller, ControlSystem, compiler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q  # noqa: E402
from tests.test_sliding_limits import (  # noqa: E402
    _a_line_plays_five_in_a_row,
    _synced_after_each_wait,
    _two_lines_wait_together,
)


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


def lowered(kernel, schedule):
    lanes = ControlSystem(controllers=[Controller()], max_concurrent_drives=2)
    for name, threshold in (("rolled", 0), ("written_out", 10**6)):
        low = pulse.compile(
            kernel,
            schedule=schedule,
            unroll_threshold=threshold,
            passes=(),
            control_system=lanes,
        ).lower(Q[0], Q[1], Q[2])
        yield name, low.mlir()


# test_a_long_loop_on_two_lanes_is_counted_as_the_loop_written_out, with
# asap and alap keeping the schedule they place, as its fixture sets.
compiler._PLACED_BY_LIMITS = {}
for kernel, label in ((_two_lines_wait_together, "two"), (_a_line_plays_five_in_a_row, "five")):
    for schedule in ("rcp", "alap_rcp"):
        for name, text in lowered(kernel, schedule):
            case(f"lanes_{label}_{schedule}_{name}", text)

# test_a_long_loop_within_two_lanes_keeps_its_alap_schedule
compiler._PLACED_BY_LIMITS = {"asap": "rcp", "alap": "alap_rcp"}
for name, text in lowered(_synced_after_each_wait, "alap"):
    case(f"alap_{name}", text)

# CHECK-LABEL: // CASE: lanes_two_rcp_rolled{{$}}
# CHECK:       scf.for

# CHECK-LABEL: // CASE: lanes_two_rcp_written_out{{$}}
# CHECK-NOT:   scf.for

# CHECK-LABEL: // CASE: lanes_two_alap_rcp_rolled{{$}}
# CHECK:       scf.for

# CHECK-LABEL: // CASE: lanes_two_alap_rcp_written_out{{$}}
# CHECK-NOT:   scf.for

# CHECK-LABEL: // CASE: lanes_five_rcp_rolled{{$}}
# CHECK:       scf.for

# CHECK-LABEL: // CASE: lanes_five_rcp_written_out{{$}}
# CHECK-NOT:   scf.for

# CHECK-LABEL: // CASE: lanes_five_alap_rcp_rolled{{$}}
# CHECK:       scf.for

# CHECK-LABEL: // CASE: lanes_five_alap_rcp_written_out{{$}}
# CHECK-NOT:   scf.for

# CHECK-LABEL: // CASE: alap_rolled{{$}}
# CHECK:       scf.for

# CHECK-LABEL: // CASE: alap_written_out{{$}}
# CHECK-NOT:   scf.for
