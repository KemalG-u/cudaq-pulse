# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# A drive line delayed 1.5 ns, 3 cycles of the 2 GHz clock: the module
# names the line with its delay. The kernel and system are those of the
# pytest. Replaces, from tests/test_line_delays.py:
#   test_whole_cycles_of_a_delay_move_the_lines_operations

import sys
from pathlib import Path

import cudaq_pulse as pulse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q  # noqa: E402
from tests.test_line_delays import _delayed, two_lines  # noqa: E402

machine = _delayed({("drive", 0): 1.5})
delayed = pulse.compile(two_lines, schedule="asap", control_system=machine).lower(Q[0], Q[1])
print("// CASE: delayed")
print(delayed.mlir())

# CHECK-LABEL: // CASE: delayed{{$}}
# CHECK:       #pulse.line<drive, qudits = [0], delay_cycles = 3>
