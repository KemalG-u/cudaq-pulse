# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# A module that holds a coupling line, written with calls of a gate and
# without the gate's function (tests/test_load_coupling_lines.py, imported
# from the source tree), under asap and alap: it calls the gate and does not
# hold it. Replaces, from tests/test_calibration_definitions_replace.py, the
# module checks of:
#   test_coupling_line_modules_load_on_a_system_with_definitions

import os
import sys
from pathlib import Path

from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import ladder_target  # noqa: E402
from tests.test_load_coupling_lines import (  # noqa: E402
    GATE,
    as_written,
    compiled_on,
    in_place,
    machines,
    with_calls,
)

# As the suite does, the process quantum system is the ladder of 8192 qudits.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


for policy in ("asap", "alap"):
    control, undelayed = machines("coupling_line_delayed")
    text, _ = as_written(compiled_on(in_place, undelayed, policy))
    calling = with_calls(text, timed=True).replace(GATE, "\n", 1)
    case(f"calling_{policy}_not", calling)
    case(f"calling_{policy}", calling)

# CHECK-LABEL: // CASE: calling_asap_not{{$}}
# CHECK-NOT:   func.func private @x16
# CHECK-LABEL: // CASE: calling_asap{{$}}
# CHECK:       pulse.call @x16
# CHECK-LABEL: // CASE: calling_alap_not{{$}}
# CHECK-NOT:   func.func private @x16
# CHECK-LABEL: // CASE: calling_alap{{$}}
# CHECK:       pulse.call @x16
