# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# A kernel on two controllers of 1 and 0.5 GHz under a 2 GHz program clock,
# under each schedule: the module names each line's controller and each
# controller's grid. The kernel and system are those of the pytest.
# Replaces, from tests/test_controller_clocks.py:
#   test_every_operation_starts_and_ends_on_its_own_controllers_grid

import sys
from pathlib import Path

import cudaq_pulse as pulse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.test_controller_clocks import SCHEDULES, _mixed, mixed  # noqa: E402


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


for schedule in SCHEDULES:
    qpu = _mixed()
    lowered = pulse.compile(mixed, schedule=schedule, quantum_system=qpu).lower(
        qpu.qudits[0], qpu.qudits[2]
    )
    text = lowered.mlir()
    case(f"grid_{schedule}_line", text)
    case(f"grid_{schedule}_2", text)
    case(f"grid_{schedule}_4", text)

# CHECK-LABEL: // CASE: grid_asap_line{{$}}
# CHECK:       #pulse.line<drive, qudits = [2], controller = 1>
# CHECK-LABEL: // CASE: grid_asap_2{{$}}
# CHECK:       #pulse.controller<grid_cycles = 2,{{ }}
# CHECK-LABEL: // CASE: grid_asap_4{{$}}
# CHECK:       #pulse.controller<grid_cycles = 4,{{ }}
# CHECK-LABEL: // CASE: grid_alap_line{{$}}
# CHECK:       #pulse.line<drive, qudits = [2], controller = 1>
# CHECK-LABEL: // CASE: grid_alap_2{{$}}
# CHECK:       #pulse.controller<grid_cycles = 2,{{ }}
# CHECK-LABEL: // CASE: grid_alap_4{{$}}
# CHECK:       #pulse.controller<grid_cycles = 4,{{ }}
# CHECK-LABEL: // CASE: grid_rcp_line{{$}}
# CHECK:       #pulse.line<drive, qudits = [2], controller = 1>
# CHECK-LABEL: // CASE: grid_rcp_2{{$}}
# CHECK:       #pulse.controller<grid_cycles = 2,{{ }}
# CHECK-LABEL: // CASE: grid_rcp_4{{$}}
# CHECK:       #pulse.controller<grid_cycles = 4,{{ }}
# CHECK-LABEL: // CASE: grid_alap_rcp_line{{$}}
# CHECK:       #pulse.line<drive, qudits = [2], controller = 1>
# CHECK-LABEL: // CASE: grid_alap_rcp_2{{$}}
# CHECK:       #pulse.controller<grid_cycles = 2,{{ }}
# CHECK-LABEL: // CASE: grid_alap_rcp_4{{$}}
# CHECK:       #pulse.controller<grid_cycles = 4,{{ }}
