# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# A tone driven on a line without delay, then its frequency changed, then
# driven on its own line 7 cycles late (tests/test_load_line_delays.py),
# under each policy: scheduled as written and loaded on the delayed control
# system, each frequency change starts where compile starts it. Each case
# prints the starts of the pulse.shift_frequency ops of the compiled and of
# the loaded module, at least one, compared with a FileCheck variable.
# Replaces, from that file, the starts of the changes of:
#   test_a_change_after_a_pulse_on_a_less_delayed_line_is_made_where_compile_makes_it

import os
import re
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import ladder_target  # noqa: E402

# As tests/conftest.py does, before the tests' modules are imported.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")

from tests.test_load_line_delays import (  # noqa: E402
    POLICIES,
    as_written,
    compiled_on,
    delayed,
    tone_driven_elsewhere,
)


def changes(program) -> str:
    found = re.findall(r"pulse\.shift_frequency [^\n]*start_cycles = (\d+)", program.mlir())
    return "".join(f" {int(start)}" for start in found)


for policy in POLICIES:
    control = delayed(3.5, 0.0)
    text, qudits = as_written(compiled_on(tone_driven_elsewhere, delayed(0.0, 0.0), policy))
    loaded = pulse.load(text, entry="main", qudits=qudits, control_system=control)
    compiled = compiled_on(tone_driven_elsewhere, control, policy)
    print(f"// CASE: {policy}")
    print(f"compiled:{changes(compiled)}")
    print(f"loaded:{changes(loaded)}")

# CHECK-LABEL: // CASE: asap{{$}}
# CHECK-NEXT:  {{^}}compiled:[[STARTS:.+]]{{$}}
# CHECK-NEXT:  {{^}}loaded:[[STARTS]]{{$}}
# CHECK-LABEL: // CASE: alap{{$}}
# CHECK-NEXT:  {{^}}compiled:[[STARTS:.+]]{{$}}
# CHECK-NEXT:  {{^}}loaded:[[STARTS]]{{$}}
# CHECK-LABEL: // CASE: rcp{{$}}
# CHECK-NEXT:  {{^}}compiled:[[STARTS:.+]]{{$}}
# CHECK-NEXT:  {{^}}loaded:[[STARTS]]{{$}}
# CHECK-LABEL: // CASE: alap_rcp{{$}}
# CHECK-NEXT:  {{^}}compiled:[[STARTS:.+]]{{$}}
# CHECK-NEXT:  {{^}}loaded:[[STARTS]]{{$}}
