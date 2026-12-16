# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# The 48 random kernels of tests/test_coupling_lines_fuzz.py, under each
# policy, compiled with their loops kept and written out. A line per
# kernel says whether the module written out holds an scf.for (none may),
# whether the module with loops kept holds one (half the kernels at least),
# and whether such a loop carries a coupling line (a quarter at least).
# Replaces, from that file, the module checks of:
#   test_rolled_and_unrolled_kernels_schedule_alike

import os
import sys
from pathlib import Path

from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import ladder_target  # noqa: E402

# As tests/conftest.py does, before the tests' modules are imported.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")

from tests.test_coupling_lines_fuzz import (  # noqa: E402
    POLICIES,
    SEEDS,
    _kernel,
    _program,
    _schedule,
)


def yes(found: bool) -> str:
    return "yes" if found else "no"


for policy in POLICIES:
    written_out, rolled, carried = [], [], []
    for seed in range(SEEDS):
        kernel = _kernel(_program(seed))
        _, _, text = _schedule(kernel, policy, 0)
        _, _, flat = _schedule(kernel, policy, 10**6)
        written_out.append(f"scf.for: {yes('scf.for' in flat)}")
        rolled.append(f"scf.for: {yes('scf.for' in text)}")
        if "scf.for" in text:
            in_loop = "-> (!pulse.coupling_line" in text or (
                ", !pulse.coupling_line" in text.split("scf.for", 1)[1].split("\n", 1)[0]
            )
            carried.append(f"carried: {yes(in_loop)}")
    print(f"// CASE: {policy}_written_out")
    print("\n".join(written_out))
    print(f"// CASE: {policy}_rolled")
    print("\n".join(rolled))
    print(f"// CASE: {policy}_coupling_lines_in_loops")
    print("\n".join(carried))

# CHECK-LABEL:   // CASE: asap_written_out{{$}}
# CHECK-COUNT-48: {{^}}scf.for: no{{$}}
# CHECK-NOT:      {{^}}scf.for:
# CHECK-LABEL:   // CASE: asap_rolled{{$}}
# CHECK-COUNT-24: {{^}}scf.for: yes{{$}}
# CHECK-LABEL:   // CASE: asap_coupling_lines_in_loops{{$}}
# CHECK-COUNT-12: {{^}}carried: yes{{$}}
# CHECK-LABEL:   // CASE: alap_written_out{{$}}
# CHECK-COUNT-48: {{^}}scf.for: no{{$}}
# CHECK-NOT:      {{^}}scf.for:
# CHECK-LABEL:   // CASE: alap_rolled{{$}}
# CHECK-COUNT-24: {{^}}scf.for: yes{{$}}
# CHECK-LABEL:   // CASE: alap_coupling_lines_in_loops{{$}}
# CHECK-COUNT-12: {{^}}carried: yes{{$}}
# CHECK-LABEL:   // CASE: rcp_written_out{{$}}
# CHECK-COUNT-48: {{^}}scf.for: no{{$}}
# CHECK-NOT:      {{^}}scf.for:
# CHECK-LABEL:   // CASE: rcp_rolled{{$}}
# CHECK-COUNT-24: {{^}}scf.for: yes{{$}}
# CHECK-LABEL:   // CASE: rcp_coupling_lines_in_loops{{$}}
# CHECK-COUNT-12: {{^}}carried: yes{{$}}
# CHECK-LABEL:   // CASE: alap_rcp_written_out{{$}}
# CHECK-COUNT-48: {{^}}scf.for: no{{$}}
# CHECK-NOT:      {{^}}scf.for:
# CHECK-LABEL:   // CASE: alap_rcp_rolled{{$}}
# CHECK-COUNT-24: {{^}}scf.for: yes{{$}}
# CHECK-LABEL:   // CASE: alap_rcp_coupling_lines_in_loops{{$}}
# CHECK-COUNT-12: {{^}}carried: yes{{$}}
