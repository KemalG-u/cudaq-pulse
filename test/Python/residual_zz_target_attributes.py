# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# The target attributes a system with residual ZZ gives the simulation of
# qudits 0 and 2 (the system of tests/test_system_checks.py, imported from
# the source tree): a static ZZ term, at the end of the text, then "end".
# Replaces, from that file, the attribute checks of:
#   test_residual_zz_is_a_static_zz_term

import os
import sys
from pathlib import Path

from cudaq_pulse.quantum_systems import ResidualZZ
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system
from cudaq_pulse.runtime._attributes import _target_attributes

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import ladder_target  # noqa: E402
from tests.test_system_checks import _system  # noqa: E402

# As the suite does, the process quantum system is the ladder of 8192 qudits.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


system = _system(residual_zz=[ResidualZZ((2, 0), -4.5e4), ResidualZZ((1, 2), 1.0e3)])
attrs = _target_attributes(system._description, (0, 2), integrator="rk4")
case("crosstalk_pairs", attrs)
case("static_terms", attrs + "\nend")

# CHECK-LABEL: // CASE: crosstalk_pairs{{$}}
# CHECK:       pulse.crosstalk_pairs = array<i64>,{{ }}
# CHECK-LABEL: // CASE: static_terms{{$}}
# CHECK:       static_terms = [#pulse.static_term<zz, qudits = [2, 0], rate_hz = -4.50000000000000000e+04>]>{{$}}
# CHECK-NEXT:  {{^}}end{{$}}
