# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# The target attributes of qudits 0 and 1 of the systems of
# tests/test_coupling_operator.py (imported from the source tree): a plain
# coupling, a coupling with its own operator at four and three levels, and
# the same at two levels. Replaces, from that file:
#   test_a_plain_coupling_lowers_as_before

import os
import sys
from pathlib import Path

from cudaq_pulse.quantum_systems import Coupling
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system
from cudaq_pulse.runtime._attributes import _level_attributes, _target_attributes

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import ladder_target  # noqa: E402
from tests.test_coupling_operator import _system  # noqa: E402

# As the suite does, the process quantum system is the ladder of 8192 qudits.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


def attributes(qs):
    _, levels = _level_attributes(qs._description, (0, 1), {0: 4, 1: 3})
    return _target_attributes(qs._description, (0, 1), integrator="rk4", levels=levels)


text = attributes(_system(couplings=[Coupling((0, 1), 2.0e6)]))
case("plain_terms", text)
case("plain_pairs", text)
operated = attributes(_system())
case("operated_terms", operated)
case("operated_pairs", operated)
# At two levels a^2 is zero: no terms.
two = _target_attributes(_system()._description, (0, 1), integrator="rk4")
case("two_levels_terms", two)
case("two_levels_pairs", two)

# CHECK-LABEL: // CASE: plain_terms{{$}}
# CHECK:       pulse.operator_terms = array<f64>,
# CHECK-LABEL: // CASE: plain_pairs{{$}}
# CHECK:       pulse.coupling_pairs = array<i64: 0, 1>
# CHECK-LABEL: // CASE: operated_terms{{$}}
# CHECK:       pulse.operator_terms = array<f64: 0.0
# CHECK-LABEL: // CASE: operated_pairs{{$}}
# CHECK:       pulse.coupling_pairs = array<i64>,
# CHECK-LABEL: // CASE: two_levels_terms{{$}}
# CHECK:       pulse.operator_terms = array<f64>,
# CHECK-LABEL: // CASE: two_levels_pairs{{$}}
# CHECK:       pulse.coupling_pairs = array<i64>,
