# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Conditions built of many ands and xors of answers, each guarding a drive.
# Replaces, from tests/kernel/test_shared_terms.py:
#   test_ands_between_comparisons_of_conditions_compile_as_deep_as_they_did
#   test_a_condition_of_two_thousand_ands_compiles

import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q, ladder_target  # noqa: E402

# As tests/conftest.py does.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


def _kernel(body: str, signature: str = "q, tau0: float", **names: object) -> pulse.Kernel:
    source = f"def k({signature}):\n    d = get_drive_line(q)\n{body}"
    scope = dict(vars(pulse))
    scope.update(names)
    exec(compile(source, "<shared terms>", "exec"), scope)
    return pulse.kernel(scope["k"])


@pulse.classical(max_latency_ns=50, name="shared_terms_mixed_flag")
def mixed_flag(x: float) -> bool:
    return x > 1.0


@pulse.classical(max_latency_ns=50, name="shared_terms_chain_flag")
def chain_flag(x: float) -> bool:
    return x > 1.0


body = (
    "    c = flag.submit(tau0).result()\n"
    "    e = flag.submit(tau0 + 1.0).result()\n"
    "    f = flag.submit(tau0 + 2.0).result()\n"
    "    for i in range(120):\n"
    "        c = (c & e) ^ f\n"
    "    if c:\n        drive(d, square(40, 0.1))\n"
)
case("ands_between_comparisons", _kernel(body, flag=mixed_flag).lower(Q[0], 2.0).mlir())
# CHECK-LABEL: // CASE: ands_between_comparisons{{$}}
# CHECK:       pulse.drive

body = (
    "    c = flag.submit(tau0).result()\n"
    "    e = flag.submit(tau0 + 1.0).result()\n"
    "    for i in range(2000):\n"
    "        c = c & e\n"
    "    if c:\n        drive(d, square(40, 0.1))\n"
)
case("two_thousand_ands", _kernel(body, flag=chain_flag).lower(Q[0], 2.0).mlir())
# CHECK-LABEL: // CASE: two_thousand_ands{{$}}
# CHECK:       pulse.drive
