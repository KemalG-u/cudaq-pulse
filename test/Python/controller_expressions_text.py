# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# The concrete modules the controller expression tests rewrite: a rolled
# loop that tests each round's readout, and a phase shifted by an answer
# divided by 3. Replaces the text checks of, from
# tests/test_controller_expressions.py:
#   test_a_condition_in_a_rolled_loop_computes_from_the_readout_of_its_iteration
#   test_an_operation_outside_the_vocabulary_is_an_export_error
# As the suite does, the process quantum system is the ladder of 8192 qudits.

import os
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q, ladder_target  # noqa: E402

register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


@pulse.classical(max_latency_ns=200, name="expression_inputs")
def _inputs(bits: pulse.Bits) -> tuple[float, int]:
    return 0.25 * bits[0], 3 + bits[0]


_HEAD = (
    "    d = get_drive_line(q)\n"
    "    ro = get_readout_line(q)\n"
    "    m = readout(ro, square(100, 0.05))\n"
)


def _kernel(body):
    """A kernel running *body* on a float x and an int n, answers of a call."""
    source = "def k(q):\n" + _HEAD
    source += "    x, n = _inputs.submit([m]).result()\n"
    source += "".join(f"    {line}\n" for line in body)
    namespace = {"_inputs": _inputs}
    exec(source, namespace)  # noqa: S102
    return pulse.kernel(namespace["k"])


@pulse.kernel
def _looped(q):
    d = get_drive_line(q)
    ro = get_readout_line(q)
    x, n = _inputs.submit([readout(ro, square(100, 0.05))]).result()
    for _ in range(4):
        m = readout(ro, square(100, 0.05))
        if m:
            drive(d, square(40, 0.1))
        if n > 3:
            drive(d, square(30, 0.1))
        wait(d, 200)


# The first line that tests a readout is `%a = pulse.is_set %b :`.
case("looped", pulse.compile(_looped).lower(Q[0])._concrete().print())
# CHECK-LABEL: // CASE: looped{{$}}
# CHECK-NOT:   pulse.is_set
# CHECK:       {{^[[:space:]]*%[^[:space:]]+ = pulse.is_set %[^[:space:]]+ :}}

# The phase is computed with arith.divf.
for version in (1, 2):
    lowered = pulse.compile(_kernel(["shift_phase(d.tone, x / 3.0)"])).lower(Q[0])
    case(f"divided_{version}", lowered._concrete().print())
# CHECK-LABEL: // CASE: divided_1{{$}}
# CHECK:       arith.divf
# CHECK-LABEL: // CASE: divided_2{{$}}
# CHECK:       arith.divf
