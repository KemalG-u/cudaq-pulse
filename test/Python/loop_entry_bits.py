# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck %s

# A kept loop whose body rebinds a name of a bit (the truth of a condition on
# a classical answer) that another name or a list holds too: traced without
# the passes (one of which removes an op nothing uses), nothing stands for a
# value in the program. Replaces test_nothing_stands_for_a_bit_in_the_program
# of tests/kernel/test_loop_entry_bits.py.

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import PhysicalQudit

qpu = pulse.quantum_system(
    name="three",
    qudits={i: PhysicalQudit(i, 5e9 + 1e8 * i, 0.0, 0.0, anharmonicity_hz=-2e8) for i in range(3)},
)


@pulse.classical(max_latency_ns=0)
def five() -> int:
    return 5


HEAD = "def k(q):\n    d = get_drive_line(q)\n"
ANSWER = "five.submit().result()"
# The bit, bound to x: the truth of a condition on a new answer.
BIT = f"nx = not ({ANSWER} == 5)\nx = not nx"


def at(text, depth=1):
    return "".join("    " * depth + line + "\n" for line in text.splitlines())


def if_(test, amplitude):
    return f"if {test}:\n    drive(d, square(40, {amplitude}))"


# The loop of three rounds that binds x to a new bit and then tests *test*.
def rounds(test):
    return at("for i in range(3):") + at(BIT + "\n" + if_(test, 0.12), 2)


CASES = {
    "a second name": at(BIT + "\ny = x") + rounds("y"),
    "both names rebound to two values": at(BIT + "\ny = x")
    + at("for i in range(3):")
    + at(
        if_("y", 0.12)
        + "\n"
        + if_("x", 0.15)
        + "\n"
        + BIT
        + f"\nny = not ({ANSWER} == 5)\ny = not ny",
        2,
    )
    + at(if_("y", 0.13) + "\n" + if_("x", 0.14)),
    "a list": at(BIT + "\ny = [x]") + rounds("y[0]"),
}

for name, body in CASES.items():
    scope = {"five": five}
    exec(compile(HEAD + body, "<loop entry bits>", "exec"), scope)  # noqa: S102
    compiled = pulse.compile(
        pulse.kernel(scope["k"]), quantum_system=qpu, passes=(), unroll_threshold=0
    )
    print(f"// CASE: {name}")
    print(compiled.lower(qpu.qudits[0]).mlir())
    print("// END")

# CHECK-LABEL: // CASE: a second name
# CHECK-NOT:   {{ub\.poison|unrealized_conversion_cast}}
# CHECK:       // END

# CHECK-LABEL: // CASE: both names rebound to two values
# CHECK-NOT:   {{ub\.poison|unrealized_conversion_cast}}
# CHECK:       // END

# CHECK-LABEL: // CASE: a list
# CHECK-NOT:   {{ub\.poison|unrealized_conversion_cast}}
# CHECK:       // END
