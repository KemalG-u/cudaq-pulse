# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck %s

# Tests of numbers that measurement results chose: an if / elif chain or a
# match on a register tests each result once on the way to an arm, a chain
# on a wide register stays small, and no test is of a constant or of one
# result twice. Replaces test_a_chain_on_a_number_tests_each_result_once_on_the_way_to_an_arm,
# test_a_chain_on_a_wide_register_stays_small and
# test_no_test_is_of_a_constant_or_of_one_result_twice of
# tests/kernel/test_measurement_conditions.py. Facts of the exported events
# are printed beside the IR.

import math

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import PhysicalQudit

PI_AMP = math.pi / 20  # square(40, PI_AMP) is a pi pulse

qpu = pulse.quantum_system(
    name="three",
    qudits={i: PhysicalQudit(i, 5e9 + 1e8 * i, 0.0, 0.0, anharmonicity_hz=-2e8) for i in range(3)},
)


def lower(body):
    """Readouts s0 and s1 of qudits a and b, *body* (which may drive the
    flag f), then a readout of the flag."""
    source = (
        "def k(a, b, c):\n"
        "    f, rf = get_drive_line(c), get_readout_line(c)\n"
        "    s0 = readout(get_readout_line(a), square(100, 0.05))\n"
        "    s1 = readout(get_readout_line(b), square(100, 0.05))\n"
        f"{body}"
        "    sync(f, rf)\n"
        "    readout(rf, square(100, 0.05))\n"
    )
    scope = {"PI_AMP": PI_AMP, "math": math}
    exec(compile(source, "<conditions>", "exec"), scope)  # noqa: S102 - one kernel per case
    kernel = pulse.kernel(scope["k"])
    return pulse.compile(kernel, quantum_system=qpu).lower(*qpu.qudits[:3])


def exported(body):
    low = lower(body)
    return low.mlir(), low.export_to_controller()["events"]


FLAG = "        drive(f, square(40, PI_AMP))\n"


def chain(kind, bits, arms):
    """An if / elif chain, a match, or separate ifs on a register of *bits*
    results of qudit a, one drive of the flag per value 0 .. arms - 1."""
    made = "".join(
        f"    b{i} = {1 << i} if readout(get_readout_line(a), square(100, 0.05)) else 0\n"
        for i in range(bits)
    )
    made += "    n = " + " + ".join(f"b{i}" for i in range(bits)) + "\n"
    drive = "drive(f, square(40, {}))\n"
    if kind == "match":
        return (
            made
            + "    match n:\n"
            + "".join(
                f"        case {k}:\n            " + drive.format(0.01 * (k + 1))
                for k in range(arms)
            )
        )
    word = {"elif": "elif", "ifs": "if"}[kind]
    return made + "".join(
        f"    {'if' if k == 0 else word} n == {k}:\n        " + drive.format(0.01 * (k + 1))
        for k in range(arms)
    )


def single_tests(event):
    """Whether each condition of *event* tests one result for being set."""
    return all(c["test"] == "is_set" and len(c["readouts"]) == 1 for c in event["conditions"])


# Separate ifs on a register of three results: 24 ifs.
separate, _ = exported(chain("ifs", 3, 8))
print("// CASE: separate ifs")
print(separate)
print("// END")

# CHECK-LABEL: // CASE: separate ifs
# CHECK-COUNT-24: scf.if
# CHECK-NOT:   scf.if
# CHECK:       // END

# An if / elif chain or a match on the register: each arm runs for one value,
# one conditional drive per arm, on the results that tell its value from the
# others, each tested once; no more ifs than separate ifs make.
for kind in ("elif", "match"):
    text, events = exported(chain(kind, 3, 8))
    drives = [e for e in events if e["kind"] == "drive"]
    seen = set()
    each_once = True
    for event in drives:
        tests = [(c["readouts"][0], c["arm"]) for c in event["conditions"]]
        each_once &= single_tests(event)
        each_once &= len({readout for readout, _ in tests}) == len(tests) == 3
        seen.add(tuple(sorted(tests)))
    print(f"// CASE: chain {kind}")
    print(f"no more scf.if than separate ifs: {text.count('scf.if') <= separate.count('scf.if')}")
    print(f"drives: {len(drives)}")
    print(f"each drive tests three results, each once: {each_once}")
    print(f"distinct tests: {len(seen)}")

# CHECK-LABEL: // CASE: chain elif
# CHECK-NEXT:  no more scf.if than separate ifs: True
# CHECK-NEXT:  drives: 8
# CHECK-NEXT:  each drive tests three results, each once: True
# CHECK-NEXT:  distinct tests: 8

# CHECK-LABEL: // CASE: chain match
# CHECK-NEXT:  no more scf.if than separate ifs: True
# CHECK-NEXT:  drives: 8
# CHECK-NEXT:  each drive tests three results, each once: True
# CHECK-NEXT:  distinct tests: 8

# A chain on a register of six results stays small.
text, events = exported(chain("elif", 6, 8))
print("// CASE: chain on a wide register")
print(f"fewer than 48 scf.if: {text.count('scf.if') < 48}")
print(f"events with conditions: {sum(1 for e in events if e['conditions'])}")

# CHECK-LABEL: // CASE: chain on a wide register
# CHECK-NEXT:  fewer than 48 scf.if: True
# CHECK-NEXT:  events with conditions: 8

# No test is of a constant or of one result twice, and nothing is selected.
REGISTER = "    lo = 1 if s0 else 0\n    hi = 2 if s1 else 0\n"
NO_CONSTANT = {
    # A value chosen under a test of two results and tested again.
    "a value chosen and tested": "    v = 1 if lo + hi == 3 else 0\n    if v:\n" + FLAG,
    "a comparison chain": "    v = 7 if lo + 6 <= hi + 5 else -hi\n    if lo < v > min(lo, hi - 7):\n"
    + FLAG,
    "an if in an if": "    if lo + hi >= 1:\n        if lo + hi == 3:\n    " + FLAG,
    "an elif chain": "    if lo + hi == 1:\n        wait(f, 8)\n    elif lo + hi == 2:\n"
    + FLAG
    + "    elif lo + hi >= 1:\n"
    + FLAG,
}
for name, body in NO_CONSTANT.items():
    text, events = exported(REGISTER + body)
    once = all(
        single_tests(e) and len({c["readouts"][0] for c in e["conditions"]}) == len(e["conditions"])
        for e in events
    )
    print(f"// CASE: no constant: {name}")
    print(text)
    print(f"// END each event tests single results, each once: {once}")

# CHECK-LABEL: // CASE: no constant: a value chosen and tested
# CHECK-NOT:   {{scf\.if %true|scf\.if %false|arith\.select|pulse\.selected_values}}
# CHECK:       // END each event tests single results, each once: True

# CHECK-LABEL: // CASE: no constant: a comparison chain
# CHECK-NOT:   {{scf\.if %true|scf\.if %false|arith\.select|pulse\.selected_values}}
# CHECK:       // END each event tests single results, each once: True

# CHECK-LABEL: // CASE: no constant: an if in an if
# CHECK-NOT:   {{scf\.if %true|scf\.if %false|arith\.select|pulse\.selected_values}}
# CHECK:       // END each event tests single results, each once: True

# CHECK-LABEL: // CASE: no constant: an elif chain
# CHECK-NOT:   {{scf\.if %true|scf\.if %false|arith\.select|pulse\.selected_values}}
# CHECK:       // END each event tests single results, each once: True
