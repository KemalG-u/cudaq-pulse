# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck %s

# A kept loop whose body rebinds a name of a value that is held elsewhere
# too as the loop begins: what the traced program carries, and that it
# simulates as the loop written out. Replaces the IR-text tests of
# tests/kernel/test_loop_entries.py (one-arm rebinding, names rebound alike,
# names a loop left on one value, the link, nothing standing for a value,
# a list or tuple the body makes, a name the body left alone).

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.quantum_systems import PhysicalQudit

qpu = pulse.quantum_system(
    name="one",
    qudits={0: PhysicalQudit(0, 5.0e9, 0.0, 0.0, anharmonicity_hz=-2.0e8)},
    clock_ghz=2.0,
)
PLUS = np.array([1, 1]) / np.sqrt(2)


@pulse.classical(max_latency_ns=400)
def pick(bits: pulse.Bits) -> float:
    return 0.05 + 0.1 * bits[0]


# Each kernel is the source text after HEAD, compiled as `k`.
HEAD = "def k(q):\n    d = get_drive_line(q)\n    r = get_readout_line(q)\n"
# m0 read before the loop; with M01, a pulse and a second result m1.
M0 = "    m0 = readout(r, square(200, 0.0501))\n    sync(d, r)\n"
M01 = (
    M0 + "    drive(d, square(40, 0.3))\n    sync(d, r)\n"
    "    m1 = readout(r, square(200, 0.0502))\n    sync(d, r)\n"
)
READ = "readout(r, square(200, 0.0509))"
READ_8 = "readout(r, square(200, 0.0508))"


def body(*lines):
    return "".join(f"    {line}\n" for line in lines)


def driven(amplitude):
    return f"drive(d, square(40, {amplitude}))"


# The loop of three rounds that reads a result into m0 at the end of each
# round, after *lines*.
def rounds(*lines):
    return body(
        "for i in range(3):", *lines, "    sync(d, r)", f"    m0 = {READ}", "    sync(d, r)"
    )


IF_A = ("    if a:", "        " + driven(0.11))
IF_M0 = ("    if m0:", "        " + driven(0.14))


def lower(source, **options):
    scope = {"pick": pick, "NEVER": False}
    exec(compile(HEAD + source, "<loop entries>", "exec"), scope)  # noqa: S102
    kernel = pulse.kernel(scope["k"])
    return pulse.compile(kernel, quantum_system=qpu, **options).lower(qpu.qudits[0])


def branches(low):
    found = {}
    for branch in pulse.simulate(low, initial_state=PLUS, levels=2).branches:
        key = tuple(branch.levels)
        found[key] = found.get(key, 0.0) + float(branch.probability)
    return found


def agree(source, abs_tol=None):
    """Whether the kept loop and the loop written out simulate alike: as
    pytest.approx compares two dicts (rel 1e-6), or each branch within
    *abs_tol*."""
    kept = branches(lower(source))
    written = branches(lower(source, unroll_threshold=10**6))
    if kept.keys() != written.keys():
        return False
    if abs_tol is not None:
        return all(abs(kept[key] - written[key]) <= abs_tol for key in written)
    return all(
        abs(kept[key] - written[key]) <= max(1e-6 * abs(written[key]), 1e-12) for key in written
    )


def case(label, low):
    print(f"// CASE: {label}")
    print(low.mlir())
    print("// END")


# A name rebound in one arm of an if leaves the other name its value: no test
# in the loop is of a value the loop carries, the rebound name is carried
# (the arm that leaves it alone yields the iteration's value), and the loop
# begins on the result read before it.
ONE_ARM = {
    "the name rebound in one arm": body(
        "a = m0",
        "for i in range(3):",
        *IF_A,
        "    if m1:",
        "        sync(d, r)",
        f"        m0 = {READ}",
        "        sync(d, r)",
        "if m0:",
        "    " + driven(0.2),
    ),
    "the second name rebound in one arm": body(
        "a = m0",
        "for i in range(3):",
        *IF_M0,
        "    if m1:",
        "        sync(d, r)",
        f"        a = {READ}",
        "        sync(d, r)",
        "if a:",
        "    " + driven(0.2),
    ),
}
for name, source in ONE_ARM.items():
    case(f"one arm: {name}", lower(M01 + source))

# CHECK-LABEL: // CASE: one arm: the name rebound in one arm
# CHECK:       scf.for {{.*}}iter_args({{[^)]*}}= %result{{[,)]}}
# CHECK:       pulse.is_set {{%([^a]|a[^r]|ar[^g])}}
# CHECK:       pulse.is_set {{%([^a]|a[^r]|ar[^g])}}
# CHECK-NOT:   pulse.is_set
# CHECK:       scf.yield {{.*}}%arg{{[0-9]+.*}}!pulse.measurement
# CHECK-NOT:   pulse.is_set
# CHECK:       {{^    }$}}

# CHECK-LABEL: // CASE: one arm: the second name rebound in one arm
# CHECK:       scf.for {{.*}}iter_args({{[^)]*}}= %result{{[,)]}}
# CHECK:       pulse.is_set {{%([^a]|a[^r]|ar[^g])}}
# CHECK:       pulse.is_set {{%([^a]|a[^r]|ar[^g])}}
# CHECK-NOT:   pulse.is_set
# CHECK:       scf.yield {{.*}}%arg{{[0-9]+.*}}!pulse.measurement
# CHECK-NOT:   pulse.is_set
# CHECK:       {{^    }$}}


# Two names rebound alike are one carried value.
ALIKE = (
    M0
    + "    a = m0\n"
    + body(
        "for i in range(3):",
        *IF_A,
        *IF_M0,
        "    sync(d, r)",
        f"    m0 = a = {READ}",
        "    sync(d, r)",
    )
)
case("two names rebound alike", lower(ALIKE))
print(f"branches agree: {agree(ALIKE)}")

# A loop that reads a result of its own in each round, which is kept.
OTHER = ("for j in range(3):", "    sync(d, r)", f"    x = {READ_8}", "    sync(d, r)")

# The loop that carries the two names is not the first of the kernel, and
# the first loop to end is the one in its body. Without the passes.
for before in (True, False):
    source = M0 + "    a = m0\n" + (body(*OTHER) if before else "")
    source += body(
        "for i in range(3):",
        *IF_A,
        *IF_M0,
        *("    " + line for line in OTHER),
        f"    m0 = a = {READ}",
        "    sync(d, r)",
    )
    case(
        "among loops: " + ("after a loop" if before else "around a loop"), lower(source, passes=())
    )
    print(f"branches agree: {agree(source)}")

# The inner loop has one result for the two names, so the outer loop sees
# them leave its body on one value as well. Without the passes.
NEST = M0 + body(
    "a = m0",
    "for i in range(2):",
    "    m0 = a",
    "    for j in range(2):",
    "        a = m0",
    "        if a:",
    "            " + driven(0.11),
    "        sync(d, r)",
    f"        a = {READ}",
    "        sync(d, r)",
    "        m0 = a",
    "if m0:",
    "    " + driven(0.15),
    "if a:",
    "    " + driven(0.16),
)
case("alike in a nest", lower(NEST, passes=()))
print(f"branches agree: {agree(NEST)}")


# A loop leaves two (or three) names of one result on one value; the loop
# after it rebinds one of them and reads another, or rebinds two apart.
def alike_then(names, *second):
    first = [f"{n} = m0" for n in names.split(" = ")]
    ends = [line for n in names.split(" = ") for line in (f"if {n}:", "    " + driven(0.3))]
    return M0 + body(
        *first,
        "for i in range(2):",
        *IF_M0,
        "    sync(d, r)",
        f"    {names} = readout(r, square(200, 0.0507))",
        "    sync(d, r)",
        "for j in range(3):",
        *second,
        *ends,
    )


ALIKE_THEN = {
    "the later name rebound, the earlier read": alike_then(
        "a = b", *IF_A, "    sync(d, r)", f"    b = {READ}", "    sync(d, r)"
    ),
    "the earlier name rebound, the later read": alike_then(
        "a = b",
        "    if b:",
        "        " + driven(0.12),
        "    sync(d, r)",
        f"    a = {READ}",
        "    sync(d, r)",
    ),
    "three names, one rebound": alike_then(
        "a = b = c",
        *IF_A,
        "    if c:",
        "        " + driven(0.12),
        "    sync(d, r)",
        f"    b = {READ}",
        "    sync(d, r)",
    ),
    "both rebound apart": alike_then(
        "a = b",
        *IF_A,
        "    if b:",
        "        " + driven(0.12),
        "    sync(d, r)",
        f"    a = {READ_8}",
        "    sync(d, r)",
        f"    b = {READ}",
        "    sync(d, r)",
    ),
}
for name, source in ALIKE_THEN.items():
    case(f"alike then: {name}, kept", lower(source))
    case(f"alike then: {name}, written out", lower(source, unroll_threshold=10**6))
    print(f"branches agree: {agree(source, abs_tol=1e-9)}")

# The loop sends on a link, which it carries after the names; the call after
# the loop sends on the link the loop left. Without the passes.
LINK = (
    M0
    + "    a = m0\n"
    + body(
        "for i in range(3):",
        "    amp = pick.submit([a]).result()",
        "    drive(d, square(40, amp))",
        *IF_M0,
        "    sync(d, r)",
        f"    m0 = a = {READ}",
        "    sync(d, r)",
        "amp = pick.submit([m0]).result()",
        "drive(d, square(40, amp))",
    )
)
case("the link", lower(LINK, passes=()))

# Nothing stands for a value in the program, without the passes (one of
# which removes an op nothing uses).
NOTHING_STANDS = {
    "tested": M0 + "    a = m0\n" + rounds(*IF_A),
    "two names rebound apart": M0
    + body(
        "m1 = m0",
        "for i in range(2):",
        "    " + driven(0.11),
        "    sync(d, r)",
        "    m1 = readout(r, square(200, 0.0502))",
        "    " + driven(0.3),
        "    sync(d, r)",
        "    m0 = readout(r, square(200, 0.0503))",
        "    sync(d, r)",
        "if m1:",
        "    " + driven(0.12),
        "if m0:",
        "    " + driven(0.13),
    ),
    "rebound only in code that does not run": M0
    + body("a = m0", "for i in range(3):", *IF_M0, *IF_A, "    if NEVER:", f"        m0 = {READ}"),
    "rebound in the outer loop, not in the inner one's run": M0
    + body(
        "a = m0",
        "for i in range(2):",
        "    for j in range(2):",
        "        if m0:",
        "            " + driven(0.14),
        "        if NEVER:",
        f"            m0 = {READ_8}",
        "    if a:",
        "        " + driven(0.11),
        "    sync(d, r)",
        f"    m0 = {READ}",
        "    sync(d, r)",
    ),
}
for name, source in NOTHING_STANDS.items():
    case(f"nothing stands: {name}", lower(source, passes=()))

# A list the body makes around the name compiles as it did. (Read after the
# loop, the list holds the value of the iteration that was traced; it names
# a value of the program all the same.)
LIST = M0 + "    a = m0\n" + rounds("    h = [m0]", *IF_A) + body("if h[0]:", "    " + driven(0.2))
case("a list the body makes", lower(LIST))

# A tuple an inner body makes around the name; the value is read after both
# loops have ended. Without the passes.
TUPLE = M01 + body(
    "a = m1",
    "for i in range(2):",
    "    for j in range(2):",
    "        h = (a, 1)",
    "        sync(d, r)",
    f"        a = {READ}",
    "        sync(d, r)",
    "        if m0 and m1:",
    "            " + driven(0.11),
    "if h[0]:",
    "    " + driven(0.2),
)
case("a tuple an inner body makes", lower(TUPLE, passes=()))

# A kernel may return a result read at its top level: the name the body
# left alone holds that result again, and no value that stood for it.
LEFT_ALONE = M0 + body(
    "a = m0",
    "for i in range(3):",
    *IF_M0,
    *IF_A,
    "    if NEVER:",
    f"        m0 = {READ}",
    "return m0",
)
case("a name the body left alone", lower(LEFT_ALONE))

# A loop's results of type !pulse.measurement are counted in its result
# types: {{([^!)]|!pulse\.[a-ln-z]|![a-oq-z])*}} is a run of them with no
# !pulse.measurement in it.

# CHECK-LABEL: // CASE: two names rebound alike
# CHECK:       scf.for {{.*}} -> ({{([^!)]|!pulse\.[a-ln-z]|![a-oq-z])*}}!pulse.measurement{{([^!)]|!pulse\.[a-ln-z]|![a-oq-z])*}}) {
# CHECK:       // END
# CHECK-NEXT:  branches agree: True

# CHECK-LABEL: // CASE: among loops: after a loop
# CHECK-NOT:   scf.for
# CHECK:       scf.for {{.*}} -> ({{([^!)]|!pulse\.[a-ln-z]|![a-oq-z])*}}!pulse.measurement{{([^!)]|!pulse\.[a-ln-z]|![a-oq-z])*}}) {
# CHECK-NOT:   scf.for
# CHECK:       scf.for {{.*}} -> ({{([^!)]|!pulse\.[a-ln-z]|![a-oq-z])*}}!pulse.measurement{{([^!)]|!pulse\.[a-ln-z]|![a-oq-z])*}}!pulse.measurement{{([^!)]|!pulse\.[a-ln-z]|![a-oq-z])*}}) {
# CHECK-NOT:   scf.for
# CHECK:       scf.for {{.*}} -> ({{([^!)]|!pulse\.[a-ln-z]|![a-oq-z])*}}!pulse.measurement{{([^!)]|!pulse\.[a-ln-z]|![a-oq-z])*}}) {
# CHECK-NOT:   scf.for
# CHECK:       // END
# CHECK-NEXT:  branches agree: True

# CHECK-LABEL: // CASE: among loops: around a loop
# CHECK-NOT:   scf.for
# CHECK:       scf.for {{.*}} -> ({{([^!)]|!pulse\.[a-ln-z]|![a-oq-z])*}}!pulse.measurement{{([^!)]|!pulse\.[a-ln-z]|![a-oq-z])*}}!pulse.measurement{{([^!)]|!pulse\.[a-ln-z]|![a-oq-z])*}}) {
# CHECK-NOT:   scf.for
# CHECK:       scf.for {{.*}} -> ({{([^!)]|!pulse\.[a-ln-z]|![a-oq-z])*}}!pulse.measurement{{([^!)]|!pulse\.[a-ln-z]|![a-oq-z])*}}) {
# CHECK-NOT:   scf.for
# CHECK:       // END
# CHECK-NEXT:  branches agree: True

# CHECK-LABEL: // CASE: alike in a nest
# CHECK-NOT:   scf.for
# CHECK:       scf.for {{.*}} -> ({{([^!)]|!pulse\.[a-ln-z]|![a-oq-z])*}}!pulse.measurement{{([^!)]|!pulse\.[a-ln-z]|![a-oq-z])*}}) {
# CHECK-NOT:   scf.for
# CHECK:       scf.for {{.*}} -> ({{([^!)]|!pulse\.[a-ln-z]|![a-oq-z])*}}!pulse.measurement{{([^!)]|!pulse\.[a-ln-z]|![a-oq-z])*}}) {
# CHECK-NOT:   scf.for
# CHECK:       // END
# CHECK-NEXT:  branches agree: True

# Kept, two loops; written out, none; the two simulate alike.

# CHECK-LABEL: // CASE: alike then: the later name rebound, the earlier read, kept
# CHECK-COUNT-2: scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: alike then: the later name rebound, the earlier read, written out
# CHECK-NOT:   scf.for
# CHECK:       // END
# CHECK-NEXT:  branches agree: True

# CHECK-LABEL: // CASE: alike then: the earlier name rebound, the later read, kept
# CHECK-COUNT-2: scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: alike then: the earlier name rebound, the later read, written out
# CHECK-NOT:   scf.for
# CHECK:       // END
# CHECK-NEXT:  branches agree: True

# CHECK-LABEL: // CASE: alike then: three names, one rebound, kept
# CHECK-COUNT-2: scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: alike then: three names, one rebound, written out
# CHECK-NOT:   scf.for
# CHECK:       // END
# CHECK-NEXT:  branches agree: True

# CHECK-LABEL: // CASE: alike then: both rebound apart, kept
# CHECK-COUNT-2: scf.for
# CHECK-NOT:   scf.for
# CHECK-LABEL: // CASE: alike then: both rebound apart, written out
# CHECK-NOT:   scf.for
# CHECK:       // END
# CHECK-NEXT:  branches agree: True

# One loop, carrying one measurement; every result of the loop the call
# after it names is one the loop has.

# CHECK-LABEL: // CASE: the link
# CHECK-NOT:   {{scf\.for|unrealized_conversion_cast}}
# CHECK:       [[LOOP:%[0-9a-z_]+]]:6 = scf.for {{.*}} -> ({{([^!)]|!pulse\.[a-ln-z]|![a-oq-z])*}}!pulse.measurement{{([^!)]|!pulse\.[a-ln-z]|![a-oq-z])*}}) {
# CHECK-NOT:   {{scf\.for|unrealized_conversion_cast}}
# CHECK-NOT:   [[LOOP]]#{{([6-9]|[1-9][0-9])}}
# CHECK:       [[LOOP]]#{{[0-5]}}
# CHECK-NOT:   {{scf\.for|unrealized_conversion_cast}}
# CHECK-NOT:   [[LOOP]]#{{([6-9]|[1-9][0-9])}}
# CHECK:       // END

# CHECK-LABEL: // CASE: nothing stands: tested
# CHECK-NOT:   {{ub\.poison|unrealized_conversion_cast}}
# CHECK:       // END
# CHECK-LABEL: // CASE: nothing stands: two names rebound apart
# CHECK-NOT:   {{ub\.poison|unrealized_conversion_cast}}
# CHECK:       // END
# CHECK-LABEL: // CASE: nothing stands: rebound only in code that does not run
# CHECK-NOT:   {{ub\.poison|unrealized_conversion_cast}}
# CHECK:       // END
# CHECK-LABEL: // CASE: nothing stands: rebound in the outer loop, not in the inner one's run
# CHECK-NOT:   {{ub\.poison|unrealized_conversion_cast}}
# CHECK:       // END

# CHECK-LABEL: // CASE: a list the body makes
# CHECK-NOT:   {{scf\.for|ub\.poison|unrealized_conversion_cast}}
# CHECK:       scf.for
# CHECK-NOT:   {{scf\.for|ub\.poison|unrealized_conversion_cast}}
# CHECK:       // END

# CHECK-LABEL: // CASE: a tuple an inner body makes
# CHECK-NOT:   {{scf\.for|ub\.poison|unrealized_conversion_cast}}
# CHECK:       scf.for
# CHECK-NOT:   {{scf\.for|ub\.poison|unrealized_conversion_cast}}
# CHECK:       scf.for
# CHECK-NOT:   {{scf\.for|ub\.poison|unrealized_conversion_cast}}
# CHECK:       // END

# CHECK-LABEL: // CASE: a name the body left alone
# CHECK-NOT:   scf.for
# CHECK:       scf.for
# CHECK-NOT:   scf.for
# CHECK:       // END
