# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# No pulse on a coupling line is left out of the walk's tree: the count of
# the tree's nodes is the count of the module's ops. Each case prints the
# tree's counts, then the module's counts as the pytest took them, which
# FileCheck matches to the tree's. The kernels are those of the pytest.
# Replaces, from tests/test_program_tree_coupling.py:
#   test_no_pulse_on_a_coupling_line_is_left_out

import sys
from pathlib import Path

import cudaq_pulse as pulse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.test_program_tree_coupling import (  # noqa: E402
    QS,
    A,
    D,
    detune,
    nodes_of,
    train,
    tree_of,
)

for name, kernel, args in (("detune", detune, (A, D, 0.31)), ("train", train, (A, D))):
    lowered = pulse.compile(kernel, quantum_system=QS, unroll_threshold=0).lower(*args)
    text = lowered.mlir()
    _, nodes, _ = tree_of(lowered)
    baseband = [n for n in nodes_of(nodes, ("drive",)) if n[3] == -1]
    print(f"// CASE: {name}")
    print(f"tree baseband: {len(baseband)}")
    print(f"tree pulses and waits: {len(nodes_of(nodes, ('drive', 'readout', 'wait')))}")
    print(f"module baseband: {text.count('pulse.drive_baseband ')}")
    pulses = sum(
        f"pulse.{op} " in line
        for line in text.splitlines()
        for op in ("drive", "drive_baseband", "readout", "wait")
    )
    print(f"module pulses and waits: {pulses}")

# CHECK-LABEL: // CASE: detune{{$}}
# CHECK-NEXT:  {{^}}tree baseband: [[#%d,B:]]{{$}}
# CHECK-NEXT:  {{^}}tree pulses and waits: [[#%d,P:]]{{$}}
# CHECK-NEXT:  {{^}}module baseband: [[#B]]{{$}}
# CHECK-NEXT:  {{^}}module pulses and waits: [[#P]]{{$}}
# CHECK-LABEL: // CASE: train{{$}}
# CHECK-NEXT:  {{^}}tree baseband: [[#%d,B:]]{{$}}
# CHECK-NEXT:  {{^}}tree pulses and waits: [[#%d,P:]]{{$}}
# CHECK-NEXT:  {{^}}module baseband: [[#B]]{{$}}
# CHECK-NEXT:  {{^}}module pulses and waits: [[#P]]{{$}}
