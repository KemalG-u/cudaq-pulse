# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# The canonicalization patterns kept for a module of drives and a branch,
# one key a line: none is a loop's. Replaces, from
# tests/test_canonical_patterns.py:
#   test_a_module_keeps_only_the_patterns_its_ops_can_reach

from cudaq_pulse._native import _cudaq_pulse_native as native


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


drives = ["builtin.module", "func.func", "func.return", "pulse.drive", "arith.constant"]
branches = [*drives, "scf.if", "scf.yield", "arith.mulf", "arith.cmpf"]
kept = sorted(set(native._canonical_pattern_audit(branches)["kept"]))
case("branch_patterns", "\n".join(kept))
# CHECK-LABEL: // CASE: branch_patterns{{$}}
# CHECK-NOT:   {{^}}scf.for|
