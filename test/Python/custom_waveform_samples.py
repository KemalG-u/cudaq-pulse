# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# custom(duration, f) sampled while tracing: the module of a kernel that
# drives a custom envelope, and its ops (as the pytest's _ops lists them,
# one a line) beside those of the built-in gaussian. Replaces, from
# tests/test_custom_waveform.py:
#   test_the_envelope_is_sampled_at_the_middle_of_each_cycle
#   test_it_compiles_to_as_many_ops_as_a_built_in_envelope

import sys
from pathlib import Path

import cudaq_pulse as pulse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.test_custom_waveform import _ops, with_custom, with_gaussian  # noqa: E402

qudit = pulse.quantum_system("transmon_surface17").qudits[0]


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# Sampled while tracing: no custom op, no function of the envelope.
case("sampled", pulse.compile(with_custom, passes=()).lower(qudit).mlir())

# CHECK-LABEL: // CASE: sampled{{$}}
# CHECK-NOT:   pulse.custom{{ }}
# CHECK-NOT:   @gaussian_envelope

# As many ops as the built-in envelope: one custom_samples, and the other
# ops the same, in order, as those of the gaussian but for the gaussian.
custom_ops = _ops(with_custom.lower(qudit).mlir())
builtin_ops = _ops(with_gaussian.lower(qudit).mlir())
case("custom_ops", "\n".join(custom_ops))
print("// END: custom_ops")
print("// CASE: others")
print("custom: " + " ".join(o for o in custom_ops if o != "pulse.custom_samples"))
print("builtin: " + " ".join(o for o in builtin_ops if o != "pulse.gaussian"))

# CHECK-LABEL:   // CASE: custom_ops{{$}}
# CHECK-COUNT-1: {{^}}pulse.custom_samples{{$}}
# CHECK-NOT:     {{^}}pulse.custom_samples{{$}}
# CHECK-LABEL:   // CASE: others{{$}}
# CHECK-NEXT:    {{^}}custom: [[OPS:.*]]{{$}}
# CHECK-NEXT:    {{^}}builtin: [[OPS]]{{$}}
