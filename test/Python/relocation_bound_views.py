# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# A kernel of a runtime qudit, bound to one qudit of transmon_surface17 and
# lowered without passes: it allocates the qudit's carrier and takes no
# qudit argument. Replaces, from tests/test_relocation.py:
#   test_bound_views_print_carriers

import cudaq_pulse as pulse
from cudaq_pulse import Qudit
from cudaq_pulse.ops import drive, get_drive_line, square

DEV = pulse.quantum_system("transmon_surface17")
H = DEV.qudits


@pulse.kernel
def k(q: Qudit):
    line = get_drive_line(q)
    drive(line, square(20, 0.1))


carrier = DEV.layout[4]
text = pulse.compile(k, passes=()).lower(H[4]).mlir()

print("// CASE: carriers")
print(f"// CARRIER: {carrier}")
print(text)
print("// CASE: carriers_signature")
print(text)

# CHECK-LABEL: // CASE: carriers{{$}}
# CHECK-NEXT:  // CARRIER: [[C:.*]]{{$}}
# CHECK-DAG:   pulse.qudit_alloc {qudit = [[C]] : i64}
# CHECK-DAG:   pulse.slot

# No qudit type between the first func.func and the first `)` after it
# (or the next func.func).
# CHECK-LABEL: // CASE: carriers_signature{{$}}
# CHECK:       func.func
# CHECK-NOT:   !pulse.qudit
# CHECK:       {{[)]|func[.]func}}
