# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# The flux CZ of tests/test_load_coupling_definitions.py, loaded asap on a
# control system whose coupler is delayed: each pulse of the call names it.
# Replaces the IR check of, from tests/test_coupling_pulses_view.py:
#   test_a_backend_reads_the_pulses_of_a_called_flux_cz_with_its_call

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests import test_load_coupling_definitions as cz  # noqa: E402

program = cz.loaded(cz.control_system(coupler_ns=1.5), "asap")
print("// CASE: flux_cz")
print(program.mlir())

# CHECK-LABEL: // CASE: flux_cz{{$}}
# CHECK-COUNT-2: pulse.from_call = ["cz", 0]
# CHECK-NOT:   pulse.from_call = ["cz", 0]
