# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Chains of 2000 and 16000 drives on waveforms scaled from each other,
# scheduled by cudaq-pulse-opt as soon and as late as possible: drive i
# starts at 40 * i. Each line is the start expected and the start the
# module holds, in order; a line per drive and no other. Replaces the IR
# check of tests/test_perf_guard.py::
#   test_drives_on_waveforms_scaled_from_each_other_are_scheduled_in_linear_time

import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.test_perf_guard import _scaled_chain  # noqa: E402

opt = shutil.which("cudaq-pulse-opt")
for schedule in ("asap", "alap"):
    for n in (2000, 16000):
        scheduled = subprocess.run(
            [opt, "--mlir-disable-threading", f"--pulse-schedule-{schedule}", "-"],
            input=_scaled_chain(n),
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        starts = re.findall(r"start_cycles = (\d+)", scheduled)
        expected = [str(40 * i) for i in range(n)]
        print(f"// CASE: {schedule}_{n}")
        # A missing or an extra start is a line that pairs with nothing.
        for i in range(max(n, len(starts))):
            want = expected[i] if i < n else "none"
            got = starts[i] if i < len(starts) else "none"
            print(f"{want} {got}")
        print(f"// END: {schedule}_{n}")

# CHECK-LABEL: // CASE: asap_2000{{$}}
# CHECK-COUNT-2000: {{^([0-9]+) \1$}}
# CHECK-NEXT:  // END: asap_2000
# CHECK-LABEL: // CASE: asap_16000{{$}}
# CHECK-COUNT-16000: {{^([0-9]+) \1$}}
# CHECK-NEXT:  // END: asap_16000
# CHECK-LABEL: // CASE: alap_2000{{$}}
# CHECK-COUNT-2000: {{^([0-9]+) \1$}}
# CHECK-NEXT:  // END: alap_2000
# CHECK-LABEL: // CASE: alap_16000{{$}}
# CHECK-COUNT-16000: {{^([0-9]+) \1$}}
# CHECK-NEXT:  // END: alap_16000
