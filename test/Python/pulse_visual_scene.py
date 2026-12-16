# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# The lowering scene of the GPU simulation tutorial's figure
# (docs/tutorials/figures/gpu_simulation.json): its LLVM IR stage counts
# the calls into cuDensityMat. Replaces, from tests/test_pulse_visual.py:
#   test_the_lowering_scene_says_what_the_gpu_page_prints

import json
from pathlib import Path

figures = Path(__file__).resolve().parents[2] / "docs" / "tutorials" / "figures"
data = json.loads((figures / "gpu_simulation.json").read_text())
scene = next(s for s in data["scenes"] if s["name"] == "lowering")
print("// CASE: llvm_stage_count")
print(scene["stages"][3]["count"])
# CHECK-LABEL: // CASE: llvm_stage_count{{$}}
# CHECK-NEXT:  {{^}}88 llvm.call{{$}}
