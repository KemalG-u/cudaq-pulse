# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os

import lit.formats

config.name = "cudaq-pulse"
config.test_format = lit.formats.ShTest(execute_external=False)
config.suffixes = [".mlir"]
config.test_source_root = os.path.dirname(__file__)

# Tests resolve tools only from this build and the pinned MLIR toolchain.
config.environment["PATH"] = os.pathsep.join([config.cudaq_pulse_tools_dir, config.llvm_tools_dir])
config.substitutions.append(("%pulse_example_plugin", config.pulse_example_plugin))

# %python is the build's interpreter with the built package on its path, as
# check-pulse-python runs pytest: a test in test/Python traces a kernel with
# the frontend and prints its IR for FileCheck (test/Python/lit.local.cfg).
config.environment["PYTHONPATH"] = config.cudaq_pulse_pythonpath
config.environment["PYTHONDONTWRITEBYTECODE"] = "1"
config.substitutions.append(("%python", f'"{config.python_executable}"'))
