# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# What the generated programs of tests/_calls_kept_programs.py (generate(150),
# a machine of two or three controllers each), kept and scheduled asap,
# cover: copies of a definition for other grids, calls of a definition as
# written, copies across grids, and every definition as written still there
# with its own schedule. Over every program the script prints whether each
# fact holds. Replaces the text checks of, from
# tests/test_calls_kept_controllers.py:
#   test_the_programs_cover_what_they_are_for

import re
import sys
from pathlib import Path

from cudaq_pulse._native import _cudaq_pulse_native as native

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._calls_kept_programs import generate, machines  # noqa: E402

PROGRAMS = generate(150)
MACHINES = machines(len(PROGRAMS))
LIMITS = {"max_drives": 2, "max_readouts": 1}


def scheduled(text, policy):
    """The module of *text* scheduled under *policy* and verified."""
    module = native.MLIRPipeline().parse_to_module(text)
    module.schedule(policy, **(LIMITS if "rcp" in policy else {}))
    module.run_passes(["pulse-verify"])
    return module


def _starts(function):
    return re.findall(r"duration_cycles = (\d+) : i64, start_cycles = (\d+)", function)


def _copies(text):
    return set(re.findall(r"func\.func private @([\w.]+\.grid[\w.]+)\(", text))


made, as_written, across, kept = 0, 0, 0, True
for program, machine in zip(PROGRAMS, MACHINES, strict=True):
    text = program.text("kept", machine)
    printed = scheduled(text, "asap").print()
    copies = _copies(printed)
    made += bool(copies)
    # A definition some call still runs as it was written.
    names = set(re.findall(r"pulse\.call @([\w.]+)\(", printed))
    as_written += bool(names - copies)
    # A definition whose two lines are on different grids.
    across += any(len(set(name.split(".grid")[1].split("."))) > 1 for name in copies)
    # The definitions as written are all still there, with their own schedule.
    for definition in re.findall(r"  func\.func private @\w+\(.*?\n  \}\n", text, flags=re.S):
        name = re.match(r"  func\.func private @(\w+)\(", definition)[1]
        again = printed[printed.index(f"func.func private @{name}(") :]
        again = again[: again.index("\n  }\n")]
        kept = kept and _starts(again) == _starts(definition)

print("// CASE: the programs cover what they are for")
print(f"each definition as written keeps its schedule: {kept}")
print(f"more than 30 programs with copies: {made > 30}")
print(f"more than 100 programs calling a definition as written: {as_written > 100}")
print(f"more than 15 programs with a copy across grids: {across > 15}")
# CHECK-LABEL: // CASE: the programs cover what they are for
# CHECK-NEXT:  each definition as written keeps its schedule: True
# CHECK-NEXT:  more than 30 programs with copies: True
# CHECK-NEXT:  more than 100 programs calling a definition as written: True
# CHECK-NEXT:  more than 15 programs with a copy across grids: True
