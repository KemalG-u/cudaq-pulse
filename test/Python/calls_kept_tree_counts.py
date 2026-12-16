# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Every fifth generated program of tests/test_calls_kept.py with its gates as
# calls, scheduled under each policy: the event tree holds each function
# the module defines once, and a node per drive, readout, wait and call of
# the module's text, however often it runs. Besides each function, a call
# that states op_starts has nodes of its own, under its function's name and
# "#". A program prints one line: the tree's functions, then the module's
# (`  func.func private @name(`), then the functions whose calls have nodes
# of their own or are functions, all sorted, then the tree's nodes (of its
# functions) and the module's ops. Each policy has a line per program, 30,
# and each of those must show the same three lists and the same two numbers
# (a regex back-reference, \1 and \2, to what it matched first). Replaces, from that file, the module checks of:
#   test_the_schedule_read_through_calls_is_the_written_out_schedule

import sys
from pathlib import Path

from cudaq_pulse._native import _cudaq_pulse_native as native

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.test_calls_kept import LIMITS, POLICIES, PROGRAMS, _nodes  # noqa: E402


def names(found):
    return "".join(f" {name}" for name in sorted(found))


for policy in POLICIES:
    print(f"// CASE: {policy}")
    for program in PROGRAMS[::5]:
        module = native.MLIRPipeline().parse_to_module(program.text("kept"))
        module.schedule(policy, **(LIMITS if "rcp" in policy else {}))
        nodes, definitions, _ = module.event_tree(10_000)
        text = module.print()
        functions = {
            line.split("@")[1].split("(")[0]
            for line in text.splitlines()
            if line.startswith("  func.func private @")
        }
        functions_held = {name: d for name, d in definitions.items() if "#" not in name}
        held = _nodes(nodes) + sum(_nodes(d) for d in functions_held.values())
        timed = sum(text.count(f"= pulse.{op} ") for op in ("drive", "readout", "wait"))
        print(
            f"tree:{names(functions_held)} = module:{names(functions)}"
            f" = of:{names({name.split('#')[0] for name in definitions})};"
            f" nodes: {held} = ops: {timed + text.count('pulse.call @')}"
        )

# CHECK-LABEL:   // CASE: asap{{$}}
# CHECK-COUNT-30: {{^tree:(.*) = module:\1 = of:\1; nodes: ([0-9]+) = ops: \2$}}
# CHECK-NOT:     {{^tree:}}
# CHECK-LABEL:   // CASE: alap{{$}}
# CHECK-COUNT-30: {{^tree:(.*) = module:\1 = of:\1; nodes: ([0-9]+) = ops: \2$}}
# CHECK-NOT:     {{^tree:}}
# CHECK-LABEL:   // CASE: rcp{{$}}
# CHECK-COUNT-30: {{^tree:(.*) = module:\1 = of:\1; nodes: ([0-9]+) = ops: \2$}}
# CHECK-NOT:     {{^tree:}}
# CHECK-LABEL:   // CASE: alap_rcp{{$}}
# CHECK-COUNT-30: {{^tree:(.*) = module:\1 = of:\1; nodes: ([0-9]+) = ops: \2$}}
# CHECK-NOT:     {{^tree:}}
