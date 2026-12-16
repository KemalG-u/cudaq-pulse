# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# The generated programs of tests/test_calls_kept.py with their gates as
# calls, scheduled under each policy and read into the walk's tree: a node
# per drive, readout, wait, sync, phase change and call of the module's
# text, however often it runs, and a line per line the module gets. (A call
# that states op_starts has nodes of its own besides its function's, under
# the function's name and "#": not counted here.) A
# program prints one line: those counts in the tree, then in the module's
# text. Each policy has a line per program, 150, and each of those must
# show the same counts twice (a regex back-reference, \1, to what it
# matched first). Replaces, from tests/test_program_tree.py, the module
# counts of:
#   test_a_module_with_calls_read_flat_is_its_event_tree

import sys
from pathlib import Path

from cudaq_pulse.backends._walk_native import read

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.test_calls_kept import POLICIES, PROGRAMS  # noqa: E402
from tests.test_program_tree import count, kept  # noqa: E402

KINDS = ("drive", "readout", "wait", "sync", "shift_phase", "set_phase")

for policy in POLICIES:
    print(f"// CASE: {policy}")
    for program in PROGRAMS:
        module = kept(program.text("kept"), policy)
        lines, nodes, definitions = read(module).tree()
        text = module.print()
        everything = [nodes, *(d for name, d in definitions.items() if "#" not in name)]
        held = [sum(count(part, (kind,)) for part in everything) for kind in KINDS]
        held.append(sum(count(part, ("call",)) for part in everything))
        held.append(len(lines))
        written = [text.count(f"= pulse.{kind} ") for kind in KINDS]
        written.append(text.count("pulse.call @"))
        written.append(
            text.count("= pulse.get_drive_line ") + text.count("= pulse.get_readout_line ")
        )
        print(f"tree:{''.join(f' {n}' for n in held)} = module:{''.join(f' {n}' for n in written)}")

# CHECK-LABEL:    // CASE: asap{{$}}
# CHECK-COUNT-150: {{^tree:(.*) = module:\1$}}
# CHECK-NOT:      {{^tree:}}
# CHECK-LABEL:    // CASE: alap{{$}}
# CHECK-COUNT-150: {{^tree:(.*) = module:\1$}}
# CHECK-NOT:      {{^tree:}}
# CHECK-LABEL:    // CASE: rcp{{$}}
# CHECK-COUNT-150: {{^tree:(.*) = module:\1$}}
# CHECK-NOT:      {{^tree:}}
# CHECK-LABEL:    // CASE: alap_rcp{{$}}
# CHECK-COUNT-150: {{^tree:(.*) = module:\1$}}
# CHECK-NOT:      {{^tree:}}
