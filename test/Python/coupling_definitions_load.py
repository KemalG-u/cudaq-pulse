# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Calibration definitions that hold coupling lines, and the programs that
# call them: a definition's text, the module a call loads to, a definition
# refused for a toned pulse on a coupling line, and a call that states its
# start alone. The programs are those of the pytest. Replaces, from
# tests/test_load_coupling_definitions.py:
#   test_a_definition_holds_coupling_lines_and_reads_back_from_its_file
#   test_the_callee_takes_its_coupling_lines_after_the_qudits_lines
#   test_a_definition_drives_a_coupling_line_at_baseband_only (all of it)
#   test_recorded_calls_of_coupling_definitions_load_under_a_drive_limit
#   test_a_length_rebind_as_written_is_the_same_for_text_and_bytecode

import re
import sys
from pathlib import Path

import cudaq_pulse as pulse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests import _coupling_definition_cases as cases  # noqa: E402
from tests.test_load_coupling_definitions import (  # noqa: E402
    X,
    _recorded_cases,
    control_system,
    cz_text,
    loaded,
    quantum_system,
)
from tests.test_load_values import _calls_echo  # noqa: E402


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# The definition reads back from its file with its coupling lines.
system = quantum_system(control_system())
again = pulse.QuantumSystem.from_dict(system.as_dict())
case("read_back", again.mlir_definitions["cz"])

# CHECK-LABEL: // CASE: read_back{{$}}
# CHECK:       pulse.get_coupling_line %a, %b

# The callee takes its coupling lines after the qudits' lines: the call is
# in place.
case("in_place", loaded(control_system(), "asap").mlir())

# CHECK-LABEL: // CASE: in_place{{$}}
# CHECK-NOT:   pulse.call

# A definition drives a coupling line at baseband only: the definition
# with the tuning line's pulse made a pulse at a tone is refused, by name.
text = cz_text()
case("toned_from", text)

# The pulse replaced is there (re.sub below changes the text).
# CHECK-LABEL: // CASE: toned_from{{$}}
# CHECK:       {{%ca1 = pulse\.drive_baseband %ca, %wq <\{[^}]*$}}
# CHECK-NEXT:  {{^[^}]*\}>[[:space:]]*: }}

toned = re.sub(
    r"%ca1 = pulse\.drive_baseband %ca, %wq <\{[^}]*\}>\s*: [^\n]*",
    "%cf = arith.constant 1.0e8 : f64\n"
    "    %ct = pulse.tone %cf, %z : f64, f64 -> !pulse.tone\n"
    "    %ca1, %ct1 = pulse.drive %ca, %wq, %ct\n"
    "        <{duration_cycles = 24 : i64, start_cycles = 0 : i64}>\n"
    "        : !pulse.coupling_line, !pulse.waveform, !pulse.tone\n"
    "        -> !pulse.coupling_line, !pulse.tone",
    text,
    count=1,
)
try:
    quantum_system(control_system(), {"x": X, "cz": toned})
except pulse.QuantumSystemDefinitionError as raised:
    case("toned_refused", str(raised))
print("// END: toned_refused")

# CHECK-LABEL: // CASE: toned_refused{{$}}
# CHECK-DAG:   calibrations.definitions.cz
# CHECK-DAG:   drives a coupling line at a tone

# Recorded calls of coupling definitions under a drive limit: every pulse
# has a start, under each policy of the case.
for index in range(12):
    made = _recorded_cases()[index]
    control = cases.control_system_of(made["desc"])
    system = cases.system_of(control, made["definitions"])
    print(f"// CASE: recorded_{index}")
    for policy in made["policies"]:
        program = pulse.load(
            made["program"],
            entry="main",
            qudits=list(system.qudits),
            control_system=control,
            schedule=policy,
            values=made["values"],
        )
        print(program.mlir())

# CHECK-LABEL: // CASE: recorded_0{{$}}
# CHECK-NOT:   start_cycles = []
# CHECK-LABEL: // CASE: recorded_1{{$}}
# CHECK-NOT:   start_cycles = []
# CHECK-LABEL: // CASE: recorded_2{{$}}
# CHECK-NOT:   start_cycles = []
# CHECK-LABEL: // CASE: recorded_3{{$}}
# CHECK-NOT:   start_cycles = []
# CHECK-LABEL: // CASE: recorded_4{{$}}
# CHECK-NOT:   start_cycles = []
# CHECK-LABEL: // CASE: recorded_5{{$}}
# CHECK-NOT:   start_cycles = []
# CHECK-LABEL: // CASE: recorded_6{{$}}
# CHECK-NOT:   start_cycles = []
# CHECK-LABEL: // CASE: recorded_7{{$}}
# CHECK-NOT:   start_cycles = []
# CHECK-LABEL: // CASE: recorded_8{{$}}
# CHECK-NOT:   start_cycles = []
# CHECK-LABEL: // CASE: recorded_9{{$}}
# CHECK-NOT:   start_cycles = []
# CHECK-LABEL: // CASE: recorded_10{{$}}
# CHECK-NOT:   start_cycles = []
# CHECK-LABEL: // CASE: recorded_11{{$}}
# CHECK-NOT:   start_cycles = []

# A call that states its start alone: the text the pytest loads, from the
# shot that calls echo with the call's length taken out.
text = _calls_echo(True).replace(
    " <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>", " <{start_cycles = 0 : i64}>"
)
case("start_alone", text)

# CHECK-LABEL: // CASE: start_alone{{$}}
# CHECK:       pulse.call @echo(%gap, %amp, %d, %t) <{start_cycles = 0 : i64}>
