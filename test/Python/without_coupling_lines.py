# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Programs that hold coupling lines and the program without them
# (backends._without_coupling_lines, and the native module's
# without_coupling_lines): their modules, under each policy. The kernels are
# those of the pytest. Replaces, from tests/test_without_coupling_lines.py:
#   test_a_sync_keeps_its_other_lines
#   test_a_kept_call_loses_the_coupling_lines_it_takes_and_gives_back
#   test_an_op_it_does_not_cut_is_refused_by_name
#   test_a_rolled_loop_keeps_the_rounds_coupling_pulses_give
#   test_a_measured_if_keeps_both_arms
#   test_the_tone_of_a_coupling_line_goes_with_it

import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse import backends
from cudaq_pulse._native import _cudaq_pulse_native as native

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests import test_coupling_pulses_view as view  # noqa: E402
from tests import test_load_coupling_definitions as cz  # noqa: E402
from tests.runtime import test_pump_tone as pump  # noqa: E402
from tests.test_load_schedule import POLICIES  # noqa: E402
from tests.test_without_coupling_lines import _CL, KEPT, measured, synced  # noqa: E402


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


# A sync of three lines keeps its two drive lines; the syncs of one drive
# line with a coupling line go.
for policy in POLICIES:
    program = view.compiled(synced, policy)
    twin = backends._without_coupling_lines(program)
    case(f"sync_{policy}_program", program.mlir())
    case(f"sync_{policy}_twin", twin.mlir())
    case(f"sync_{policy}_twin_kept", twin.mlir())

# CHECK-LABEL: // CASE: sync_asap_program{{$}}
# CHECK-COUNT-3: pulse.sync
# CHECK-NOT:     pulse.sync
# CHECK-LABEL: // CASE: sync_asap_twin{{$}}
# CHECK-COUNT-1: pulse.sync
# CHECK-NOT:     pulse.sync
# CHECK-LABEL: // CASE: sync_asap_twin_kept{{$}}
# CHECK:         {{pulse\.sync %[[:alnum:]_]+, %[[:alnum:]_]+ : !pulse\.drive_line, !pulse\.drive_line}}
# CHECK-LABEL: // CASE: sync_alap_program{{$}}
# CHECK-COUNT-3: pulse.sync
# CHECK-NOT:     pulse.sync
# CHECK-LABEL: // CASE: sync_alap_twin{{$}}
# CHECK-COUNT-1: pulse.sync
# CHECK-NOT:     pulse.sync
# CHECK-LABEL: // CASE: sync_alap_twin_kept{{$}}
# CHECK:         {{pulse\.sync %[[:alnum:]_]+, %[[:alnum:]_]+ : !pulse\.drive_line, !pulse\.drive_line}}
# CHECK-LABEL: // CASE: sync_rcp_program{{$}}
# CHECK-COUNT-3: pulse.sync
# CHECK-NOT:     pulse.sync
# CHECK-LABEL: // CASE: sync_rcp_twin{{$}}
# CHECK-COUNT-1: pulse.sync
# CHECK-NOT:     pulse.sync
# CHECK-LABEL: // CASE: sync_rcp_twin_kept{{$}}
# CHECK:         {{pulse\.sync %[[:alnum:]_]+, %[[:alnum:]_]+ : !pulse\.drive_line, !pulse\.drive_line}}
# CHECK-LABEL: // CASE: sync_alap_rcp_program{{$}}
# CHECK-COUNT-3: pulse.sync
# CHECK-NOT:     pulse.sync
# CHECK-LABEL: // CASE: sync_alap_rcp_twin{{$}}
# CHECK-COUNT-1: pulse.sync
# CHECK-NOT:     pulse.sync
# CHECK-LABEL: // CASE: sync_alap_rcp_twin_kept{{$}}
# CHECK:         {{pulse\.sync %[[:alnum:]_]+, %[[:alnum:]_]+ : !pulse\.drive_line, !pulse\.drive_line}}

# A kept call: its function loses the coupling-line argument and result,
# each call the operand and the result.
scheduled = native.MLIRPipeline().parse_to_module(KEPT)
scheduled.schedule("asap")
text = scheduled.without_coupling_lines().print()
case("kept_call_not", text)
case("kept_call_function", text)
case("kept_call_count", text)
case("kept_call_starts", text)

# CHECK-LABEL: // CASE: kept_call_not{{$}}
# CHECK-NOT:     coupling
# CHECK-NOT:     pulse.sync
# CHECK-LABEL: // CASE: kept_call_function{{$}}
# CHECK:         func.func private @g(%arg0: f64, %arg1: !pulse.drive_line, %arg2: !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
# CHECK-LABEL: // CASE: kept_call_count{{$}}
# CHECK-COUNT-2: pulse.call @g
# CHECK-NOT:     pulse.call @g
# CHECK-LABEL: // CASE: kept_call_starts{{$}}
# CHECK-NOT:     {{pulse\.call @g\([^)]*\) <\{duration_cycles = 32 : i64, start_cycles = [0-9]+}}
# CHECK:         {{pulse\.call @g\([^)]*\) <\{duration_cycles = 32 : i64, start_cycles = 0[^0-9]}}
# CHECK-NOT:     {{pulse\.call @g\([^)]*\) <\{duration_cycles = 32 : i64, start_cycles = [0-9]+}}
# CHECK:         {{pulse\.call @g\([^)]*\) <\{duration_cycles = 32 : i64, start_cycles = 24[^0-9]}}
# CHECK-NOT:     {{pulse\.call @g\([^)]*\) <\{duration_cycles = 32 : i64, start_cycles = [0-9]+}}

# An op it does not cut is refused by name: the whole message.
module = native.MLIRPipeline().parse_to_module(f"""module attributes {{pulse.coupling_lines}} {{
  func.func @kernel(%q0: !pulse.qudit) {{
    %c = pulse.get_coupling_line %q0 : (!pulse.qudit) -> {_CL}
    %at = pulse.get_current_time %c : {_CL} -> !pulse.timepoint
    %n = pulse.timepoint_to_int %at : !pulse.timepoint -> i64
    return
  }}
}}""")
try:
    module.without_coupling_lines()
except pulse.UnsupportedError as refused:
    case("refused", str(refused))
print("// END: refused")

# CHECK-LABEL: // CASE: refused{{$}}
# CHECK-NEXT:  {{^}}a coupling line or its tone has its time read by pulse.timepoint_to_int, which the program without its coupling lines does not cut yet{{$}}
# CHECK-NEXT:  {{^}}// END: refused{{$}}

# A rolled loop: the period of the last loop the program without its
# coupling lines exports (format /2) is one of the program's loop periods.
for policy in POLICIES:
    for made, program in (
        ("compiled", view.compiled(view.looped, policy)),
        ("loaded", cz.loaded(cz.control_system(coupler_ns=1.5), policy, text=view.LOOPED_MAIN)),
    ):
        twin = backends._without_coupling_lines(program)
        events = twin.export_to_controller(version=2)["events"]
        loops = [e for e in events if e["kind"] == "loop"]
        print(f"// CASE: rolled_{policy}_{made}")
        period = loops[-1]["period_cycles"]
        # A whole number of cycles, as the module writes it.
        print(f"// PERIOD: {int(period) if period == int(period) else period}")
        print(program.mlir())

# CHECK-LABEL: // CASE: rolled_asap_compiled{{$}}
# CHECK-NEXT:  // PERIOD: [[#%d,P:]]{{$}}
# CHECK:       period_cycles = array<i64: [[#P]]>
# CHECK-LABEL: // CASE: rolled_asap_loaded{{$}}
# CHECK-NEXT:  // PERIOD: [[#%d,P:]]{{$}}
# CHECK:       period_cycles = array<i64: [[#P]]>
# CHECK-LABEL: // CASE: rolled_alap_compiled{{$}}
# CHECK-NEXT:  // PERIOD: [[#%d,P:]]{{$}}
# CHECK:       period_cycles = array<i64: [[#P]]>
# CHECK-LABEL: // CASE: rolled_alap_loaded{{$}}
# CHECK-NEXT:  // PERIOD: [[#%d,P:]]{{$}}
# CHECK:       period_cycles = array<i64: [[#P]]>
# CHECK-LABEL: // CASE: rolled_rcp_compiled{{$}}
# CHECK-NEXT:  // PERIOD: [[#%d,P:]]{{$}}
# CHECK:       period_cycles = array<i64: [[#P]]>
# CHECK-LABEL: // CASE: rolled_rcp_loaded{{$}}
# CHECK-NEXT:  // PERIOD: [[#%d,P:]]{{$}}
# CHECK:       period_cycles = array<i64: [[#P]]>
# CHECK-LABEL: // CASE: rolled_alap_rcp_compiled{{$}}
# CHECK-NEXT:  // PERIOD: [[#%d,P:]]{{$}}
# CHECK:       period_cycles = array<i64: [[#P]]>
# CHECK-LABEL: // CASE: rolled_alap_rcp_loaded{{$}}
# CHECK-NEXT:  // PERIOD: [[#%d,P:]]{{$}}
# CHECK:       period_cycles = array<i64: [[#P]]>

# A measured if keeps both arms: the second, which held a pulse on the
# coupling line only, stays, empty.
for policy in POLICIES:
    twin = backends._without_coupling_lines(view.compiled(measured, policy))
    case(f"measured_{policy}", twin.mlir())

# CHECK-LABEL: // CASE: measured_asap{{$}}
# CHECK-COUNT-2: scf.if
# CHECK-NOT:     scf.if
# CHECK-LABEL: // CASE: measured_alap{{$}}
# CHECK-COUNT-2: scf.if
# CHECK-NOT:     scf.if
# CHECK-LABEL: // CASE: measured_rcp{{$}}
# CHECK-COUNT-2: scf.if
# CHECK-NOT:     scf.if
# CHECK-LABEL: // CASE: measured_alap_rcp{{$}}
# CHECK-COUNT-2: scf.if
# CHECK-NOT:     scf.if

# The tone of a coupling line goes with it.
system = pump._system()
program = pulse.compile(pump.gauged, quantum_system=system).lower(
    system.qudits[0], system.qudits[1], 0.3, 1.0e6, 0.2
)
case("pump_program", program.mlir())
case("pump_twin", backends._without_coupling_lines(program).mlir())

# CHECK-LABEL: // CASE: pump_program{{$}}
# CHECK-DAG:   pulse.coupling_tone
# CHECK-DAG:   pulse.followed
# CHECK-LABEL: // CASE: pump_twin{{$}}
# CHECK-NOT:   = pulse.tone{{ }}
# CHECK-NOT:   shift_frequency
