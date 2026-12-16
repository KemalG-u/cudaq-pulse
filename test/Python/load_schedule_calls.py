# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Functions loaded with load(schedule=), their drives as calls: the calls
# are written out, and loops and run-out tests stay. The programs are those
# of tests/test_load_schedule.py, whose IR checks these replace:
#   test_calls_beside_classical_calls_are_placed_as_their_drives_are
#   test_calls_on_several_controllers_are_placed_as_their_drives_are
#   test_a_loop_that_runs_out_its_budget_is_scheduled_with_calls_in_its_round
#   test_a_sync_a_call_runs_after_an_answer_waited_for_is_listed_as_the_sync_in_place
#   test_calls_in_a_kept_loop_after_an_answer_waited_for_are_placed_as_their_drives_are
#   test_calls_in_rounds_of_rounds_load_under_resource_limits
#   test_a_function_loaded_with_a_schedule_keeps_no_mark_and_no_call
#   test_asap_or_alap_past_a_concurrency_limit_loads_placed_by_the_limits

import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse._native import _cudaq_pulse_native as native
from cudaq_pulse.classical import Link

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._calls_kept_programs import calls_in_rounds_of_rounds  # noqa: E402
from tests.test_load import _links  # noqa: E402
from tests.test_load_schedule import (  # noqa: E402
    CLOCKS,
    POLICIES,
    _a_drive_and_its_sync_as_one_call,
    _answer_crosses_controllers,
    _one_controller,
    _one_drive_at_once,
    _per_controller_link,
    _shared_link,
    _syncs_as_calls,
    compiled_and_text,
    drives_in_a_loop_after_an_answer_waited_for,
    flip_until_zero,
    module_of,
    syncs_after_an_answer,
    two_drives_at_once,
    unscheduled,
    with_calls,
)


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


def slug(value):
    return str(value).replace(".", "_")


# test_calls_beside_classical_calls_are_placed_as_their_drives_are
for policy in POLICIES:
    compiled, text, qudits, machine, controllers = compiled_and_text(_one_controller, policy)
    loaded = pulse.load(
        with_calls(unscheduled(text)),
        entry="main",
        qudits=qudits,
        control_system=machine,
        schedule=policy,
    )
    case(f"beside_{policy}", loaded.mlir())

# test_calls_on_several_controllers_are_placed_as_their_drives_are
for kind in (_shared_link, _per_controller_link, _answer_crosses_controllers):
    for policy in POLICIES:
        _, text, qudits, machine, controllers = compiled_and_text(kind, policy)
        bare = unscheduled(text)
        loaded = pulse.load(
            with_calls(bare), entry="main", qudits=qudits, control_system=machine, schedule=policy
        )
        case(f"several_{kind.__name__.strip('_')}_{policy}", loaded.mlir())

# test_a_loop_that_runs_out_its_budget_is_scheduled_with_calls_in_its_round
system = pulse.quantum_system("transmon_surface17")
for policy in POLICIES:
    compiled = pulse.compile(flip_until_zero, quantum_system=system, schedule=policy).lower(
        system.qudits[0], 6
    )
    case(f"run_out_{policy}_compiled", compiled.mlir())
    text, indices = module_of(compiled, None)
    assert indices == [0]
    calls = with_calls(unscheduled(text))
    case(f"run_out_{policy}_calls", calls)
    loaded = pulse.load(calls, entry="main", qudits=[system.qudits[0]], schedule=policy)
    case(f"run_out_{policy}_loaded", loaded.mlir())
    case(f"run_out_{policy}_loaded_run_out", loaded.mlir())
    module = native.MLIRPipeline().parse_to_module(calls)
    module.schedule(policy)
    module.run_passes(["pulse-verify"])
    kept = module.print()
    for what in ("calls", "loops", "run_out"):
        case(f"run_out_{policy}_kept_{what}", kept)

# test_a_sync_a_call_runs_after_an_answer_waited_for_is_listed_as_the_sync_in_place
machine = _links()
for form in (_syncs_as_calls, _a_drive_and_its_sync_as_one_call):
    for policy in POLICIES:
        compiled = pulse.compile(
            syncs_after_an_answer, quantum_system=system, control_system=machine, schedule=policy
        ).lower(system.qudits[0], system.qudits[2])
        text, indices = module_of(compiled, "host")
        calls = form(unscheduled(text))
        name = f"sync_{form.__name__.strip('_')}_{policy}"
        case(f"{name}_calls", calls)
        loaded = pulse.load(
            calls,
            entry="main",
            qudits=[system.qudits[i] for i in indices],
            control_system=machine,
            schedule=policy,
        )
        case(f"{name}_loaded", loaded.mlir())

# test_calls_in_a_kept_loop_after_an_answer_waited_for_are_placed_as_their_drives_are
machine = pulse.ControlSystem(links={"host": Link(fixed_ns=50, feedback_ns=100, slots=1)})
for policy in POLICIES:
    compiled = pulse.compile(
        drives_in_a_loop_after_an_answer_waited_for,
        quantum_system=system,
        control_system=machine,
        schedule=policy,
    ).lower(system.qudits[0], system.qudits[2])
    text, indices = module_of(compiled, "host")
    case(f"kept_loop_{policy}_compiled", text)
    calls = with_calls(unscheduled(text))
    case(f"kept_loop_{policy}_calls", calls)
    loaded = pulse.load(
        calls,
        entry="main",
        qudits=[system.qudits[i] for i in indices],
        control_system=machine,
        schedule=policy,
    )
    case(f"kept_loop_{policy}_loaded", loaded.mlir())
    case(f"kept_loop_{policy}_loaded_loops", loaded.mlir())

# test_calls_in_rounds_of_rounds_load_under_resource_limits
machine = pulse.ControlSystem(max_concurrent_drives=2, max_concurrent_readouts=1)
for outer in (3, 4, 40):
    for policy in POLICIES:
        loaded = pulse.load(
            calls_in_rounds_of_rounds(outer),
            entry="kernel",
            qudits=system.qudits[:4],
            control_system=machine,
            schedule=policy,
        )
        case(f"rounds_{outer}_{policy}", loaded.mlir())

# test_a_function_loaded_with_a_schedule_keeps_no_mark_and_no_call
for policy in POLICIES:
    compiled, text, qudits, machine, _ = compiled_and_text(_one_controller, policy)
    loaded = pulse.load(
        with_calls(unscheduled(text)),
        entry="main",
        qudits=qudits,
        control_system=machine,
        schedule=policy,
    )
    case(f"no_mark_{policy}_loaded", loaded.mlir())
    case(f"no_mark_{policy}_compiled", compiled.mlir())

# test_asap_or_alap_past_a_concurrency_limit_loads_placed_by_the_limits
for clock_ghz in CLOCKS:
    for calls in (False, True):
        for policy in ("asap", "alap"):
            machine = _one_drive_at_once(1, clock_ghz)
            compiled = pulse.compile(
                two_drives_at_once, quantum_system=system, control_system=machine, schedule=policy
            ).lower(system.qudits[0], system.qudits[2])
            text, indices = module_of(compiled, None)
            text = unscheduled(text)
            loaded = pulse.load(
                with_calls(text) if calls else text,
                entry="main",
                qudits=[system.qudits[i] for i in indices],
                control_system=machine,
                schedule=policy,
            )
            form = "as_calls" if calls else "in_place"
            case(f"past_limit_{slug(clock_ghz)}_{form}_{policy}", loaded.mlir())

# CHECK-LABEL: // CASE: beside_asap{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: beside_alap{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: beside_rcp{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: beside_alap_rcp{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: several_shared_link_asap{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: several_shared_link_alap{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: several_shared_link_rcp{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: several_shared_link_alap_rcp{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: several_per_controller_link_asap{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: several_per_controller_link_alap{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: several_per_controller_link_rcp{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: several_per_controller_link_alap_rcp{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: several_answer_crosses_controllers_asap{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: several_answer_crosses_controllers_alap{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: several_answer_crosses_controllers_rcp{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: several_answer_crosses_controllers_alap_rcp{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: run_out_asap_compiled{{$}}
# CHECK: pulse.run_out
# CHECK-NOT: pulse.run_out

# CHECK-LABEL: // CASE: run_out_asap_calls{{$}}
# CHECK-COUNT-2: pulse.call @gate16
# CHECK-NOT: pulse.call @gate16

# CHECK-LABEL: // CASE: run_out_asap_loaded{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: run_out_asap_loaded_run_out{{$}}
# CHECK: pulse.run_out

# CHECK-LABEL: // CASE: run_out_asap_kept_calls{{$}}
# CHECK-COUNT-2: pulse.call @gate16
# CHECK-NOT: pulse.call @gate16

# CHECK-LABEL: // CASE: run_out_asap_kept_loops{{$}}
# CHECK: scf.for
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: run_out_asap_kept_run_out{{$}}
# CHECK: pulse.run_out
# CHECK-NOT: pulse.run_out

# CHECK-LABEL: // CASE: run_out_alap_compiled{{$}}
# CHECK: pulse.run_out
# CHECK-NOT: pulse.run_out

# CHECK-LABEL: // CASE: run_out_alap_calls{{$}}
# CHECK-COUNT-2: pulse.call @gate16
# CHECK-NOT: pulse.call @gate16

# CHECK-LABEL: // CASE: run_out_alap_loaded{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: run_out_alap_loaded_run_out{{$}}
# CHECK: pulse.run_out

# CHECK-LABEL: // CASE: run_out_alap_kept_calls{{$}}
# CHECK-COUNT-2: pulse.call @gate16
# CHECK-NOT: pulse.call @gate16

# CHECK-LABEL: // CASE: run_out_alap_kept_loops{{$}}
# CHECK: scf.for
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: run_out_alap_kept_run_out{{$}}
# CHECK: pulse.run_out
# CHECK-NOT: pulse.run_out

# CHECK-LABEL: // CASE: run_out_rcp_compiled{{$}}
# CHECK: pulse.run_out
# CHECK-NOT: pulse.run_out

# CHECK-LABEL: // CASE: run_out_rcp_calls{{$}}
# CHECK-COUNT-2: pulse.call @gate16
# CHECK-NOT: pulse.call @gate16

# CHECK-LABEL: // CASE: run_out_rcp_loaded{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: run_out_rcp_loaded_run_out{{$}}
# CHECK: pulse.run_out

# CHECK-LABEL: // CASE: run_out_rcp_kept_calls{{$}}
# CHECK-COUNT-2: pulse.call @gate16
# CHECK-NOT: pulse.call @gate16

# CHECK-LABEL: // CASE: run_out_rcp_kept_loops{{$}}
# CHECK: scf.for
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: run_out_rcp_kept_run_out{{$}}
# CHECK: pulse.run_out
# CHECK-NOT: pulse.run_out

# CHECK-LABEL: // CASE: run_out_alap_rcp_compiled{{$}}
# CHECK: pulse.run_out
# CHECK-NOT: pulse.run_out

# CHECK-LABEL: // CASE: run_out_alap_rcp_calls{{$}}
# CHECK-COUNT-2: pulse.call @gate16
# CHECK-NOT: pulse.call @gate16

# CHECK-LABEL: // CASE: run_out_alap_rcp_loaded{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: run_out_alap_rcp_loaded_run_out{{$}}
# CHECK: pulse.run_out

# CHECK-LABEL: // CASE: run_out_alap_rcp_kept_calls{{$}}
# CHECK-COUNT-2: pulse.call @gate16
# CHECK-NOT: pulse.call @gate16

# CHECK-LABEL: // CASE: run_out_alap_rcp_kept_loops{{$}}
# CHECK: scf.for
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: run_out_alap_rcp_kept_run_out{{$}}
# CHECK: pulse.run_out
# CHECK-NOT: pulse.run_out

# CHECK-LABEL: // CASE: sync_syncs_as_calls_asap_calls{{$}}
# CHECK: pulse.call @

# CHECK-LABEL: // CASE: sync_syncs_as_calls_asap_loaded{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: sync_syncs_as_calls_alap_calls{{$}}
# CHECK: pulse.call @

# CHECK-LABEL: // CASE: sync_syncs_as_calls_alap_loaded{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: sync_syncs_as_calls_rcp_calls{{$}}
# CHECK: pulse.call @

# CHECK-LABEL: // CASE: sync_syncs_as_calls_rcp_loaded{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: sync_syncs_as_calls_alap_rcp_calls{{$}}
# CHECK: pulse.call @

# CHECK-LABEL: // CASE: sync_syncs_as_calls_alap_rcp_loaded{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: sync_a_drive_and_its_sync_as_one_call_asap_calls{{$}}
# CHECK: pulse.call @

# CHECK-LABEL: // CASE: sync_a_drive_and_its_sync_as_one_call_asap_loaded{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: sync_a_drive_and_its_sync_as_one_call_alap_calls{{$}}
# CHECK: pulse.call @

# CHECK-LABEL: // CASE: sync_a_drive_and_its_sync_as_one_call_alap_loaded{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: sync_a_drive_and_its_sync_as_one_call_rcp_calls{{$}}
# CHECK: pulse.call @

# CHECK-LABEL: // CASE: sync_a_drive_and_its_sync_as_one_call_rcp_loaded{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: sync_a_drive_and_its_sync_as_one_call_alap_rcp_calls{{$}}
# CHECK: pulse.call @

# CHECK-LABEL: // CASE: sync_a_drive_and_its_sync_as_one_call_alap_rcp_loaded{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: kept_loop_asap_compiled{{$}}
# CHECK: scf.for
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: kept_loop_asap_calls{{$}}
# CHECK-COUNT-4: pulse.call @gate16
# CHECK-NOT: pulse.call @gate16

# CHECK-LABEL: // CASE: kept_loop_asap_loaded{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: kept_loop_asap_loaded_loops{{$}}
# CHECK: scf.for
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: kept_loop_alap_compiled{{$}}
# CHECK: scf.for
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: kept_loop_alap_calls{{$}}
# CHECK-COUNT-4: pulse.call @gate16
# CHECK-NOT: pulse.call @gate16

# CHECK-LABEL: // CASE: kept_loop_alap_loaded{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: kept_loop_alap_loaded_loops{{$}}
# CHECK: scf.for
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: kept_loop_rcp_compiled{{$}}
# CHECK: scf.for
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: kept_loop_rcp_calls{{$}}
# CHECK-COUNT-4: pulse.call @gate16
# CHECK-NOT: pulse.call @gate16

# CHECK-LABEL: // CASE: kept_loop_rcp_loaded{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: kept_loop_rcp_loaded_loops{{$}}
# CHECK: scf.for
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: kept_loop_alap_rcp_compiled{{$}}
# CHECK: scf.for
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: kept_loop_alap_rcp_calls{{$}}
# CHECK-COUNT-4: pulse.call @gate16
# CHECK-NOT: pulse.call @gate16

# CHECK-LABEL: // CASE: kept_loop_alap_rcp_loaded{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: kept_loop_alap_rcp_loaded_loops{{$}}
# CHECK: scf.for
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: rounds_3_asap{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: rounds_3_alap{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: rounds_3_rcp{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: rounds_3_alap_rcp{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: rounds_4_asap{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: rounds_4_alap{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: rounds_4_rcp{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: rounds_4_alap_rcp{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: rounds_40_asap{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: rounds_40_alap{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: rounds_40_rcp{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: rounds_40_alap_rcp{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: no_mark_asap_loaded{{$}}
# CHECK-NOT: pulse.loaded_entry
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: no_mark_asap_compiled{{$}}
# CHECK-NOT: pulse.loaded_entry
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: no_mark_alap_loaded{{$}}
# CHECK-NOT: pulse.loaded_entry
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: no_mark_alap_compiled{{$}}
# CHECK-NOT: pulse.loaded_entry
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: no_mark_rcp_loaded{{$}}
# CHECK-NOT: pulse.loaded_entry
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: no_mark_rcp_compiled{{$}}
# CHECK-NOT: pulse.loaded_entry
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: no_mark_alap_rcp_loaded{{$}}
# CHECK-NOT: pulse.loaded_entry
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: no_mark_alap_rcp_compiled{{$}}
# CHECK-NOT: pulse.loaded_entry
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: past_limit_0_5_in_place_asap{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: past_limit_0_5_in_place_alap{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: past_limit_0_5_as_calls_asap{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: past_limit_0_5_as_calls_alap{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: past_limit_2_0_in_place_asap{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: past_limit_2_0_in_place_alap{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: past_limit_2_0_as_calls_asap{{$}}
# CHECK-NOT: pulse.call

# CHECK-LABEL: // CASE: past_limit_2_0_as_calls_alap{{$}}
# CHECK-NOT: pulse.call
