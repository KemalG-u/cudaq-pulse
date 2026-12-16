# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s > %t
# RUN: FileCheck %s < %t
# RUN: FileCheck %s --check-prefix=FOR < %t
# RUN: FileCheck %s --check-prefix=LEAVE < %t
# RUN: FileCheck %s --check-prefix=IF < %t

# A loop that is left while the program runs, read on the module the packed
# program of four kernels builds (before any pass, verified by parsing it):
# the loop is kept as one loop to its bound and left at one place, by
# `pulse.leave_if` on a one-bit flag. Replaces these pytests of
# tests/kernel/test_loop_exit.py: test_the_loop_is_kept_and_left_at_one_place,
# test_the_module_holds_the_op_where_the_round_is_left,
# test_the_flag_is_the_condition_as_one_bit.
#
# The FOR, LEAVE and IF prefixes count `scf.for`, `pulse.leave_if` and
# `scf.if` between a section's CASE and END lines.

import cudaq_pulse as pulse
from cudaq_pulse._native import MLIRPipeline, PulseModuleBuilder
from cudaq_pulse.classical import Link
from cudaq_pulse.kernel.bytecode_bridge import _trace_kernel_with_builder
from cudaq_pulse.kernel.packed_ir_builder import PackedIRBuilder
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, sync

QS = pulse.quantum_system("transmon_surface17")
Q0 = QS.qudits[0]
CS = pulse.ControlSystem(links={"controller": Link(fixed_ns=4, feedback_ns=8, slots=4)})


def module_text(kernel, *args, unroll_threshold=None) -> str:
    """The module *kernel* traces to, before any pass: what ``compile``
    builds from the packed program, verified by parsing it."""
    fn = kernel.__wrapped__
    builder = PackedIRBuilder(name=fn.__name__, clock_ghz=QS.clock_ghz)
    if unroll_threshold is not None:
        builder.unroll_threshold = unroll_threshold
    builder.line_tones = QS._line_tones
    builder.machine = CS._machine
    builder.keeps_left_loops = True
    _trace_kernel_with_builder(fn, builder, args)
    _, freq, readout_freqs = QS._frequency_tables(builder.qudit_count)
    module = PulseModuleBuilder().build_from_packed(
        builder.get_buffer(),
        QS.clock_ghz,
        builder.qudit_count,
        freq,
        name=fn.__name__,
        readout_freqs=readout_freqs,
    )
    text = module.print()
    MLIRPipeline().parse_to_module(text)
    return text


def rolled(budget: int) -> int | None:
    """Threshold 0 (every loop kept) for a loop short enough to be written out."""
    return 0 if budget < 16 else None


def case(name: str) -> None:
    print(f"// CASE: {name}")


def end(name: str) -> None:
    print(f"// END: {name}")


@pulse.classical(max_latency_ns=200, link="controller")
def stop(syndrome: pulse.Bits) -> bool:
    return bool(syndrome[0])


@pulse.classical(max_latency_ns=200, link="controller")
def released() -> bool:
    return False


@pulse.kernel
def prepare_until_heralded(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    half = d.get_calibration(pulse.gates.X90)
    ro = r.get_calibration(pulse.gates.READOUT)
    for _ in range(tries):
        drive(d, half)
        sync(d, r)
        herald = readout(r, ro)
        sync(d, r)
        if not herald:
            break


@pulse.kernel
def reset_until_zero(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    flip = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    for _ in range(tries):
        m = readout(r, ro)
        sync(d, r)
        if not m:
            break
        drive(d, flip)
        sync(d, r)


@pulse.kernel
def rounds_until_released(qudit, budget: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    flip = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    for _ in range(budget):
        drive(d, flip)
        sync(d, r)
        readout(r, ro)
        sync(d, r)
        if released.submit().result():
            break
    drive(d, flip)


@pulse.kernel
def rounds_until_decoder_stops(qudit, budget: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    flip = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    for _ in range(budget):
        drive(d, flip)
        sync(d, r)
        s = readout(r, ro)
        sync(d, r)
        if stop.submit([s]).result():
            break


FOUR = [prepare_until_heralded, reset_until_zero, rounds_until_released, rounds_until_decoder_stops]

# ── The loop is kept, to its bound, and left at one place; no scf.if ──

for budget in (1, 2, 16, 1024):
    for kernel in FOUR:
        name = f"{kernel.__name__} budget={budget}"
        case(name)
        print(module_text(kernel, Q0, budget, unroll_threshold=rolled(budget)))
        end(name)

# CHECK-LABEL: // CASE: prepare_until_heralded budget=1{{$}}
# CHECK:       [[UB:%[a-z0-9_]+]] = arith.constant 1 : index
# CHECK:       scf.for %{{[a-z0-9_]+}} = %{{[a-z0-9_]+}} to [[UB]] step
# FOR-LABEL: // CASE: prepare_until_heralded budget=1
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: prepare_until_heralded budget=1
# LEAVE-LABEL: // CASE: prepare_until_heralded budget=1
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: prepare_until_heralded budget=1
# IF-LABEL: // CASE: prepare_until_heralded budget=1
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: prepare_until_heralded budget=1
# CHECK-LABEL: // CASE: reset_until_zero budget=1{{$}}
# CHECK:       [[UB:%[a-z0-9_]+]] = arith.constant 1 : index
# CHECK:       scf.for %{{[a-z0-9_]+}} = %{{[a-z0-9_]+}} to [[UB]] step
# FOR-LABEL: // CASE: reset_until_zero budget=1
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: reset_until_zero budget=1
# LEAVE-LABEL: // CASE: reset_until_zero budget=1
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: reset_until_zero budget=1
# IF-LABEL: // CASE: reset_until_zero budget=1
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: reset_until_zero budget=1
# CHECK-LABEL: // CASE: rounds_until_released budget=1{{$}}
# CHECK:       [[UB:%[a-z0-9_]+]] = arith.constant 1 : index
# CHECK:       scf.for %{{[a-z0-9_]+}} = %{{[a-z0-9_]+}} to [[UB]] step
# FOR-LABEL: // CASE: rounds_until_released budget=1
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: rounds_until_released budget=1
# LEAVE-LABEL: // CASE: rounds_until_released budget=1
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: rounds_until_released budget=1
# IF-LABEL: // CASE: rounds_until_released budget=1
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: rounds_until_released budget=1
# CHECK-LABEL: // CASE: rounds_until_decoder_stops budget=1{{$}}
# CHECK:       [[UB:%[a-z0-9_]+]] = arith.constant 1 : index
# CHECK:       scf.for %{{[a-z0-9_]+}} = %{{[a-z0-9_]+}} to [[UB]] step
# FOR-LABEL: // CASE: rounds_until_decoder_stops budget=1
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: rounds_until_decoder_stops budget=1
# LEAVE-LABEL: // CASE: rounds_until_decoder_stops budget=1
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: rounds_until_decoder_stops budget=1
# IF-LABEL: // CASE: rounds_until_decoder_stops budget=1
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: rounds_until_decoder_stops budget=1
# CHECK-LABEL: // CASE: prepare_until_heralded budget=2{{$}}
# CHECK:       [[UB:%[a-z0-9_]+]] = arith.constant 2 : index
# CHECK:       scf.for %{{[a-z0-9_]+}} = %{{[a-z0-9_]+}} to [[UB]] step
# FOR-LABEL: // CASE: prepare_until_heralded budget=2
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: prepare_until_heralded budget=2
# LEAVE-LABEL: // CASE: prepare_until_heralded budget=2
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: prepare_until_heralded budget=2
# IF-LABEL: // CASE: prepare_until_heralded budget=2
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: prepare_until_heralded budget=2
# CHECK-LABEL: // CASE: reset_until_zero budget=2{{$}}
# CHECK:       [[UB:%[a-z0-9_]+]] = arith.constant 2 : index
# CHECK:       scf.for %{{[a-z0-9_]+}} = %{{[a-z0-9_]+}} to [[UB]] step
# FOR-LABEL: // CASE: reset_until_zero budget=2
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: reset_until_zero budget=2
# LEAVE-LABEL: // CASE: reset_until_zero budget=2
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: reset_until_zero budget=2
# IF-LABEL: // CASE: reset_until_zero budget=2
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: reset_until_zero budget=2
# CHECK-LABEL: // CASE: rounds_until_released budget=2{{$}}
# CHECK:       [[UB:%[a-z0-9_]+]] = arith.constant 2 : index
# CHECK:       scf.for %{{[a-z0-9_]+}} = %{{[a-z0-9_]+}} to [[UB]] step
# FOR-LABEL: // CASE: rounds_until_released budget=2
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: rounds_until_released budget=2
# LEAVE-LABEL: // CASE: rounds_until_released budget=2
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: rounds_until_released budget=2
# IF-LABEL: // CASE: rounds_until_released budget=2
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: rounds_until_released budget=2
# CHECK-LABEL: // CASE: rounds_until_decoder_stops budget=2{{$}}
# CHECK:       [[UB:%[a-z0-9_]+]] = arith.constant 2 : index
# CHECK:       scf.for %{{[a-z0-9_]+}} = %{{[a-z0-9_]+}} to [[UB]] step
# FOR-LABEL: // CASE: rounds_until_decoder_stops budget=2
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: rounds_until_decoder_stops budget=2
# LEAVE-LABEL: // CASE: rounds_until_decoder_stops budget=2
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: rounds_until_decoder_stops budget=2
# IF-LABEL: // CASE: rounds_until_decoder_stops budget=2
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: rounds_until_decoder_stops budget=2
# CHECK-LABEL: // CASE: prepare_until_heralded budget=16{{$}}
# CHECK:       [[UB:%[a-z0-9_]+]] = arith.constant 16 : index
# CHECK:       scf.for %{{[a-z0-9_]+}} = %{{[a-z0-9_]+}} to [[UB]] step
# FOR-LABEL: // CASE: prepare_until_heralded budget=16
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: prepare_until_heralded budget=16
# LEAVE-LABEL: // CASE: prepare_until_heralded budget=16
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: prepare_until_heralded budget=16
# IF-LABEL: // CASE: prepare_until_heralded budget=16
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: prepare_until_heralded budget=16
# CHECK-LABEL: // CASE: reset_until_zero budget=16{{$}}
# CHECK:       [[UB:%[a-z0-9_]+]] = arith.constant 16 : index
# CHECK:       scf.for %{{[a-z0-9_]+}} = %{{[a-z0-9_]+}} to [[UB]] step
# FOR-LABEL: // CASE: reset_until_zero budget=16
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: reset_until_zero budget=16
# LEAVE-LABEL: // CASE: reset_until_zero budget=16
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: reset_until_zero budget=16
# IF-LABEL: // CASE: reset_until_zero budget=16
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: reset_until_zero budget=16
# CHECK-LABEL: // CASE: rounds_until_released budget=16{{$}}
# CHECK:       [[UB:%[a-z0-9_]+]] = arith.constant 16 : index
# CHECK:       scf.for %{{[a-z0-9_]+}} = %{{[a-z0-9_]+}} to [[UB]] step
# FOR-LABEL: // CASE: rounds_until_released budget=16
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: rounds_until_released budget=16
# LEAVE-LABEL: // CASE: rounds_until_released budget=16
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: rounds_until_released budget=16
# IF-LABEL: // CASE: rounds_until_released budget=16
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: rounds_until_released budget=16
# CHECK-LABEL: // CASE: rounds_until_decoder_stops budget=16{{$}}
# CHECK:       [[UB:%[a-z0-9_]+]] = arith.constant 16 : index
# CHECK:       scf.for %{{[a-z0-9_]+}} = %{{[a-z0-9_]+}} to [[UB]] step
# FOR-LABEL: // CASE: rounds_until_decoder_stops budget=16
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: rounds_until_decoder_stops budget=16
# LEAVE-LABEL: // CASE: rounds_until_decoder_stops budget=16
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: rounds_until_decoder_stops budget=16
# IF-LABEL: // CASE: rounds_until_decoder_stops budget=16
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: rounds_until_decoder_stops budget=16
# CHECK-LABEL: // CASE: prepare_until_heralded budget=1024{{$}}
# CHECK:       [[UB:%[a-z0-9_]+]] = arith.constant 1024 : index
# CHECK:       scf.for %{{[a-z0-9_]+}} = %{{[a-z0-9_]+}} to [[UB]] step
# FOR-LABEL: // CASE: prepare_until_heralded budget=1024
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: prepare_until_heralded budget=1024
# LEAVE-LABEL: // CASE: prepare_until_heralded budget=1024
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: prepare_until_heralded budget=1024
# IF-LABEL: // CASE: prepare_until_heralded budget=1024
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: prepare_until_heralded budget=1024
# CHECK-LABEL: // CASE: reset_until_zero budget=1024{{$}}
# CHECK:       [[UB:%[a-z0-9_]+]] = arith.constant 1024 : index
# CHECK:       scf.for %{{[a-z0-9_]+}} = %{{[a-z0-9_]+}} to [[UB]] step
# FOR-LABEL: // CASE: reset_until_zero budget=1024
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: reset_until_zero budget=1024
# LEAVE-LABEL: // CASE: reset_until_zero budget=1024
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: reset_until_zero budget=1024
# IF-LABEL: // CASE: reset_until_zero budget=1024
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: reset_until_zero budget=1024
# CHECK-LABEL: // CASE: rounds_until_released budget=1024{{$}}
# CHECK:       [[UB:%[a-z0-9_]+]] = arith.constant 1024 : index
# CHECK:       scf.for %{{[a-z0-9_]+}} = %{{[a-z0-9_]+}} to [[UB]] step
# FOR-LABEL: // CASE: rounds_until_released budget=1024
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: rounds_until_released budget=1024
# LEAVE-LABEL: // CASE: rounds_until_released budget=1024
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: rounds_until_released budget=1024
# IF-LABEL: // CASE: rounds_until_released budget=1024
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: rounds_until_released budget=1024
# CHECK-LABEL: // CASE: rounds_until_decoder_stops budget=1024{{$}}
# CHECK:       [[UB:%[a-z0-9_]+]] = arith.constant 1024 : index
# CHECK:       scf.for %{{[a-z0-9_]+}} = %{{[a-z0-9_]+}} to [[UB]] step
# FOR-LABEL: // CASE: rounds_until_decoder_stops budget=1024
# FOR-COUNT-1: {{scf\.for[ (]}}
# FOR-NOT:   {{scf\.for[ (]}}
# FOR:       // END: rounds_until_decoder_stops budget=1024
# LEAVE-LABEL: // CASE: rounds_until_decoder_stops budget=1024
# LEAVE-COUNT-1: pulse.leave_if
# LEAVE-NOT:   pulse.leave_if
# LEAVE:       // END: rounds_until_decoder_stops budget=1024
# IF-LABEL: // CASE: rounds_until_decoder_stops budget=1024
# IF-NOT:   {{scf\.if[ (]}}
# IF:       // END: rounds_until_decoder_stops budget=1024

# ── The module holds the op where the round is left ──

name = "reset_until_zero, the round"
case(name)
print(module_text(reset_until_zero, Q0, 16))
end(name)

# In the round, in this order: the readout, the sync, the flag (is_set,
# xori), the op, then the flip and the sync. The op gives back 5 values and
# takes 6 (the flag and the 5 values the loop carries); the flip takes what
# the op gives back, and the round's end takes 2 of them too.
# CHECK-LABEL: // CASE: reset_until_zero, the round
# CHECK-NOT:   {{pulse.leave_if|scf.yield}}
# CHECK:       scf.for
# CHECK-NOT:   {{ (pulse.readout|pulse.sync|pulse.is_set|arith.xori|pulse.leave_if|pulse.drive) }}
# CHECK:       = pulse.readout
# CHECK-NOT:   {{ (pulse.readout|pulse.sync|pulse.is_set|arith.xori|pulse.leave_if|pulse.drive) }}
# CHECK:       = pulse.sync
# CHECK-NOT:   {{ (pulse.readout|pulse.sync|pulse.is_set|arith.xori|pulse.leave_if|pulse.drive) }}
# CHECK:       = pulse.is_set
# CHECK-NOT:   {{ (pulse.readout|pulse.sync|pulse.is_set|arith.xori|pulse.leave_if|pulse.drive) }}
# CHECK:       = arith.xori
# CHECK-NOT:   {{ (pulse.readout|pulse.sync|pulse.is_set|arith.xori|pulse.leave_if|pulse.drive) }}
# CHECK:       [[L:%[0-9]+]]:5 = pulse.leave_if %{{[^%:]+}}%{{[^%:]+}}%{{[^%:]+}}%{{[^%:]+}}%{{[^%:]+}}%{{[^%:]+}}: !pulse
# CHECK-NOT:   {{ (pulse.readout|pulse.sync|pulse.is_set|arith.xori|pulse.leave_if|pulse.drive) }}
# CHECK:       pulse.drive [[L]]#
# CHECK-NOT:   {{ (pulse.readout|pulse.sync|pulse.is_set|arith.xori|pulse.leave_if|pulse.drive) }}
# CHECK:       = pulse.sync
# CHECK-NOT:   {{ (pulse.readout|pulse.sync|pulse.is_set|arith.xori|pulse.leave_if|pulse.drive) }}
# CHECK:       scf.yield
# CHECK-SAME:  [[L]]#
# CHECK-SAME:  [[L]]#
# CHECK-NOT:   [[L]]#
# CHECK-NOT:   {{pulse.leave_if|scf.yield}}
# CHECK:       // END: reset_until_zero, the round

# ── The flag is the condition as one bit ──

# A measurement that does not hold: one is_set and one xori.
name = "prepare_until_heralded, the flag"
case(name)
print(module_text(prepare_until_heralded, Q0, 16))
end(name)

# CHECK-LABEL: // CASE: prepare_until_heralded, the flag
# CHECK-NOT:   {{pulse.is_set|arith.xori}}
# CHECK:       pulse.is_set
# CHECK-NOT:   {{pulse.is_set|arith.xori}}
# CHECK:       arith.xori
# CHECK-NOT:   {{pulse.is_set|arith.xori}}
# CHECK:       // END: prepare_until_heralded, the flag

# A boolean answer: the flag is what classical.wait gives back, nothing more;
# the link the round sends on is one of the values the loop carries.
name = "rounds_until_released, the flag"
case(name)
print(module_text(rounds_until_released, Q0, 16))
end(name)

# CHECK-LABEL: // CASE: rounds_until_released, the flag
# CHECK-NOT:   {{pulse.is_set|arith.xori|classical.wait|pulse.leave_if}}
# CHECK:       [[F:%[0-9]+]] = classical.wait
# CHECK-NOT:   {{pulse.is_set|arith.xori|classical.wait|pulse.leave_if}}
# CHECK:       pulse.leave_if [[F]], {{.*}}!classical.link
# CHECK-NOT:   {{pulse.is_set|arith.xori|classical.wait|pulse.leave_if}}
# CHECK:       // END: rounds_until_released, the flag
