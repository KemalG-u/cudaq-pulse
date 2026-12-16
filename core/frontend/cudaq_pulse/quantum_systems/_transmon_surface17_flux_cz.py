# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The text of ``transmon.transmon_surface17_flux_cz()``: the flux CZ of a
``transmon_surface17`` pair as one calibration definition, read only when
that function is first called."""

from .._errors import _hide

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

# Written at plateaus of 51 cycles, transition sections of 2, ramps of 32 and
# buffers of 8: a load times it for the lengths a call passes. A ramp is a
# tanh of 8 sigmas over its length, and the ramp down is the ramp up less
# its top. Its first sample is still at the top, so the second plateau is one
# cycle shorter than the first, and the pulse integrates to zero.
DEFINITION = """module attributes {pulse.coupling_lines} {
  func.func @cz(%amplitude: f64, %transition: f64, %park: f64, %phase_aux: f64,
      %phase_data: f64, %plateau: i64, %step: i64, %ramp: i64, %buffer: i64,
      %aux: !pulse.qudit, %data: !pulse.qudit)
          attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %zero = arith.constant 0.0 : f64
    %sigmas = arith.constant 8.0 : f64
    %one = arith.constant 1 : i64
    %second = arith.subi %plateau, %one : i64
    %held = arith.addi %plateau, %step : i64
    %held_second = arith.addi %second, %step : i64
    %half_ramped = arith.addi %held, %ramp : i64
    %half = arith.addi %half_ramped, %buffer : i64
    %twice = arith.addi %half, %half : i64
    %whole = arith.subi %twice, %one : i64
    %buffer_time = pulse.duration_from_int %buffer : (i64) -> !pulse.duration
    %whole_time = pulse.duration_from_int %whole : (i64) -> !pulse.duration
    %ramp_f = arith.sitofp %ramp : i64 to f64
    %sigma = arith.divf %ramp_f, %sigmas : f64
    %da, %ta = pulse.get_drive_line %aux
        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %dd, %td = pulse.get_drive_line %data
        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %fa = pulse.get_coupling_line %aux : (!pulse.qudit) -> !pulse.coupling_line
    %fd = pulse.get_coupling_line %data : (!pulse.qudit) -> !pulse.coupling_line
    %minus_amplitude = arith.negf %amplitude : f64
    %minus_transition = arith.negf %transition : f64
    %minus_park = arith.negf %park : f64
    %rise = pulse.tanh_ramp %ramp, %amplitude, %sigma : i64, f64, f64 -> !pulse.waveform
    %top = pulse.square %ramp, %amplitude, %zero : i64, f64, f64 -> !pulse.waveform
    %fall = pulse.sub %rise, %top : !pulse.waveform
    %up = pulse.square %plateau, %amplitude, %zero : i64, f64, f64 -> !pulse.waveform
    %mid_up = pulse.square %step, %transition, %zero : i64, f64, f64 -> !pulse.waveform
    %mid_down = pulse.square %step, %minus_transition, %zero
        : i64, f64, f64 -> !pulse.waveform
    %down = pulse.square %second, %minus_amplitude, %zero
        : i64, f64, f64 -> !pulse.waveform
    %park_rise = pulse.tanh_ramp %ramp, %park, %sigma : i64, f64, f64 -> !pulse.waveform
    %park_top = pulse.square %ramp, %park, %zero : i64, f64, f64 -> !pulse.waveform
    %park_fall = pulse.sub %park_rise, %park_top : !pulse.waveform
    %park_up = pulse.square %held, %park, %zero : i64, f64, f64 -> !pulse.waveform
    %park_down = pulse.square %held_second, %minus_park, %zero : i64, f64, f64 -> !pulse.waveform
    %fd1 = pulse.wait %fd, %buffer_time
        <{duration_cycles = 8 : i64, start_cycles = 0 : i64}>
        : (!pulse.coupling_line, !pulse.duration) -> !pulse.coupling_line
    %fd2 = pulse.drive_baseband %fd1, %rise
        <{duration_cycles = 32 : i64, start_cycles = 8 : i64}>
        : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %fd3 = pulse.drive_baseband %fd2, %up
        <{duration_cycles = 51 : i64, start_cycles = 40 : i64}>
        : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %fd4 = pulse.drive_baseband %fd3, %mid_up
        <{duration_cycles = 2 : i64, start_cycles = 91 : i64}>
        : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %fd5 = pulse.drive_baseband %fd4, %mid_down
        <{duration_cycles = 2 : i64, start_cycles = 93 : i64}>
        : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %fd6 = pulse.drive_baseband %fd5, %down
        <{duration_cycles = 50 : i64, start_cycles = 95 : i64}>
        : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %fd7 = pulse.drive_baseband %fd6, %fall
        <{duration_cycles = 32 : i64, start_cycles = 145 : i64}>
        : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %fd8 = pulse.wait %fd7, %buffer_time
        <{duration_cycles = 8 : i64, start_cycles = 177 : i64}>
        : (!pulse.coupling_line, !pulse.duration) -> !pulse.coupling_line
    %fa1 = pulse.wait %fa, %buffer_time
        <{duration_cycles = 8 : i64, start_cycles = 0 : i64}>
        : (!pulse.coupling_line, !pulse.duration) -> !pulse.coupling_line
    %fa2 = pulse.drive_baseband %fa1, %park_rise
        <{duration_cycles = 32 : i64, start_cycles = 8 : i64}>
        : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %fa3 = pulse.drive_baseband %fa2, %park_up
        <{duration_cycles = 53 : i64, start_cycles = 40 : i64}>
        : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %fa4 = pulse.drive_baseband %fa3, %park_down
        <{duration_cycles = 52 : i64, start_cycles = 93 : i64}>
        : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %fa5 = pulse.drive_baseband %fa4, %park_fall
        <{duration_cycles = 32 : i64, start_cycles = 145 : i64}>
        : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %fa6 = pulse.wait %fa5, %buffer_time
        <{duration_cycles = 8 : i64, start_cycles = 177 : i64}>
        : (!pulse.coupling_line, !pulse.duration) -> !pulse.coupling_line
    %da1 = pulse.wait %da, %whole_time
        <{duration_cycles = 185 : i64, start_cycles = 0 : i64}>
        : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %dd1 = pulse.wait %dd, %whole_time
        <{duration_cycles = 185 : i64, start_cycles = 0 : i64}>
        : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %ta1 = pulse.shift_phase %ta, %phase_aux
        <{duration_cycles = 0 : i64, start_cycles = 185 : i64}>
        : !pulse.tone, f64 -> !pulse.tone
    %td1 = pulse.shift_phase %td, %phase_data
        <{duration_cycles = 0 : i64, start_cycles = 185 : i64}>
        : !pulse.tone, f64 -> !pulse.tone
    return
  }
}"""
