# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The errors of a waveform's shape in the units the kernel wrote: a
gaussian_square whose edges do not fit, and a sigma that is not positive,
named in their times when the kernel wrote times. Loaded when a value is
rejected, so a program that compiles never loads it."""

from __future__ import annotations

import math
import re
import sys
from typing import Any

from .._errors import _hide
from .._units import Time
from .ir_builder import CompilationError

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide


def written_call() -> tuple[str, dict[str, Any]] | None:
    """The op the kernel is calling and its attributes as the kernel wrote
    them, before their times became cycles: read from the emitter's frame
    on the stack. ``None`` when no emitter is calling one."""
    from ._emitter import PulseIREmitter

    code = PulseIREmitter._emit_pulse_call.__code__
    frame: Any = sys._getframe(1)
    while frame is not None and frame.f_code is not code:
        frame = frame.f_back
    if frame is None:
        return None
    seen = frame.f_locals
    names = seen.get("attr_names") or ()
    given = seen.get("call_args") or ()
    return seen.get("fname"), dict(zip(names, given[seen.get("value_count", 0) :], strict=False))


def _time_or_cycles(name: str, given: Any, in_cycles: int) -> str:
    if given.__class__ is Time:
        return f"{name} {given} is {in_cycles} cycles"
    return f"{name} {in_cycles} cycles"


def gaussian_square_error(duration: int, width: int) -> CompilationError:
    """The error for a gaussian_square of *duration* and flat-top *width*
    cycles whose edges do not fit: in the units the kernel wrote when it
    wrote either as a time."""
    called = written_call()
    written = called[1] if called is not None and called[0] == "gaussian_square" else {}
    given_duration = written.get("duration")
    given_width = written.get("width")
    if given_duration.__class__ is not Time and given_width.__class__ is not Time:
        if width < 0 or width >= duration:
            message = (
                "gaussian_square width must satisfy "
                f"0 <= width < duration, got {width} and {duration}"
            )
        else:
            message = (
                "gaussian_square requires duration - width to be "
                "even so its two edges have equal integer length"
            )
        return CompilationError(message, code="invalid_waveform")
    width_text = _time_or_cycles("width", given_width, width)
    duration_text = _time_or_cycles("duration", given_duration, duration)
    if width < 0 or width >= duration:
        rule = (
            "the flat top cannot be negative"
            if width < 0
            else "the flat top must be shorter than the duration"
        )
        message = f"gaussian_square(): {width_text} and {duration_text}; {rule}"
    else:
        message = (
            f"gaussian_square(): {duration_text} less {width_text} leaves "
            f"{duration - width} cycles, which do not split into two equal edges; "
            "make duration - width even"
        )
    return CompilationError(message, code="invalid_waveform")


# The extension's error for a literal sigma that is not positive.
_SIGMA_REJECTED = re.compile(
    r"(gaussian|drag|tanh_ramp|gaussian_square) sigma must be positive, got (.+)"
)


def sigma_message(message: str, written: tuple[str, dict[str, Any]] | None) -> str:
    """*message*, the extension's for a sigma that is not positive, in the
    units the kernel wrote when *written* (``written_call()`` at the
    rejected op) gives that sigma as a time; else *message*."""
    found = _SIGMA_REJECTED.fullmatch(message)
    if found is None or written is None or written[0] != found[1]:
        return message
    sigma = written[1].get("sigma")
    try:
        cycles = float(found[2])
    except ValueError:
        return message
    if sigma.__class__ is not Time or not math.isfinite(cycles):
        return message
    return f"{found[1]}(): sigma {sigma} is {cycles:g} cycles; sigma must be positive"
