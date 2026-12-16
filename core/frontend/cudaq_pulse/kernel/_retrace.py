# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The watch on a kernel traced again to find the line of a value the
compiler rejected (``_RecordFinder.locate``): it stops the trace before the
kernel's host code runs a second time. Loaded when a value is rejected, so
a program that compiles never loads it."""

from __future__ import annotations

import sys
from threading import get_ident
from types import GeneratorType
from typing import Any

from .._errors import _hide
from . import _emitter
from .bytecode_bridge import _trace_kernel_with_builder
from .packed_ir_builder import _ACTING_BUILTINS, _Stop, _trusted

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide


def locate(finder: Any, fn: Any, args: Any) -> bool:
    """Trace *fn* again on *args* with *finder* until the record at its
    ``word``; False if the trace could not be watched for host code, and did
    not run."""
    mon = sys.monitoring
    for tool in (3, 4):
        try:
            mon.use_tool_id(tool, "cudaq_pulse retrace")
            break
        except ValueError:
            continue
    else:
        return False
    seen: dict[Any, bool] = {}
    # Where the emitter calls what the kernel calls.
    on_choice = _emitter.PulseIREmitter._call_on_choice.__code__
    host_sites = {_emitter.PulseIREmitter._dispatch_call.__code__} | {
        c for c in on_choice.co_consts if type(c) is type(on_choice)
    }
    coroutines = 0x20 | 0x80 | 0x100 | 0x200  # generator, coroutine, async
    # The events reach every thread; only this one runs the trace.
    owner = get_ident()

    # The callbacks never return DISABLE: that would outlast this trace
    # for whoever takes the tool id next.
    def on_start(code: Any, offset: int) -> None:
        if get_ident() != owner:
            return
        # A generator is stopped at the call that resumes it: raising in
        # its frame would close it.
        if not code.co_flags & coroutines and not _trusted(code, seen):
            finder._stop_at_host()

    def on_call(code: Any, offset: int, fn: Any, arg0: Any) -> None:
        if get_ident() != owner:
            return
        if type(arg0) is GeneratorType and not _trusted(arg0.gi_code, seen):
            finder._stop_at_host()
        if id(fn) in _ACTING_BUILTINS and code in host_sites:
            finder._stop_at_host()

    events = mon.events
    mon.register_callback(tool, events.PY_START, on_start)
    mon.register_callback(tool, events.CALL, on_call)
    mon.set_events(tool, events.PY_START | events.CALL)
    try:
        _trace_kernel_with_builder(fn, finder, args)
    except _Stop:
        pass
    finally:
        mon.set_events(tool, 0)
        mon.register_callback(tool, events.PY_START, None)
        mon.register_callback(tool, events.CALL, None)
        mon.free_tool_id(tool)
    return True
