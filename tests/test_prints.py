# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What ``print(x)`` and ``repr(x)`` show for the public types.

The repr is one line: what the object is and its defining numbers, or the
constructor call for a value built from one. ``print`` (``str``) is the
multi-line view: a drawing for programs, quantum and control systems,
simulation and emulation results, maps and waveforms, a few unit-scaled
lines for everything else. The format spec sets the width, ASCII and no
line cap (``f"{x:ascii,full,120}"``); the drawings themselves are kept as
golden text by test_print_goldens.py.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import os
import subprocess
import sys
import time
from pathlib import Path

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse import InvalidValueError
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, square, sync, wait

from tests import _print_cases as cases
from tests.test_api_docs import PUBLIC_MODULES

_ROOT = str(Path(__file__).resolve().parents[1])


def _public_classes() -> list[tuple[str, type]]:
    found: dict[int, tuple[str, type]] = {}
    for module in PUBLIC_MODULES:
        mod = importlib.import_module(module)
        for name in mod.__all__:
            value = getattr(mod, name)
            if inspect.isclass(value) and id(value) not in found:
                found[id(value)] = (f"{module}.{name}", value)
    return sorted(found.values(), key=lambda item: item[0])


def _owner(cls: type, name: str) -> type:
    return next(k for k in cls.__mro__ if name in k.__dict__)


@pytest.mark.level0
def test_a_program_prints_one_line_for_repr_and_a_timeline_for_print():
    program = cases.rabi()
    assert (
        repr(program) == "<ScheduledKernel rabi_with_readout on transmon_surface17: 1 qudit, 7 ops>"
    )
    text = format(program, "unicode,100")
    assert text.splitlines()[0].startswith("rabi_with_readout on transmon_surface17")
    assert "D1 drive   L0" in text and "D1 readout L1" in text
    assert "1 pulse, 500 ns busy" in text
    assert str(program) == format(program, "")


@pulse.kernel
def _settle(q, t: float):
    d = get_drive_line(q)
    drive(d, square(40, 0.2))
    wait(d, t)
    drive(d, square(40, 0.2))


def test_a_program_checked_per_call_keeps_its_kernel_name():
    # A float wait under a control system: each call is checked by the
    # controller (_CheckedPerCall), a program object made after the compile.
    qs = cases.system_with_control()
    lowered = pulse.compile(_settle, quantum_system=qs).lower(qs.qudits[0], 100.0)
    assert type(lowered.generic).__name__ == "_CheckedPerCall"
    assert repr(lowered.generic) == (
        "<ScheduledKernel _settle on transmon_surface17: 1 qudit, 6 ops, parameters t>"
    )
    assert repr(lowered) == "<ScheduledKernel _settle on transmon_surface17: 1 qudit, 6 ops>"


def test_every_public_type_has_its_own_repr_and_str():
    missing = []
    for name, cls in _public_classes():
        if (
            getattr(cls, "_is_protocol", False)
            or cls.__module__ == "typing"
            or issubclass(cls, BaseException)
        ):
            continue  # a protocol or type alias has no instances; an error prints its message
        if _owner(cls, "__repr__") is object:
            missing.append(f"{name}: repr")
        if _owner(cls, "__str__") is object and _owner(cls, "__repr__") is object:
            missing.append(f"{name}: str")
    assert missing == []


def _instances() -> dict[str, object]:
    qs = cases.surface17()
    program = cases.reset()
    control = cases.control_system()
    simulation = pulse.simulate(program, readout="model", shots_count=50, seed=1)
    return {
        "QuantumSystem": qs,
        "Qudit": qs.qudits[0],
        "Register": qs.qudits[0:4],
        "PhysicalQudit": qs.physical_qudits[0],
        "Coupling": qs.couplings[0],
        "Calibration": qs.calibration,
        "DragPulse": qs.qudits[0].get_calibration(pulse.gates.X),
        "Kernel": cases.active_reset,
        "CompiledKernel": pulse.compile(cases.active_reset),
        "ScheduledKernel": program,
        "schedule": program.schedule,
        "ScheduledEvent": program.schedule[0],
        "Detail": program.detail(),
        "Pulse": program.detail().events[0],
        "CompileMetrics": program.metrics,
        "Timing": program.timing,
        "UsageReport": program.controller_usage,
        "Controller": control.controllers[0],
        "Link": control.links["feedback"],
        "ControlSystem": control,
        "SimulationResult": simulation,
        "Branch": simulation.branches[0],
        "Measurement": simulation.measurements[0],
        "KernelMap": cases.kernel_map(),
        "Offset": pulse.quantum_systems.Offset(1.5e8),
        "Event": pulse.Event.DRIVE,
        "Capability": pulse.Capability.DRIVE,
    }


def test_no_print_or_repr_shows_a_memory_address_and_each_repr_is_one_line():
    for what, obj in _instances().items():
        shown, text = repr(obj), str(obj)
        assert " at 0x" not in shown and " at 0x" not in text, what
        assert "\n" not in shown, what
        if shown.startswith("<"):
            assert len(shown) <= 120, (what, shown)
        assert len(text.splitlines()) <= 61, what


def test_drive_says_drive_and_keeps_its_exported_value():
    for member in (pulse.Event.DRIVE, pulse.Capability.DRIVE):
        assert str(member) == "drive" and f"{member}" == "drive"
        assert member.value == "play"
        assert repr(member).endswith(".DRIVE: 'play'>")
    assert not hasattr(pulse.Event, "PLAY") and not hasattr(pulse.Capability, "PLAY")


@pytest.mark.level0
def test_a_branch_reports_what_the_program_read_beside_the_true_levels():
    result = pulse.simulate(cases.reset(), readout="model")
    misread = [b for b in result.branches if b.outcomes != b.levels]
    assert misread, "the readout model misreads some branches"
    assert all(len(b.outcomes) == len(b.levels) for b in result.branches)
    text = str(result)
    assert "misread" in text
    perfect = pulse.simulate(cases.reset())
    assert all(b.outcomes == b.levels for b in perfect.branches)
    assert "outcomes" not in repr(perfect.branches[0])


def test_the_format_spec_sets_width_characters_and_the_line_cap():
    qs = cases.surface17()
    narrow = format(qs, "unicode,60")
    assert max(len(line) for line in narrow.splitlines()) <= 60
    assert format(qs, "unicode,10") == narrow  # widths clamp to 60..160
    wide = format(qs, "unicode,500")
    assert max(len(line) for line in wide.splitlines()) <= 160
    assert format(qs, "ascii").isascii()
    assert format(qs, "ascii,full,120") == format(qs, "120,full,ascii")
    with pytest.raises(InvalidValueError, match="unknown format spec 'bogus'"):
        format(qs, "bogus")
    many = pulse.systems.transmon_lattice(2000).qudits
    capped = str(many).splitlines()
    assert len(capped) <= 61
    assert len(format(many, "full").splitlines()) > len(capped)


def test_ascii_is_chosen_by_the_environment_and_by_a_stream_that_cannot_encode(monkeypatch):
    qs = cases.surface17()
    monkeypatch.setenv("CUDAQ_PULSE_ASCII", "1")
    assert str(qs).isascii()
    monkeypatch.setenv("CUDAQ_PULSE_ASCII", "0")

    class Latin1:
        encoding = "latin-1"

        def isatty(self) -> bool:
            return False

    monkeypatch.setattr(sys, "stdout", Latin1())
    assert str(qs).isascii()


def test_a_notebook_shows_the_same_text_as_print():
    program = cases.reset()

    class Printer:
        def __init__(self) -> None:
            self.parts: list[str] = []

        def text(self, part: str) -> None:
            self.parts.append(part)

    printer = Printer()
    program._repr_pretty_(printer, False)
    assert "".join(printer.parts) == str(program)


def test_a_hundred_qudits_for_1e8_rounds_print_fast_and_short():
    program = cases.hundred_qudits()
    str(cases.rabi())  # the rendering module loads on the first print
    best = float("inf")
    for _ in range(3):
        start = time.perf_counter()
        text = str(program)
        best = min(best, time.perf_counter() - start)
    assert best < 0.050, f"{best * 1e3:.1f} ms"
    assert len(text.splitlines()) <= 60
    schedule = program.schedule  # lazy: its events are made when read
    start = time.perf_counter()
    assert len(str(schedule).splitlines()) <= 60
    assert time.perf_counter() - start < 0.050
    assert "100,000,000" in text and "Q0–Q99" in text


def test_edge_cases_print_without_raising():
    qs = cases.surface17()

    @pulse.kernel
    def nothing(q):
        get_drive_line(q)

    empty = nothing.lower(qs.qudits[0])
    assert "nothing is scheduled" in str(empty)
    assert str(empty.detail()) and str(empty.schedule)
    assert "0 readouts" in repr(pulse.simulate(empty))
    assert "no controllers listed" in str(pulse.ControlSystem())
    from cudaq_pulse import _text

    style = _text.style("unicode,80", None)
    assert "nan" in "\n".join(_text._matrix(np.full((2, 2), np.nan), style, "rho"))
    assert _text.bar(float("nan"), 10, style) and _text.spark([], 8, style) == ""

    @pulse.kernel
    def measure(q):
        d, r = get_drive_line(q), get_readout_line(q)
        drive(d, square(40, 0.2))
        sync(d, r)
        readout(r, square(400, 0.05))

    result = pulse.simulate(measure.lower(qs.qudits[0]))
    assert "no shots" in str(result)


def test_import_and_compile_do_not_load_the_rendering_module(tmp_path):
    script = tmp_path / "probe.py"
    script.write_text(
        "import sys\n"
        "import cudaq_pulse as p\n"
        "from cudaq_pulse.ops import drive, get_drive_line, square\n"
        "@p.kernel\n"
        "def k(q):\n"
        "    drive(get_drive_line(q), square(40, 0.1))\n"
        "qs = p.quantum_system('transmon_surface17')\n"
        "low = p.compile(k).lower(qs.qudits[0])\n"
        "before = 'cudaq_pulse._text' in sys.modules\n"
        "str(low)\n"
        "print([before, 'cudaq_pulse._text' in sys.modules])\n"
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([_ROOT, os.environ.get("PYTHONPATH", "")]))
    result = subprocess.run(
        [sys.executable, str(script)], env=env, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert ast.literal_eval(result.stdout.strip().splitlines()[-1]) == [False, True]


@pulse.classical(min_latency_ns=3000, nominal_latency_ns=3500, max_latency_ns=4500, link="gpu")
def _decode(syndrome: pulse.Bits) -> bool:
    return bool(syndrome[0])


@pulse.kernel
def _decoded_feed_forward(qudit):
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    m = readout(readout_line, square(400 * pulse.ns, 0.05))
    in_time, correction = _decode.submit([m]).result(timeout=4 * pulse.us)
    sync(drive_line, readout_line)
    if in_time:
        if correction:
            drive(drive_line, square(20 * pulse.ns, 0.157))


def test_an_emulation_prints_its_answer_latencies_against_the_budget():
    from cudaq_pulse.classical import emulation

    control = pulse.ControlSystem(
        links={"gpu": pulse.Link(fixed_ns=100, bytes_per_ns=10, feedback_ns=50)}
    )
    qs = pulse.quantum_system("transmon_surface17", control_system=control)
    program = pulse.compile(_decoded_feed_forward, quantum_system=qs).lower(qs.qudits[0])
    run = emulation.emulate(
        program,
        shots_count=200,
        transport=emulation.Transport(fixed_ns=1500, jitter_ns=300),
        service_time="none",
        seed=1,
    )
    text = format(run, "unicode,100")
    lines = text.splitlines()
    assert lines[0].startswith("EmulationResult · 200 shots · 200 calls")
    assert lines[1].startswith("answer latency, budget")
    assert sum("budget" in line for line in lines) == 2  # the head and its bin
    assert lines[-1].lstrip().startswith("median")
    assert "\n" not in repr(run) and " at 0x" not in repr(run)


class _Rows(np.ndarray):
    """Records that note each read."""

    reads: list[object] = []

    def __getitem__(self, key: object) -> object:
        type(self).reads.append(key)
        return np.asarray(super().__getitem__(key))


class _Branches(list):
    """Branches that note each read and refuse to be walked whole."""

    reads: list[object] = []

    def __getitem__(self, key: object) -> object:
        type(self).reads.append(key)
        return super().__getitem__(key)

    def __iter__(self):  # type: ignore[no-untyped-def]
        raise AssertionError("a print walked every branch")


def test_a_million_shots_print_from_a_bounded_number_of_them():
    import dataclasses

    from cudaq_pulse import _text
    from cudaq_pulse.classical import emulation

    shots = 1_000_000
    base = pulse.simulate(cases.reset(), shots_count=8)
    width = len(base.measurements)
    rows = np.zeros((shots, width), dtype=np.int64)
    rows[_text._SHOTS :] = 7  # a level only the rows past the bound hold
    records = rows.view(_Rows)
    branch = base.branches[0]
    branches = _Branches([type(branch)(branch.levels, 1e-6)] * shots)
    branches[_text._SHOTS + 1] = type(branch)((5,) * width, 0.5)
    result = dataclasses.replace(base, records=records, branches=branches)
    _Rows.reads.clear()
    _Branches.reads.clear()
    start = time.perf_counter()
    text = format(result, "unicode,100")
    took = time.perf_counter() - start
    assert all(
        isinstance(key, slice) and key.stop is not None and key.stop <= _text._SHOTS
        for key in _Rows.reads
    ), _Rows.reads
    assert _Branches.reads == [slice(None, _text._SHOTS)], _Branches.reads
    assert "  7 " not in text and "(5," not in text
    assert f"of the first {_text._SHOTS:,}" in text and "1,000,000" in text
    assert f"(the likeliest of the first {_text._SHOTS:,} of 1,000,000)" in text
    assert "more of those read" in text
    assert took < 2.0, f"{took:.2f} s"

    # An emulation's calls: those of the first _CALLS shots are read.
    trace = emulation.CallTrace.__new__(emulation.CallTrace)
    vars(trace).update(latency_ns=100.0, budget_ns=500.0, in_time=True)

    class _Shots(list):
        reads: list[object] = []

        def __getitem__(self, key: object) -> object:
            type(self).reads.append(key)
            return super().__getitem__(key)

        def __iter__(self):  # type: ignore[no-untyped-def]
            raise AssertionError("a print walked every shot")

    run = emulation.EmulationResult(calls=_Shots([[trace]] * shots), wall_s=1.0)
    text = format(run, "unicode,100")
    assert _Shots.reads == [slice(None, _text._CALLS)], _Shots.reads
    assert f"{_text._CALLS:,} calls in the first {_text._CALLS:,} shots" in text
