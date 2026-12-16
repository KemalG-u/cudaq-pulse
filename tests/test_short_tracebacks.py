# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A PulseError that leaves a public call shows the caller's own lines:
cudaq-pulse's are left out, and so is the error that caused it when its
message says the same, unless CUDAQ_PULSE_TRACEBACK=full. Any other error
keeps every line."""

import os
import pickle
import subprocess
import sys
import textwrap

import cudaq_pulse as pulse
import pytest

# A kernel that reads a calibration its qudit does not publish: the error is
# raised deep in the calibration lookup, and the tracer raises it again as a
# CompilationError naming the kernel line.
_MISSING_CALIBRATION = textwrap.dedent(
    """
    import cudaq_pulse as pulse

    system = pulse.quantum_system("cat_chain:1")


    @pulse.kernel
    def my_first_kernel(q):
        d0 = get_drive_line(q)
        drive(d0, d0.get_calibration(pulse.gates.X))


    print(my_first_kernel(system.qudits[0]))
    """
)


@pytest.fixture(autouse=True)
def _short_tracebacks(monkeypatch):
    # The suite keeps every line (tests/conftest.py); these tests do not.
    monkeypatch.delenv("CUDAQ_PULSE_TRACEBACK", raising=False)


def _stderr(tmp_path, code, **env):
    # From a file, so that the traceback shows the script's lines.
    script = tmp_path / "my_first_program.py"
    script.write_text(code)
    environment = {k: v for k, v in os.environ.items() if k != "CUDAQ_PULSE_TRACEBACK"}
    environment.update(env)
    out = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, env=environment
    )
    assert out.returncode == 1, out.stderr
    return out.stderr


def _our_lines(stderr):
    package = os.path.dirname(pulse.__file__)
    return [line for line in stderr.splitlines() if package in line]


def test_an_error_of_the_caller_s_code_shows_the_caller_s_lines(tmp_path):
    stderr = _stderr(tmp_path, _MISSING_CALIBRATION)
    assert _our_lines(stderr) == []
    assert "direct cause" not in stderr
    assert "During handling" not in stderr
    assert stderr.count("Traceback (most recent call last):") == 1
    assert "print(my_first_kernel(system.qudits[0]))" in stderr
    assert (
        "cudaq_pulse.CompilationError: qudit 0 (C0) publishes no pulse.gates.X calibration"
        in stderr
    )
    # The kernel line, and how to see everything.
    assert "while tracing the kernel:" in stderr
    assert "drive(d0, d0.get_calibration(pulse.gates.X))" in stderr
    assert "CUDAQ_PULSE_TRACEBACK=full" in stderr


def test_full_keeps_every_line_and_the_cause(tmp_path):
    stderr = _stderr(tmp_path, _MISSING_CALIBRATION, CUDAQ_PULSE_TRACEBACK="full")
    lines = _our_lines(stderr)
    assert any("_kernel.py" in line for line in lines)
    assert any("_line_calibration.py" in line for line in lines)
    assert "direct cause" in stderr
    assert "cudaq_pulse.NotFoundError" in stderr


def test_a_bug_keeps_its_lines(tmp_path):
    # A TypeError from cudaq-pulse's own code, the kind a bug raises: it is
    # not a PulseError, and its traceback stays whole.
    code = textwrap.dedent(
        """
        import cudaq_pulse as pulse
        from cudaq_pulse.kernel import _kernel

        exec("def _execute(*args):\\n    raise TypeError('a bug')\\n", vars(_kernel))


        @pulse.kernel
        def k(q):
            wait(get_drive_line(q), 8)


        k(pulse.quantum_system("cat_chain:1").qudits[0])
        """
    )
    stderr = _stderr(tmp_path, code)
    assert any("_kernel.py" in line for line in _our_lines(stderr))
    assert "TypeError: a bug" in stderr
    assert "CUDAQ_PULSE_TRACEBACK" not in stderr


def test_a_shortened_error_pickles_by_its_public_name():
    @pulse.kernel
    def k(q):
        d0 = get_drive_line(q)
        drive(d0, d0.get_calibration(pulse.gates.X))

    with pytest.raises(pulse.CompilationError) as caught:
        k(pulse.quantum_system("cat_chain:1").qudits[0])
    error = caught.value
    assert error.__cause__ is None and error.__suppress_context__
    assert type(error).__module__ == "cudaq_pulse"
    data = pickle.dumps(error)
    assert b"cudaq_pulse._errors" not in data
    back = pickle.loads(data)
    assert type(back) is pulse.CompilationError
    assert str(back) == str(error)
    assert back.__notes__ == error.__notes__
    assert back.code == error.code


def _ours(error):
    """The traceback entries of *error* in cudaq-pulse's own code."""
    tb, found = error.__traceback__, []
    while tb is not None:
        if tb.tb_frame.f_globals["__name__"].startswith("cudaq_pulse"):
            found.append(tb.tb_frame.f_code.co_name)
        tb = tb.tb_next
    return found


def _raising_execute(monkeypatch, source):
    """Make a kernel call's run raise from cudaq-pulse's own code: *source*
    defines ``_execute`` in the module that calls it."""
    from cudaq_pulse.kernel import _kernel

    namespace = {**vars(_kernel), "pulse": pulse}
    exec(textwrap.dedent(source), namespace)
    monkeypatch.setattr(_kernel, "_execute", namespace["_execute"])


@pulse.kernel
def _waits(q):
    wait(get_drive_line(q), 8)


def _note_count(error):
    return sum("CUDAQ_PULSE_TRACEBACK=full" in note for note in getattr(error, "__notes__", ()))


def test_an_error_through_two_public_calls_gets_one_note():
    # simulate lowers the kernel: the error leaves lower(), then simulate().
    @pulse.kernel
    def k(q):
        d0 = get_drive_line(q)
        drive(d0, d0.get_calibration(pulse.gates.X))

    with pytest.raises(pulse.CompilationError) as caught:
        pulse.simulate(k, pulse.quantum_system("cat_chain:1").qudits[0])
    assert _note_count(caught.value) == 1
    assert _ours(caught.value) == []


def test_a_pulse_error_the_caller_s_factory_raises_keeps_the_caller_s_lines():
    def refusing_factory(argument):
        raise pulse.InvalidValueError("my factory refuses " + str(argument))

    pulse.systems.register_quantum_system("refusing_factory_tb", refusing_factory)
    with pytest.raises(pulse.InvalidValueError) as caught:
        pulse.quantum_system("refusing_factory_tb:3")
    names = []
    tb = caught.value.__traceback__
    while tb is not None:
        names.append(tb.tb_frame.f_code.co_name)
        tb = tb.tb_next
    assert "refusing_factory" in names
    assert _ours(caught.value) == []


def _caused(monkeypatch, outer, inner="no table for the readout", kind="NotFoundError"):
    """The ExecutionError *outer* that a kernel call raises from a *kind*
    with the message *inner*, both raised in cudaq-pulse's own code."""
    _raising_execute(
        monkeypatch,
        f"""
        def _inner():
            raise pulse.{kind}({inner!r})

        def _execute(*args):
            try:
                _inner()
            except pulse.{kind} as error:
                raise pulse.ExecutionError({outer!r}) from error
        """,
    )
    with pytest.raises(pulse.ExecutionError) as caught:
        _waits(pulse.quantum_system("cat_chain:1").qudits[0])
    return caught.value


@pytest.mark.parametrize(
    "outer",
    [
        "the shot could not run",
        # In the middle only: a message that merely mentions it.
        "the shot could not run: no table for the readout, so it stopped",
    ],
    ids=["not-repeated", "in-the-middle"],
)
def test_a_cause_whose_message_is_not_repeated_stays_without_our_lines(monkeypatch, outer):
    error = _caused(monkeypatch, outer)
    cause = error.__cause__
    assert isinstance(cause, pulse.NotFoundError)
    assert _ours(error) == [] and _ours(cause) == []


@pytest.mark.parametrize(
    "outer",
    [
        "no table for the readout; load one first",
        "the shot could not run: no table for the readout",
    ],
    ids=["begins", "ends"],
)
def test_a_cause_whose_message_begins_or_ends_the_outer_one_is_dropped(monkeypatch, outer):
    error = _caused(monkeypatch, outer)
    assert error.__cause__ is None and error.__suppress_context__
    assert _ours(error) == []


def test_a_cause_that_is_an_internal_error_keeps_every_line(monkeypatch):
    # Repeated, yet kept whole: a bug's report needs its lines.
    error = _caused(monkeypatch, "a check failed", inner="a check failed", kind="InternalError")
    cause = error.__cause__
    assert isinstance(cause, pulse.InternalError)
    assert "_inner" in _ours(cause) and "_execute" in _ours(cause)


def test_an_internal_error_keeps_every_line(monkeypatch):
    _raising_execute(
        monkeypatch,
        """
        def _execute(*args):
            raise pulse.InternalError("a check failed")
        """,
    )
    with pytest.raises(pulse.InternalError) as caught:
        _waits(pulse.quantum_system("cat_chain:1").qudits[0])
    assert "_execute" in _ours(caught.value) and "__call__" in _ours(caught.value)
    assert _note_count(caught.value) == 0


def _shown_by_pytest(error):
    """The names of cudaq-pulse's functions whose lines pytest shows in
    *error*'s traceback."""
    from _pytest._code import ExceptionInfo

    excinfo = ExceptionInfo.from_exception(error)
    return [
        entry.name
        for entry in excinfo.traceback.filter(excinfo)
        if entry.frame.f_globals["__name__"].startswith("cudaq_pulse")
    ]


@pulse.kernel
def _rabi(q, amplitude: float):
    drive(get_drive_line(q), square(40 * pulse.ns, amplitude))


def _refused_rebind():
    program = _rabi.lower(pulse.quantum_system("transmon_surface17").qudits[0], 0.3)
    with pytest.raises(pulse.InvalidValueError) as caught:
        program.rebind({"amplitud": 0.5})  # codespell:ignore amplitud
    return caught.value


def test_pytest_leaves_our_lines_out_of_an_error_outside_the_public_calls(monkeypatch):
    # rebind is no public call that shortens the traceback: its lines are
    # in it, and pytest leaves them out when it shows it.
    error = _refused_rebind()
    assert "rebind" in _ours(error)
    assert _shown_by_pytest(error) == []
    monkeypatch.setenv("CUDAQ_PULSE_TRACEBACK", "full")
    assert "rebind" in _shown_by_pytest(error)


def test_pytest_shows_our_lines_for_an_internal_error(monkeypatch):
    error = _caused(monkeypatch, "a check failed", inner="a check failed", kind="InternalError")
    assert "_inner" in _shown_by_pytest(error.__cause__)
    assert "_execute" in _shown_by_pytest(error.__cause__)
