"""REVISIT 2026-12-05: the slew check of a kept loop with a set_phase before
its drive walks every round (not summarized). Count the drives the check
builds (_Played) and time it as the rounds grow; the plain loop is the control."""
import time
import cudaq_pulse as pulse
from cudaq_pulse import _line_limits
from cudaq_pulse.controller import DriveLine
from cudaq_pulse.ops import drive, get_drive_line, set_phase, square, wait

made = [0]
real = _line_limits._Played.__init__


def counted(self, *a):
    made[0] += 1
    real(self, *a)


_line_limits._Played.__init__ = counted
box = pulse.ControlSystem(controllers=[pulse.Controller(drive_lines=[DriveLine(0, max_slew_per_ns=10.0), 1], readout_lines=[0, 1])])


def kernel(rounds, phase):
    @pulse.kernel(unroll_threshold=0)
    def kept(q):
        d = get_drive_line(q)
        drive(d, square(4, 0.02))
        for _ in range(rounds):
            if phase:
                set_phase(d.tone, 0.3)
            drive(d, square(8, 0.1))
            wait(d, 4)
        drive(d, square(4, 0.02))
    return kept


from tests._handles import Q
for phase in (False, True):
    for rounds in (10, 1000, 10000, 100000):
        made[0] = 0
        t = time.perf_counter()
        try:
            pulse.compile(kernel(rounds, phase), control_system=box).lower(Q[0])
            out = "ok"
        except Exception as e:  # noqa: BLE001
            out = f"{type(e).__name__}: {str(e)[:100]}"
        print(f"set_phase={phase} rounds={rounds}: drives built {made[0]}, {time.perf_counter() - t:.2f} s, {out}", flush=True)
