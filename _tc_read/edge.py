"""Edge probes: generic export on a lacking controller; readout tone after an arm."""
import cudaq_pulse as pulse
from cudaq_pulse.ops import *  # noqa
from tests import test_system as ts

NO = ["play", "readout", "wait", "sync", "branch", "loop"]


@pulse.kernel(unroll_threshold=0)
def rounds(q, f: float):
    d = get_drive_line(q)
    r = get_readout_line(q)
    shift_frequency(d.tone, f)
    for _ in range(4):
        drive(d, square(20, 0.1))
        s = readout(r, square(20, 0.05))
        sync(d, r)
        if s:
            drive(d, square(20, 0.1))


@pulse.kernel
def plain(q, f: float):
    d = get_drive_line(q)
    shift_frequency(d.tone, f)
    drive(d, square(20, 0.1))
    wait(d, 10)
    drive(d, square(20, 0.1))


for name, k in (("rounds", rounds), ("plain", plain)):
    for sup in (None, NO):
        qpu = ts._qpu(pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1], supports=sup))
        c = pulse.compile(k, quantum_system=qpu)
        for what, get in (("lowered", lambda: c.lower(qpu.qudits[0], 1e5)), ("generic", lambda: c.lower(qpu.qudits[0], 0.0).generic)):
            for v in (1, 2):
                try:
                    obj = get()
                    ev = obj.export_to_controller(version=v)["events"]
                    print(name, sup is None and "full" or "lacking", what, f"v{v}", "ok", len(ev))
                except Exception as e:
                    print(name, sup is None and "full" or "lacking", what, f"v{v}", "ERR", type(e).__name__, str(e)[:160].replace("\n", " "))
