"""Cost of the new Python scan (_refuse_unknown_tones) on a large written-out v2 program."""
import time
import cudaq_pulse as pulse
from cudaq_pulse import controller as C
from cudaq_pulse.ops import *  # noqa
from tests import test_system as ts

NO = ["play", "readout", "wait", "sync", "branch", "loop"]


def rounds_fn(qs, f0: float, f1: float):
    d = [get_drive_line(qs[i]) for i in range(5)]
    r1 = get_readout_line(qs[1])
    shift_frequency(d[0].tone, f0)
    shift_frequency(d[1].tone, f1)
    for _ in range(ROUNDS):
        for i in range(5):
            drive(d[i], square(16, 0.2))
        sync(d[0], d[1], d[2], d[3], d[4], r1)
        s1 = readout(r1, square(40, 0.05))
        sync(d[1], r1)
        if s1:
            drive(d[1], square(32, 0.4))
        sync(d[0], d[1], d[2], d[3], d[4], r1)


for rounds in (100, 400):
    ROUNDS = rounds
    qpu = ts._qpu(pulse.Controller(drive_lines=list(range(5)), readout_lines=list(range(5)), supports=NO), layout=(0, 1, 2, 3, 4))
    c = pulse.compile(pulse.kernel(rounds_fn, unroll_threshold=10**7), quantum_system=qpu)
    low = c.lower(qpu.qudits[0:5], 3.7e4, 1.2e4)
    t = time.perf_counter(); prog = low.export_to_controller(version=2); e = time.perf_counter() - t
    n = len(prog["events"])
    t = time.perf_counter()
    for _ in range(20):
        C._first_unknown_tone(prog["events"])
    s = (time.perf_counter() - t) / 20
    print(rounds, "events", n, "export_v2 us", round(e * 1e6), "scan us", round(s * 1e6, 1), f"{100 * s / e:.1f}%")
