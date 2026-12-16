"""v2 export time of a large written-out program (no unknown tone), full and
lacking controller: A/B of the native firstUnknown check. Median of N."""
import sys, time
import cudaq_pulse as pulse
from cudaq_pulse.ops import *  # noqa
from tests import test_system as ts

NO = ["play", "readout", "wait", "sync", "branch", "loop"]


def rounds_fn(qs, f0: float, f1: float):
    d = [get_drive_line(qs[i]) for i in range(5)]
    shift_frequency(d[0].tone, f0)
    shift_frequency(d[1].tone, f1)
    for _ in range(ROUNDS):
        for i in range(5):
            drive(d[i], square(16, 0.2))
        shift_phase(d[1].tone, 0.1)
        sync(d[0], d[1], d[2], d[3], d[4])


for rounds in (100, 1000):
    ROUNDS = rounds
    for name, sup in (("full", None), ("lacking", NO)):
        qpu = ts._qpu(pulse.Controller(drive_lines=list(range(5)), readout_lines=list(range(5)), supports=sup), layout=(0, 1, 2, 3, 4))
        c = pulse.compile(pulse.kernel(rounds_fn, unroll_threshold=10**7), quantum_system=qpu)
        low = c.lower(qpu.qudits[0:5], 3.7e4, 1.2e4)
        low.export_to_controller(version=2)
        t = []
        for _ in range(int(sys.argv[1]) if len(sys.argv) > 1 else 15):
            a = time.perf_counter(); low.export_to_controller(version=2); t.append(time.perf_counter() - a)
        t.sort()
        print(rounds, name, "events", len(low.export_to_controller(version=2)["events"]), "median us", round(t[len(t) // 2] * 1e6), "min us", round(t[0] * 1e6))
