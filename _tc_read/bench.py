"""Native A/B timing of paths the gate does not cover: QEC-like kept rounds
with measured flips on detuned tones. Prints min-of-N per operation (us)."""
import sys, time
import cudaq_pulse as pulse
from cudaq_pulse.ops import *  # noqa
from tests import test_system as ts


@pulse.kernel(unroll_threshold=0)
def checked_rounds(qs, rounds: int, f0: float, f1: float, f2: float, f3: float, f4: float):
    d = [get_drive_line(qs[i]) for i in range(5)]
    r1 = get_readout_line(qs[1])
    r3 = get_readout_line(qs[3])
    half = square(16, 0.2)
    flip = square(32, 0.4)
    shift_frequency(d[0].tone, f0)
    shift_frequency(d[1].tone, f1)
    shift_frequency(d[2].tone, f2)
    shift_frequency(d[3].tone, f3)
    shift_frequency(d[4].tone, f4)
    for _ in range(rounds):
        for i in range(5):
            drive(d[i], half)
        sync(d[0], d[1], d[2], d[3], d[4], r1, r3)
        s1 = readout(r1, square(40, 0.05))
        s3 = readout(r3, square(40, 0.05))
        sync(d[1], r1)
        if s1:
            drive(d[1], flip)
        sync(d[3], r3)
        if s3:
            drive(d[3], flip)
        sync(d[0], d[1], d[2], d[3], d[4], r1, r3)

NO = ["play", "readout", "wait", "sync", "branch", "loop"]

def build(supports, rounds, kernel):
    qpu = ts._qpu(pulse.Controller(drive_lines=list(range(5)), readout_lines=list(range(5)), supports=supports), layout=(0, 1, 2, 3, 4))
    return qpu, pulse.compile(kernel, quantum_system=qpu)

def best(f, n):
    t = []
    for i in range(n):
        a = time.perf_counter(); f(i); t.append(time.perf_counter() - a)
    t.sort()
    return t[len(t) // 2] * 1e6  # median


@pulse.kernel(unroll_threshold=0)
def plain_rounds(qs, rounds: int, f0: float, f1: float, f2: float, f3: float, f4: float):
    d = [get_drive_line(qs[i]) for i in range(5)]
    shift_frequency(d[0].tone, f0)
    shift_frequency(d[1].tone, f1)
    for _ in range(rounds):
        drive(d[0], square(16, 0.2))
        drive(d[1], square(16, 0.2))
        shift_phase(d[0].tone, 0.1)
        set_phase(d[1].tone, 0.2)
        shift_frequency(d[1].tone, 10.0)
        sync(d[0], d[1])

rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
vals = [3.7e4, 1.2e4, -5.2e4, -9.5e4, 8.1e4]
for name, sup, kern in (("full", None, checked_rounds), ("lacking", NO, checked_rounds), ("plain", None, plain_rounds)):
    qpu, c = build(sup, rounds, kern)
    try:
        c.lower(qpu.qudits[0:5], rounds, *vals)
    except Exception as e:
        print(name, "lower refused:", type(e).__name__); continue
    qs = qpu.qudits[0:5]
    low = c.lower(qs, rounds, *vals)
    low.export_to_controller(version=1); low.export_to_controller(version=2)
    print(name, "lower+v2 fresh", round(best(lambda i: c.lower(qs, rounds, vals[0] + i + 1, *vals[1:]).export_to_controller(version=2), 40), 1))
    print(name, "lower+v1 fresh", round(best(lambda i: c.lower(qs, rounds, vals[0] + i + 1000, *vals[1:]).export_to_controller(version=1), 10), 1))
    g = c.lower(qs, rounds, *[0.0]*5).generic
    print(name, "bind+v2 fresh", round(best(lambda i: g.bind([vals[0] + i + 2000, *vals[1:]]).export_to_controller(version=2), 40), 1))
