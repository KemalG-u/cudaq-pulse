"""Compile/lower/export times of loop-heavy programs: python bench.py"""
import time, statistics, sys
sys.path.insert(0, ".")
import cudaq_pulse as pulse
from cudaq_pulse.compiler import DEFAULT_PASSES
from tests._handles import ladder_target
HEADER = "import cudaq_pulse as pulse\nfrom cudaq_pulse.ops import *\nfrom cudaq_pulse.ops import set_phase, set_frequency, shift_frequency\n"
PROGS = {
"qec_rounds": """
def k(qs):
    d = [get_drive_line(q) for q in qs]
    r = [get_readout_line(q) for q in qs]
    for i in range(8):
        shift_frequency(d[i].tone, 1e5 + 1e3 * i)
    for _ in range(100000000):
        for i in range(8):
            drive(d[i], square(20, 0.1))
            shift_phase(d[i].tone, 0.1)
        for i in range(0, 8, 2):
            m = readout(r[i], square(40, 0.05))
            if m:
                drive(d[i], square(20, 0.1))
        sync(*d, *r)
""",
"nested_retune": """
def k(qs):
    d = [get_drive_line(q) for q in qs]
    for _ in range(1000):
        for _ in range(1000):
            for i in range(8):
                shift_frequency(d[i].tone, 1000.0)
                drive(d[i], square(10, 0.1))
                set_phase(d[i].tone, 0.3)
        sync(*d)
""",
"many_loops": """
def k(qs):
    d = [get_drive_line(q) for q in qs]
    for j in range(60):
        for _ in range(1000 + j):
            for i in range(8):
                drive(d[i], square(10, 0.1))
                shift_phase(d[i].tone, 0.01 * i)
        sync(*d)
""",
"held_detuned": """
def k(qs):
    d = [get_drive_line(q) for q in qs]
    for i in range(8):
        shift_frequency(d[i].tone, 1e5 + 1e3 * i)
        drive(d[i], square(30, 0.1))
    for _ in range(1000000):
        wait(d[0], 13)
        for i in range(1, 8):
            set_phase(d[i].tone, 0.2)
            drive(d[i], square(8, 0.1))
        sync(*d)
""",
}
def one(src, t):
    scope = {}; exec(HEADER + src, scope)
    t0 = time.perf_counter()
    c = pulse.compile(pulse.kernel(scope["k"], unroll_threshold=0),
        control_system=pulse.ControlSystem(controllers=[pulse.Controller(drive_lines=list(range(8)), readout_lines=list(range(8)))]),
        quantum_system=t, passes=[p for p in DEFAULT_PASSES if p is not pulse.Pass.FUSE_PULSES])
    t1 = time.perf_counter()
    low = c.lower(t.qudits[:8]); low.schedule
    t2 = time.perf_counter()
    low.export_to_controller(version=2)
    t3 = time.perf_counter()
    low.export_to_controller(version=1)
    t4 = time.perf_counter()
    return t1 - t0, t2 - t1, t3 - t2, t4 - t3
t = ladder_target(8, clock_ghz=1.0)
only = sys.argv[2:] or list(PROGS)
for name, src in PROGS.items():
    if name not in only: continue
    try:
        one(src, t)
        runs = [one(src, t) for _ in range(int(sys.argv[1]) if len(sys.argv) > 1 else 15)]
        med = [statistics.median(x) * 1e3 for x in zip(*runs)]
        print(f"{name}: compile {med[0]:.2f} ms lower {med[1]:.2f} ms v2 {med[2]:.2f} ms v1 {med[3]:.2f} ms", flush=True)
    except Exception as e:
        print(f"{name}: {type(e).__name__}: {str(e)[:150]}", flush=True)
