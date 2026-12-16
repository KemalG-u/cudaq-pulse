"""One program (nested3 by default) lowered and exported v2 N times; for instruction counts."""
import re, sys
sys.path.insert(0, ".")
import cudaq_pulse as pulse
from _tc_readG1c.probe import HEADER, PASSES
from tests._handles import ladder_target
src = open("_tc_readG1c/bench.py").read()
scope = {}
exec("PROGS = " + src.split("PROGS = ", 1)[1].split("def one(")[0], scope)
t = ladder_target(8, clock_ghz=1.0)
name, n, what = sys.argv[1], int(sys.argv[2]), sys.argv[3]
sc = {}; exec(HEADER + scope["PROGS"][name], sc)
c = pulse.compile(pulse.kernel(sc["k"], unroll_threshold=0), control_system=pulse.ControlSystem(controllers=[pulse.Controller(drive_lines=list(range(8)), readout_lines=list(range(8)))]), quantum_system=t, passes=PASSES)
low = c.lower(t.qudits[:8]); low.schedule
for _ in range(n):
    if what == "v2":
        low.export_to_controller(version=2)
    else:
        l2 = c.lower(t.qudits[:8]); l2.schedule
