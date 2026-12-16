"""p2b: events of one p2 case: python _rd1/p2b.py g0 g1 f0 f1 p1 armq gate policy"""
import sys
sys.path.insert(0, "_rd1")
import p1_fuzz_lib as L
from gen import GATES, Machine
from p2_branch_lib import Mixed
g0, g1, f0, f1, p1, aq = map(int, sys.argv[1:7]); gate, pol = sys.argv[7], sys.argv[8]
mach = Machine((g0, g1), (0, 0, 1), (f0, f1), (0, p1))
on = (aq,) if GATES[gate][0] == 1 else (aq, 3 - aq)
for rc, ac in [(False, False), (True, False), (False, True), (True, True)]:
    p = Mixed(3, [("if", 0, [("g", gate, on)])], rc, ac)
    m = L.sched(p.text("kept", mach), pol, 0)
    print("read call" if rc else "read in place", "/", "arm call" if ac else "arm in place", sorted(L.written_out(m).events()))
    if "-v" in sys.argv: print(m.print())
