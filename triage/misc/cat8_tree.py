import sys, traceback
sys.path.insert(0, ".")
import cudaq_pulse as pulse
from tests.test_program_tree import agree, read, as_sites, as_event_tree
qs = pulse.quantum_system("cat_chain:1")
@pulse.kernel
def hold(s, b, pump: float, buffer: float, t):
    ds, db, p = get_drive_line(s), get_drive_line(b), get_coupling_line(s, b)
    sync(ds, db, p)
    drive(p, square(t, pump), tone=p.tone)
    drive(db, square(t, buffer))
lowered = hold.lower(qs.qudit("C0"), qs.qudit("B0"), 1.0, -0.4, 100 * pulse.ns)
m = lowered._module
tree = read(m).tree()
lines, nodes, defs = tree
sl, sites = m.site_tree()
print("lines", lines); print("site_lines", sl)
print("nodes", nodes); print("sites", sites)
print("defs", defs)
print("event", as_event_tree(tree)); print("module event", m.event_tree(-1))
