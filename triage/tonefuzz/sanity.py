"""Checks fz4.past_drive and fz.walk_tree on main's site_tree: a plain kernel
(expect 0 past, 0 early), then the details of the first past programs."""
import importlib.util, json, os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, ".rd_tsr1")]
import fz, late
from fz4 import past_drive
import cudaq_pulse as pulse
from tests._handles import ladder_target

qpu = ladder_target(4)


@pulse.kernel
def plain(a, b, c):
    d = get_drive_line(a)
    for _ in range(3):
        drive(d, square(16, 0.1))
        shift_phase(d.tone, 0.3)
    drive(d, square(16, 0.1))


s = pulse.compile(plain, schedule="asap", quantum_system=qpu).lower(*qpu.qudits[:3])
lines, nodes = s._module.site_tree()[:2]
ch, _, _ = fz.walk_tree(nodes, {i: 0 for i in range(len(lines))})
print("plain: nodes", nodes[:6])
print("plain: past", past_drive(nodes), "early", [c for c in ch if c[3] < c[4]], "changes", len(ch))
tmp = tempfile.mkdtemp()
picks = []
for l in open(sys.argv[1]):
    r = json.loads(l)
    if any(isinstance(r.get(p), list) and r[p][0] > 0 for p in ("asap", "alap")):
        picks.append(("late", r["seed"]))
print("late seeds past under asap/alap:", [s for _, s in picks])
for mode, seed in picks[:2]:
    src, delays = late.gen(seed, mode)
    path = os.path.join(tmp, f"p_{mode}_{seed}.py"); open(path, "w").write(src)
    spec = importlib.util.spec_from_file_location(f"p_{mode}_{seed}", path); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    print(f"--- {mode} {seed} (delays {delays})"); print(src)
    for policy in ("asap", "alap"):
        try:
            s = pulse.compile(pulse.kernel(mod.program), schedule=policy, quantum_system=qpu).lower(*qpu.qudits[:3])
            lines, nodes = s._module.site_tree()[:2]
            ch, _, _ = fz.walk_tree(nodes, {i: 0 for i in range(len(lines))})
            print(policy, "past", past_drive(nodes)[:3], "early", [c for c in ch if c[3] < c[4]][:3])
            print(policy, "events", [(e.kind, e.line, e.start_cycles) for e in s.schedule][:30])
        except Exception as e:  # noqa: BLE001
            print(policy, type(e).__name__, str(e)[:200])
