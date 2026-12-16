import sys, json
from _tc_read.split import source, build
src, n = source(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
print(src)
c, qs = build(src, n, None)
low = c.lower(qs)
def show(es, ind=""):
    for e in es[:12]:
        print(ind, e["kind"], e.get("start_cycles"), e.get("line"), e.get("trips"), e.get("period_cycles"), e.get("first_iteration"), [(t.get("frequency_hz"), t.get("phase_rad")) for t in e.get("tones") or ()])
        if e["kind"] == "loop":
            show(e["body"], ind + "   ")
    if len(es) > 12: print(ind, "...", len(es))
show(low.export_to_controller(version=2)["events"])
