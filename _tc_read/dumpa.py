import sys, json
from _tc_read.fuzz1 import lower
from _tc_read.bound import A
for t in sys.argv[1:]:
    _, low = lower(A.replace("TRIPS", t), 1.0, 0, None)
    ev = low.export_to_controller(version=2)["events"]
    def show(evs, ind=""):
        for e in evs:
            if e["kind"] == "loop":
                print(ind, "loop", {k: v for k, v in e.items() if k != "body"})
                show(e["body"], ind + "  ")
            else:
                print(ind, e["kind"], e.get("start_cycles"), e.get("line"), e.get("tones"), e.get("op"), e.get("value"))
    show(ev)
    v1 = [(e["start_cycles"], e["phase_rad"]) for e in low.export_to_controller()["events"] if e["kind"] == "drive"]
    print("v1 drives", v1[:2], v1[-3:])
