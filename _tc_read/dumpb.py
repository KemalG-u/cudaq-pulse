import sys
from _tc_read.fuzz1 import lower
from _tc_read.bound import A, B
src = {"A": A, "B": B}[sys.argv[1]]
_, low = lower(src.replace("TRIPS", sys.argv[2]), 1.0, 0, None)
def show(evs, ind=""):
    for e in evs:
        if e["kind"] == "loop":
            print(ind, "loop", {k: v for k, v in e.items() if k != "body"})
            show(e["body"], ind + "  ")
        elif e["kind"] != "wait" or ind:
            print(ind, e["kind"], e.get("start_cycles"), e.get("line"), e.get("tones"))
show(low.export_to_controller(version=2)["events"])
