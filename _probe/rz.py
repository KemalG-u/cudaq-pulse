"""Round-zero held-back tests: v1 and v2 events, and the lacking lower() error."""
import json
import sys

sys.path.insert(0, ".")
from tests import test_system as ts  # noqa: E402


def show(events, depth=0):
    for e in events:
        if e["kind"] == "loop":
            print("  " * depth, "loop", {k: v for k, v in e.items() if k != "body"})
            show(e["body"], depth + 1)
        else:
            print("  " * depth, json.dumps({k: e.get(k) for k in ("kind", "line", "start_cycles", "tones", "phase_rad", "frame_updates") if k in e})[:400])


import os
os.environ["PULSE_DBG_HELD"] = "1"
for rounds in (4,):
    print("==== rounds", rounds)
    low = ts._kept_program(ts._round_zero_held_back(rounds))
    if rounds == 4:
        for e in low.export_to_controller()["events"]:
            if e["kind"] == "drive":
                print("v1", e["line"], e["start_cycles"], e.get("phase_rad"), e.get("frequency_hz"))
    show(low.export_to_controller(version=2)["events"])
    try:
        lack = ts._kept_program(ts._round_zero_held_back(rounds), supports=ts._NO_TONE_CHANGES)
        print("lacking lower ok")
        show(lack.export_to_controller(version=2)["events"])
    except Exception as e:  # noqa: BLE001
        print("lacking:", type(e).__name__, str(e)[:1500])
