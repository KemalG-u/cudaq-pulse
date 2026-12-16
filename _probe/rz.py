"""Debug: a phase shift held back in the first rounds, retuned after the loop."""
import json, os, sys
sys.path.insert(0, ".")
from tests import test_system as ts  # noqa: E402

def show(events, depth=0):
    for e in events:
        if e["kind"] == "loop":
            print("  " * depth, "loop", {k: v for k, v in e.items() if k != "body"})
            show(e["body"], depth + 1)
        elif e.get("line") == 0 or e["kind"] != "play":
            print("  " * depth, json.dumps({k: e.get(k) for k in ("kind", "line", "start_cycles", "tones", "frame_updates") if k in e})[:300])

for hold in (8, 24):
    k = ts._phase_shift_held_back_then_retuned(hold)
    print("==== hold", hold)
    low = ts._kept_program(k)
    print(low.schedule if isinstance(low.schedule, str) else "")
    for e in low.export_to_controller()["events"]:
        if e.get("line") == 0:
            print("v1", e["kind"], e["start_cycles"], e.get("phase_rad"), e.get("frequency_hz"))
    os.environ["PULSE_DBG_HELD"] = "1"
    show(low.export_to_controller(version=2)["events"])
    try:
        lack = ts._kept_program(k, supports=ts._NO_TONE_CHANGES)
        print("lacking lower ok", flush=True)
        lack.export_to_controller(version=2)
        print("lacking export ok")
    except Exception as e:  # noqa: BLE001
        print("lacking:", type(e).__name__, str(e)[:300])
    os.environ.pop("PULSE_DBG_HELD")
    sys.stderr.flush()
