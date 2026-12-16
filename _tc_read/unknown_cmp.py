"""Native first_unknown_tone vs a Python scan of the /2 events (the walk the
previous head used), over fuzz programs kept and written out."""
import sys
from cudaq_pulse import controller as C
from _tc_read.fuzz1 import lower
from _tc_read.gen import program


def scan(events):
    for e in events:
        if e["kind"] == "loop":
            f = scan(e["body"])
            if f is not None:
                return f
        elif e["kind"] in ("play", "readout") and any(
            t.get("frequency_hz") is None or t.get("phase_rad") is None for t in e.get("tones") or ()
        ):
            return ("drive" if e["kind"] == "play" else e["kind"], e["line"], e.get("start_cycles"))
    return None


first, last = int(sys.argv[1]), int(sys.argv[2])
agree = differ = withunknown = 0
for seed in range(first, last):
    src, clock = program(seed)
    for thr in (0, 10**7):
        try:
            _, low = lower(src, clock, thr, None)
            native = C._walk_structured(low, C._Waveforms())[3]
            py = scan(low.export_to_controller(version=2)["events"])
        except Exception as e:  # noqa: BLE001
            print("error", seed, thr, type(e).__name__, str(e)[:100]); continue
        native = None if native is None else tuple(native)
        withunknown += py is not None
        if native == py:
            agree += 1
        else:
            differ += 1
            if differ <= 10:
                print("DIFFER", seed, thr, "native", native, "scan", py)
print("agree", agree, "differ", differ, "programs with an unknown tone", withunknown)
