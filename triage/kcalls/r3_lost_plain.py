"""On main, no calls: a loop with a drive around a nested loop of tone changes exports 8 of its 24 tone changes."""
import warnings
warnings.simplefilter("ignore")
import cudaq_pulse as pulse
from cudaq_pulse.ops import drive, get_drive_line, shift_phase, square
S = pulse.quantum_system("transmon_surface17")

@pulse.kernel
def p5(q):
    d = get_drive_line(q)
    for _ in range(3):
        drive(d, square(16, 0.0554))
        for _ in range(2):
            for _ in range(4):
                shift_phase(d.tone, 2.9254)

@pulse.kernel
def p5_one_level(q):
    d = get_drive_line(q)
    for _ in range(3):
        drive(d, square(16, 0.0554))
        for _ in range(8):
            shift_phase(d.tone, 2.9254)

for k in (p5, p5_one_level):
    for pol in ("asap", "alap"):
        evs = pulse.compile(k, schedule=pol).lower(S.qudits[6]).export_to_controller()["events"]
        fu = [(e["start_cycles"], e.get("iteration")) for e in evs if e["kind"] == "frame_update"]
        print(f"{k.__name__:13s} {pol}: {len(fu)} tone changes exported of 24; drives {[e['start_cycles'] for e in evs if e['kind'] == 'drive']}; first {fu[:2]}")

evs = pulse.compile(p5_one_level, schedule="asap").lower(S.qudits[6]).export_to_controller()["events"]
for e in evs[:4]:
    print({k: v for k, v in e.items() if k not in ("waveform",)})
