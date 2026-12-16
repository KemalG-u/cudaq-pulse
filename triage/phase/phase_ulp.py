import json, math
import cudaq_pulse as pulse
from tests._handles import Q

@pulse.kernel
def k(q):
    line = get_drive_line(q)
    tone = line.tone
    tone = shift_phase(tone, -math.pi / 2)
    drive(line, square(40, 0.1), tone=tone)
    tone = shift_phase(tone, math.pi / 2)
    drive(line, square(40, 0.1), tone=tone)

@pulse.kernel
def k2(q):
    line = get_drive_line(q)
    shift_phase(line, -math.pi / 2)
    drive(line, square(40, 0.1))
    shift_phase(line, math.pi / 2)
    drive(line, square(40, 0.1))

for kern in (k, k2):
    try:
        e = pulse.compile(kern).lower(Q[0]).export_to_controller()
        print(kern.__name__, sorted({repr(v) for v in json.dumps(e).replace(",", "\n").split("\n") if "phase" in v}))
    except Exception as err:
        print(kern.__name__, type(err).__name__, str(err)[:200])
