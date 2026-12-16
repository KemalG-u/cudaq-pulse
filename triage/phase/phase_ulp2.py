import json, math
import cudaq_pulse as pulse
from tests._handles import Q

@pulse.kernel
def quarter_turn(line, tone, sign):
    tone = shift_phase(tone, -sign * math.pi / 2)
    drive(line, square(40, 0.1), tone=tone)
    tone = shift_phase(tone, sign * math.pi / 2)

@pulse.kernel
def k(q):
    line = get_drive_line(q)
    tone = line.tone
    quarter_turn(line, tone, 1)
    quarter_turn(line, tone, -1)
    quarter_turn(line, tone, 1)
    drive(line, square(40, 0.1), tone=tone)

e = pulse.compile(k).lower(Q[0]).export_to_controller()
print([v for v in json.dumps(e).replace(",", "\n").split("\n") if "phase_rad" in v])
