"""REVISIT 2026-12-06, second form: tone changes that the export lists as
events (set_frequency, and a shift_phase before a pulse of another line's
tone) after a sync on a line delayed 4 cycles; formats /1 and /2."""
import json
import cudaq_pulse as pulse
from cudaq_pulse.controller import DriveLine, ReadoutLine


@pulse.kernel
def k(q, r):
    d = get_drive_line(q)
    e = get_drive_line(r)
    drive(e, square(200, 0.1))
    sync(d, e)
    set_frequency(d.tone, 5.1e9)
    drive(d, square(40, 0.1))


box = pulse.Controller(drive_lines=[DriveLine(0, delay_ns=2.0), DriveLine(1)], readout_lines=[ReadoutLine(0), ReadoutLine(1)])
system = pulse.quantum_system("transmon_surface17", control_system=pulse.ControlSystem(controllers=[box]))
for policy in ("asap", "alap"):
    low = pulse.compile(k, quantum_system=system, schedule=policy).lower(system.qudits[0], system.qudits[1])
    ev = low.export_to_controller()["events"]
    print(policy, "/1:", [(e["kind"], e.get("line"), e["start_cycles"]) for e in ev])
    v2 = json.dumps(low.export_to_controller(version=2))
    print(policy, "/2 (start-like keys):", [s for s in v2.replace("{", "\n{").split("\n") if "frequency" in s and ("set" in s or "update" in s)][:4])
