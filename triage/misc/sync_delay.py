"""REVISIT 2026-12-06: after a sync on a delayed line, does a tone change
stay at the sync while the delayed pulse plays later?"""
import cudaq_pulse as pulse
from cudaq_pulse.controller import DriveLine, ReadoutLine
from cudaq_pulse.ops import drive, get_drive_line, shift_phase, square, sync


@pulse.kernel
def k(q, r):
    d = get_drive_line(q)
    e = get_drive_line(r)
    drive(e, square(200, 0.1))
    sync(d, e)
    shift_phase(d.tone, 0.5)
    drive(d, square(40, 0.1))


box = pulse.Controller(drive_lines=[DriveLine(0, delay_ns=2.0), DriveLine(1)], readout_lines=[ReadoutLine(0), ReadoutLine(1)])
cs = pulse.ControlSystem(controllers=[box])
system = pulse.quantum_system("transmon_surface17", control_system=cs)
for policy in ("asap", "alap"):
    low = pulse.compile(k, quantum_system=system, schedule=policy).lower(system.qudits[0], system.qudits[1])
    print(policy, "schedule:", [(e.kind, e.qudit, e.start_cycles) for e in low.schedule])
    ev = low.export_to_controller()["events"]
    print(policy, "export:", [(e["kind"], e.get("line"), e["start_cycles"]) for e in ev])
