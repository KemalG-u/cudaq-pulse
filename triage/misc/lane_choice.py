"""REVISIT 2026-11-26: alap_rcp lane choice. X on D1, D2, D3, then X on D3,
at most two drives at once: is D1 placed late (40-80) or left at 0?"""
import cudaq_pulse as pulse
from cudaq_pulse.ops import drive, get_drive_line, square

control = pulse.ControlSystem(
    controllers=[pulse.Controller(drive_lines=range(17), readout_lines=range(17))], max_concurrent_drives=2
)
system = pulse.quantum_system("transmon_surface17", control_system=control)


@pulse.kernel
def three(a, b, c):
    drive(get_drive_line(a), square(40, 0.1))
    drive(get_drive_line(b), square(40, 0.1))
    drive(get_drive_line(c), square(40, 0.1))
    drive(get_drive_line(c), square(40, 0.1))


q = system.qudits
for policy in ("rcp", "alap_rcp"):
    low = pulse.compile(three, quantum_system=system, schedule=policy).lower(q[1], q[2], q[3])
    print(policy, "duration", low.duration_cycles if hasattr(low, "duration_cycles") else low.duration,
          [(e.qudit, e.start_cycles, e.start_cycles + e.duration_cycles) for e in low.schedule if e.kind == "drive"])
