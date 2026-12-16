"""REVISIT 2026-12-10 (WITHOUT-COUPLING-LINES READ1 F2): program.schedule
reads the generic module when rescheduled is False, the exports and the
twin read _concrete(); with coupling lines, specialize moved a readout
(31 vs 29). Compare program.schedule with the twin's (the walk's) for the
events not on coupling lines: a hand-made p4b-like kernel, then the WCL
test's random programs on two controllers with one coupling line each."""
import random
import sys

import cudaq_pulse as pulse
from cudaq_pulse import Controller, ControlSystem, backends
from cudaq_pulse.controller import CouplingLine, DriveLine
from cudaq_pulse.quantum_systems import Coupling, PhysicalQudit
from cudaq_pulse.quantum_systems.tuning import ExchangeControl

sys.path.insert(0, sys.argv[1])
from tests import test_coupling_lines_fuzz as fuzz  # noqa: E402
from tests import test_without_coupling_lines as wcl  # noqa: E402

control = ControlSystem(controllers=[
    Controller(drive_lines=[0, 1], readout_lines=[0, 1]).with_coupling_lines([CouplingLine(0), CouplingLine(1), CouplingLine((0, 1))]),
    Controller(drive_lines=[2, 3], readout_lines=[2, 3]).with_coupling_lines([CouplingLine(2), CouplingLine(3)]),
])
system = pulse.quantum_system(
    name="two",
    qudits={i: PhysicalQudit(i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-3.0e8, tuning=fuzz._TUNING) for i in range(4)},
    couplings=[Coupling((0, 1), 4.0e6, control=ExchangeControl(unit="flux_quantum", amplitudes=(-0.4, 0.0, 0.4), exchange_hz=(9e6, 4e6, 9e6)))],
    control_system=control,
)


def own(program):
    roles = {line.index: line.role for line in program.lines}
    return [(e.kind, e.qudit, e.start_cycles, e.duration_cycles) for e in program.schedule if roles.get(e.line) != "coupling"]


def compare(tag, program):
    twin = backends._without_coupling_lines(program)
    a, b = own(program), [(e.kind, e.qudit, e.start_cycles, e.duration_cycles) for e in twin.schedule]
    if sorted(a) == sorted(b):
        return False
    print(tag, "rescheduled", program.rescheduled, "DIFFER: program.schedule only", sorted(set(a) - set(b))[:4],
          "twin only", sorted(set(b) - set(a))[:4])
    return True


@pulse.kernel
def p4b(a, b, c, d, phi: float):
    d1, d2, d3 = get_drive_line(b), get_drive_line(c), get_drive_line(d)
    r0, r1, r3 = get_readout_line(a), get_readout_line(b), get_readout_line(d)
    c2 = get_coupling_line(c)
    if readout(r0, square(40, 0.05)):
        if readout(r1, square(40, 0.05)):
            shift_frequency(d1.tone, 1.0e6)
        sync(c2, d2)
    if readout(r3, square(40, 0.05)):
        drive(d3, square(16, 0.1))
        shift_frequency(r1.tone, phi)


q = system.qudits
for policy in ("asap", "alap", "rcp", "alap_rcp"):
    for thr in (0, 10**6):
        try:
            p = pulse.compile(p4b, quantum_system=system, schedule=policy, unroll_threshold=thr).lower(*q[:4], 2.0e6)
            if not compare(f"p4b {policy} thr={thr}", p):
                print(f"p4b {policy} thr={thr}: agree")
        except Exception as e:  # noqa: BLE001
            print(f"p4b {policy} thr={thr}: {type(e).__name__}: {str(e)[:200]}")

differ = total = refused = 0
for seed in range(400):
    rng = random.Random(10_000 + seed)
    program = wcl._program(rng)
    policy = rng.choice(["asap", "alap", "rcp", "alap_rcp"])
    try:
        low = pulse.compile(wcl._kernel(program), quantum_system=system, schedule=policy,
                            unroll_threshold=rng.choice([0, 0, 10**6])).lower(*q[:3])
    except Exception:  # noqa: BLE001
        refused += 1
        continue
    total += 1
    differ += compare(f"random seed {10_000 + seed} {policy}", low)
print(f"random: {differ} of {total} differ ({refused} refused)")
