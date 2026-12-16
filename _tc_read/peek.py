"""Print the lowered MLIR and exports of a small kept program with a measured if."""

import json

import cudaq_pulse as pulse
from cudaq_pulse.compiler import DEFAULT_PASSES
from cudaq_pulse.ops import *  # noqa: F403

from tests._handles import ladder_target


def k(a, b, f: float):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    v = da.tones[(0, 2)]
    shift_frequency(da.tone, f)
    for _ in range(3):
        drive(da, square(8, 0.1))
        m = readout(rb, square(10, 0.05))
        sync(rb, da)
        if m:
            drive(da, square(12, 0.1))
            shift_phase(v, 0.3)
        shift_frequency(da.tone, 2e5)
        drive(db, square(4, 0.1))
    drive(da, square(4, 0.1))


target = ladder_target(2, clock_ghz=1.0)
compiled = pulse.compile(
    pulse.kernel(k, unroll_threshold=0),
    control_system=pulse.ControlSystem(
        controllers=[pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1])]
    ),
    quantum_system=target,
    passes=[p for p in DEFAULT_PASSES if p is not pulse.Pass.FUSE_PULSES],
)
low = compiled.lower(*target.qudits[:2], 1e5)
print(low.mlir())
print(json.dumps(low.export_to_controller(version=1), indent=1)[:6000])
print(json.dumps(low.export_to_controller(version=2), indent=1)[:6000])
