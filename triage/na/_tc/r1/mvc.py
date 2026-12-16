# Common setup for the NA-MOVE read probes: the test system of tests/test_moves.py.
import math

import cudaq_pulse as pulse
from cudaq_pulse import _sites
from cudaq_pulse.controller import ControllerLimitError, DriveLine, MoveLine
from cudaq_pulse.quantum_systems import PhysicalQudit

POSITIONS = [(6.0 * i, 0.0) for i in range(16)] + [(6.0 * i, 40.0) for i in range(16)]
START = {q: q for q in range(4)}
_sites.system_sites = lambda system: (POSITIONS, START)


class SlowLine(MoveLine):
    def __init__(self, *, name=None, ns_per_um=1000.0):
        super().__init__(name=name)
        self.ns_per_um = ns_per_um

    def shortest_ns(self, positions, at, moving):
        return self.ns_per_um * max(
            math.dist(positions[at[q]], positions[s]) for q, s in moving.items()
        )


QS = pulse.quantum_system(
    name="movable",
    qudits={
        i: PhysicalQudit(i, 5.0e9 + 1.0e7 * i, 50.0, 30.0, anharmonicity_hz=-2.5e8)
        for i in range(4)
    },
    clock_ghz=1.0,
)
LINE = SlowLine(name="mover")
BOX = pulse.Controller(
    clock_ghz=1.0,
    drive_lines=[DriveLine(i) for i in range(4)],
    readout_lines=list(range(4)),
    move_lines=[LINE],
)
TWO = pulse.Controller(
    clock_ghz=1.0,
    drive_lines=[DriveLine(i) for i in range(4)],
    readout_lines=list(range(4)),
    move_lines=[SlowLine(name="slow"), SlowLine(name="fast", ns_per_um=100.0)],
)


def lowered(kernel, box=BOX, **options):
    q = QS.qudits
    return pulse.compile(kernel, quantum_system=QS, control_system=box, **options).lower(
        q[0], q[1], q[2], q[3]
    )


def moves_of(nodes):
    found = []
    for node in nodes:
        if node[0] == "for":
            found += moves_of(node[2])
        elif node[0] == "if":
            found += moves_of(node[1]) + moves_of(node[2])
        elif node[0] == "move":
            found.append(node)
    return found


def outcome(fn):
    try:
        return ("ok", fn())
    except Exception as e:  # noqa: BLE001
        return ("err", f"{type(e).__name__}: {str(e)[:300]}")
