# Item 5: refusals name the qudit and the line.
import sys

sys.path.insert(0, "_tc/r1")
from mvc import BOX, QS, lowered, moves_of, outcome  # noqa: E402

import cudaq_pulse as pulse  # noqa: E402


@pulse.kernel
def shuttle(a):
    mover = get_move_line()
    move(mover, a, to=(16,))
    move(mover, a, to=(0,))


@pulse.kernel
def calls_shuttle(a, b, c, d):
    for _ in range(10):
        shuttle(a)


@pulse.kernel
def calls_shuttle_once(a, b, c, d):
    shuttle(a)


@pulse.kernel
def to_from_loop_var(a, b, c, d):
    mover = get_move_line()
    for i in range(4):
        move(mover, a, to=(16 + i,))


@pulse.kernel
def to_from_measurement(a, b, c, d):
    mover = get_move_line()
    m = readout(get_readout_line(c), square(400, 0.1))
    move(mover, a, to=(m,))


@pulse.kernel
def to_from_param(a, b, c, d, s: float):
    mover = get_move_line()
    move(mover, a, to=(s,))


for name, k in [
    ("calls_shuttle", calls_shuttle),
    ("calls_shuttle_once", calls_shuttle_once),
    ("to_from_loop_var", to_from_loop_var),
    ("to_from_measurement", to_from_measurement),
]:
    def run(k=k):
        low = lowered(k)
        text = low.mlir()
        lines, tree = low._module.site_tree()
        return (text.count("pulse.call"), text.count("scf.for"),
                [(n[4], n[5], n[6], n[9], n[10]) for n in moves_of(tree)][:6], str(low.duration))
    print(name, outcome(run))

q = QS.qudits
print("to_from_param", outcome(lambda: pulse.compile(to_from_param, quantum_system=QS, control_system=BOX).lower(q[0], q[1], q[2], q[3], 2.0)))
