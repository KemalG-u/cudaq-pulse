# B1 holes: a wait whose length a float argument gives, bound by lower, bind, rebind, pickling, simulate,
# or reached through a called kernel. p_b1.py all | dump FILE | load FILE
import pickle
import sys

sys.path.insert(0, "_tc/r1")
import mvc  # noqa: E402

import cudaq_pulse as pulse  # noqa: E402

q = mvc.QS.qudits
Q4 = (q[0], q[1], q[2], q[3])
POLICIES = ("asap", "alap", "rcp", "alap_rcp")


@pulse.kernel
def hidden(a, b, c, d, tau: float):
    mover = get_move_line()
    raman = get_drive_line(a)
    drive(raman, square(200, 0.1))
    wait(raman, tau)
    drive(raman, square(200, 0.1))
    wait(mover, 1000)
    move(mover, a, to=(16,))


@pulse.kernel
def hidden_amp_first(a, b, c, d, amp: float, tau: float):
    mover = get_move_line()
    raman = get_drive_line(a)
    drive(raman, square(200, amp))
    wait(raman, tau)
    drive(raman, square(200, amp))
    wait(mover, 1000)
    move(mover, a, to=(16,))


def gap(qd, t: float):
    wait(get_drive_line(qd), t)


@pulse.kernel
def hidden_in_helper(a, b, c, d, tau: float):
    mover = get_move_line()
    raman = get_drive_line(a)
    drive(raman, square(200, 0.1))
    gap(a, tau)
    drive(raman, square(200, 0.1))
    wait(mover, 1000)
    move(mover, a, to=(16,))


@pulse.kernel
def gap_kernel(qd, t: float):
    wait(get_drive_line(qd), t)


@pulse.kernel
def hidden_in_kernel(a, b, c, d, tau: float):
    mover = get_move_line()
    raman = get_drive_line(a)
    drive(raman, square(200, 0.1))
    gap_kernel(a, tau)
    drive(raman, square(200, 0.1))
    wait(mover, 1000)
    move(mover, a, to=(16,))


@pulse.kernel(schedule="asap")
def gap_scheduled(qd, t: float):
    d = get_drive_line(qd)
    wait(d, t)
    drive(d, square(200, 0.1))


@pulse.kernel
def hidden_in_scheduled(a, b, c, d, tau: float):
    mover = get_move_line()
    raman = get_drive_line(a)
    drive(raman, square(200, 0.1))
    gap_scheduled(a, tau)
    wait(mover, 1000)
    move(mover, a, to=(16,))


@pulse.kernel
def hidden_in_loop(a, b, c, d, tau: float):
    mover = get_move_line()
    raman = get_drive_line(a)
    for _ in range(10):
        drive(raman, square(200, 0.1))
        wait(raman, tau)
        drive(raman, square(200, 0.1))
        sync(raman, mover)
        wait(mover, 1000)
        move(mover, a, to=(16,))
        move(mover, a, to=(0,))
        sync(mover, raman)


def overlaps(low):
    """Drives on qudit 0 inside a move of qudit 0, from the specialized schedule and site_tree."""
    mod = low._concrete()
    lines, tree = mod.site_tree()
    mv = [(n[4], n[4] + n[5], n[6]) for n in mvc.moves_of(tree) if 0 in n[8]]
    ev = [(e.start_cycles, e.start_cycles + e.duration_cycles) for e in low.schedule if e.kind == "drive" and e.qudit == 0]
    bad = [(s, e) for (s, e) in ev for (ms, me, _) in mv if s < me and e > ms and not _]
    return bad


def show(tag, fn):
    def run():
        low = fn()
        return ("accepted", "drives in transit:", overlaps(low)[:3], str(low.duration))
    print(tag, mvc.outcome(run))


step = sys.argv[1]
if step == "all":
    for policy in POLICIES:
        for k in (hidden, hidden_in_helper, hidden_in_kernel, hidden_in_scheduled, hidden_in_loop):
            name = getattr(k, "__name__", None) or k.name
            c = pulse.compile(k, quantum_system=mvc.QS, control_system=mvc.BOX, schedule=policy)
            for v in (0.0, 5000.0, 100000.0):
                show(f"{policy} {name} lower tau={v}", lambda c=c, v=v: c.lower(*Q4, v))
        c = pulse.compile(hidden_amp_first, quantum_system=mvc.QS, control_system=mvc.BOX, schedule=policy)
        for v in (0.0, 5000.0):
            show(f"{policy} amp_first lower tau={v}", lambda c=c, v=v: c.lower(*Q4, 0.1, v))
    c = pulse.compile(hidden, quantum_system=mvc.QS, control_system=mvc.BOX, schedule="asap")
    low0 = c.lower(*Q4, 0.0)
    show("asap bind([5000]) on the generic", lambda: low0.generic.bind([5000.0]))
    show("asap bind([5000]) on a view", lambda: low0.bind([5000.0]))
    show("asap bind 0 then 5000 then 5000", lambda: (low0.generic.bind([0.0]), low0.generic.bind([5000.0]))[1])
    show("asap _with_values(5000)", lambda: low0.generic._with_values([5000.0]))
    show("asap rebind tau=5000", lambda: low0.rebind({"tau": 5000.0}))
    print("asap simulate(compiled, ..., 5000)", mvc.outcome(lambda: str(pulse.simulate(c, *Q4, 5000.0))[:80]))
elif step == "dump":
    c = pulse.compile(hidden, quantum_system=mvc.QS, control_system=mvc.BOX, schedule="asap")
    low0 = c.lower(*Q4, 0.0)
    blob = pickle.dumps((low0.generic, low0))
    open(sys.argv[2], "wb").write(blob)
    print("dumped", len(blob), "bytes; generic waits class", type(low0.generic.waits).__name__)
else:
    gen, view = pickle.loads(open(sys.argv[2], "rb").read())
    print("loaded waits class", type(gen.waits).__name__, "moved is gen:", gen.waits._moved[0] is gen)
    show("loaded generic bind([5000])", lambda: gen.bind([5000.0]))
    show("loaded view bind([5000])", lambda: view.bind([5000.0]))
    show("loaded generic bind([0])", lambda: gen.bind([0.0]))
