"""Random kept-loop programs with measured ifs on detuned tones (reader's probe)."""

from __future__ import annotations

import random

TONES = ("TA", "TB", "V")
HOME = {"TA": "da", "TB": "db", "V": "da"}
OWN = {"TA": "da", "TB": "db"}


def _wave(r):
    return f"square({r.choice([4, 6, 10, 12, 20, 40])}, {round(r.uniform(0.02, 0.15), 3)})"


def _drive(r):
    t = r.choice(TONES)
    line = HOME[t] if r.random() < 0.8 else r.choice(["da", "db"])
    on = "" if OWN.get(t) == line else f", tone={t}"
    return f"drive({line}, {_wave(r)}{on})"


def _change(r, one_arm):
    t = r.choice(TONES)
    k = r.random()
    if k < 0.3:
        return f"shift_phase({t}, {round(r.uniform(-3, 3), 3)})"
    if k < 0.55:
        return f"set_phase({t}, {round(r.uniform(-3, 3), 3)})"
    if k < 0.65:
        return f"set_frequency({t}, {r.choice(['5.05e9', '4.9e9', '9.7001e9'])})"
    return f"shift_frequency({t}, {r.choice([5e4, -2e4, 3e5, 1.25e5])!r})"


def _body(r, depth, budget, ifs):
    out = []
    for _ in range(r.randrange(1, 5)):
        k = r.random()
        if k < 0.30:
            out.append(_drive(r))
        elif k < 0.50:
            out.append(_change(r, False))
        elif k < 0.58:
            out.append(f"wait({r.choice(['da', 'db'])}, {r.choice([1, 3, 7, 13, 40])})")
        elif k < 0.62:
            out.append("sync(da, db)")
        elif k < 0.85 and ifs[0] < 3:
            ifs[0] += 1
            reader = r.choice(["ra", "rb"])
            name = f"m{ifs[0]}"
            out.append(f"{name} = readout({reader}, square(10, 0.05))")
            if r.random() < 0.8:
                out.append(r.choice([f"sync({reader}, da)", f"sync({reader}, da, db)", f"sync({reader}, db)"]))
            out.append(f"if {name}:")
            arm = []
            # Arms that only drive (the branch's main case), or change too.
            for _ in range(r.randrange(1, 4)):
                x = r.random()
                if x < 0.6:
                    arm.append(_drive(r))
                elif x < 0.8:
                    arm.append(_change(r, True))
                elif x < 0.9:
                    arm.append(f"wait({r.choice(['da', 'db'])}, {r.choice([3, 4, 9])})")
                elif depth < 3 and ifs[0] < 3:
                    arm += _body(r, depth + 1, budget, ifs)
                else:
                    arm.append(_drive(r))
            out += ["    " + s for s in arm]
            if r.random() < 0.4:
                out.append("else:")
                out += ["    " + s for s in [_drive(r)] + ([_change(r, True)] if r.random() < 0.3 else [])]
        elif depth < 2 and budget[0] > 0:
            budget[0] -= 1
            out.append(f"for _ in range({r.choice([2, 3, 4, 5, 6, 65])}):")
            out += ["    " + s for s in _body(r, depth + 1, budget, ifs)]
        else:
            out.append(_drive(r))
    return out


def program(seed):
    r = random.Random(seed)
    lines = [
        "def k(a, b, f: float, g: float):",
        "    da = get_drive_line(a)",
        "    db = get_drive_line(b)",
        "    ra = get_readout_line(a)",
        "    rb = get_readout_line(b)",
        "    TA = da.tone",
        "    TB = db.tone",
        "    V = da.tones[(0, 2)]",
        f"    shift_frequency({r.choice(TONES)}, f)",
        f"    shift_frequency({r.choice(TONES)}, g)",
    ]
    body = []
    ifs = [0]
    trips = r.choice([2, 3, 4, 5, 7, 65])
    body.append(f"for _ in range({trips}):")
    body += ["    " + s for s in _body(r, 1, [2], ifs)]
    if r.random() < 0.5:
        body += _body(r, 0, [1], ifs)
    body += [_drive(r), "drive(da, square(4, 0.1))", "drive(db, square(4, 0.1))",
             "drive(da, square(4, 0.1), tone=V)", "drive(db, square(4, 0.1), tone=TA)"]
    lines += ["    " + s for s in body]
    return "\n".join(lines) + "\n", r.choice([1.0, 2.0])
