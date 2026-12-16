"""Set P (E4-UNC read 3): aimed at the put-back path. Three to five loops in a row on owned controllers whose
starts are uncertain, each long enough for regroupsOwned (600-5000 rounds), h on a line of one grid and x on a
line of another with a carried f64 phase turning a tone (z849's shape), some rounds with a readout and a
measured if, delayed lines, steps between loops, sometimes a short inner loop or a sync in a later loop; mostly
alap_rcp (three limit sets, switch penalties and readout latency often), plus alap and rcp."""
from __future__ import annotations
import random
from tests._calls_kept_programs import Program, GATES

GRIDS = [(4, 3, 5), (4, 3), (3, 2), (2, 5, 3), (4, 6), (5, 2), (4, 3, 5)]


def program_q(seed: int):
    """Set Q: set P with lines held late before and between the loops (a wait of 300-9000 cycles then a
    drive on a drive line, or a readout after a wait), so that a loop's lanes repeat over its first runs and
    change once its rounds reach the held line."""
    return program_p(seed, late=True)


def program_p(seed: int, late: bool = False):
    from gen import Gen, D, R, T
    rng = random.Random(seed)
    grids = list(rng.choice(GRIDS))
    n = len(grids)
    qudits = rng.choice([3, 4])
    owners = [q % n for q in range(qudits)]; rng.shuffle(owners)
    ctrls = []
    for g in grids:
        f = [f"grid_cycles = {g}"] if g > 1 else []
        f.append(f"start_uncertainty_cycles = {rng.choice([1, 1, 2, 2, 3])}")
        if rng.random() < 0.3: f.append(f"peer_latency_cycles = {rng.choice([0, 10, 45])}")
        ctrls.append("#pulse.controller<" + ", ".join(f) + ">")
    lines = []
    for q, o in enumerate(owners):
        for k in ("drive", "readout"):
            dl = f", delay_cycles = {rng.choice([1, 3, 7])}" if rng.random() < 0.35 else ""
            lines.append(f"#pulse.line<{k}, qudits = [{q}], controller = {o}{dl}>")
    attr = ("pulse.control_system = #pulse.control_system<clock_period_fs = 1000000,"
            f" lines = [{', '.join(lines)}], controllers = [{', '.join(ctrls)}]>")
    form = rng.choice(["kept", "in_place"])
    e = Gen(rng, form, None); e.rcp = True
    for q in range(qudits):
        e.op(f"%q{q} = pulse.qudit_alloc {{qudit = {q} : i64}} : !pulse.qudit")
    st = {}
    for q in range(qudits):
        l, t = e.name(), e.name(); e.op(f"{l}, {t} = pulse.get_drive_line %q{q} : (!pulse.qudit) -> ({D}, {T})"); st[("d", q)] = (l, t)
        l, t = e.name(), e.name(); e.op(f"{l}, {t} = pulse.get_readout_line %q{q} : (!pulse.qudit) -> ({R}, {T})"); st[("r", q)] = (l, t)
    keys = sorted(st)
    dkeys = [k for k in keys if k[0] == "d"]
    meas = []
    acc = e.number(0.0)
    nloops = rng.choice([3, 3, 4, 5])
    def hold():
        for k in rng.sample(keys, rng.choice([1, 1, 2])):
            e.s_wait(st, k, rng.choice([300, 700, 2000, 9000]) + rng.choice([0, 1, 2, 3]))
            if k[0] == "d": e.s_drive(st, k, rng.choice([24, 40]))
            else: e.s_readout(st, k, meas)
    for li in range(nloops):
        if late and rng.random() < (0.8 if li == 0 else 0.4): hold()
        # two drive lines on different controllers where there are
        a = rng.choice(dkeys)
        others = [k for k in dkeys if owners[k[1]] != owners[a[1]]] or [k for k in dkeys if k != a]
        dk = [a, rng.choice(others)]
        lk = list(dk)
        if rng.random() < 0.5: lk.append(("r", rng.randrange(qudits)))
        rounds = rng.choice([600, 2000, 2000, 5000]) if li > 0 else rng.choice([200, 600, 2000])
        z, o, c = e.name(), e.name(), e.name()
        e.op(f"{z} = arith.constant 0 : index"); e.op(f"{o} = arith.constant 1 : index"); e.op(f"{c} = arith.constant {rounds} : index")
        ins = {k: (e.name(), e.name()) for k in lk}
        ia = e.name()
        types = ", ".join(f"{e.kind(k)}, {T}" for k in lk) + ", f64"
        args = ", ".join(f"{ins[k][i]} = {st[k][i]}" for k in lk for i in (0, 1)) + f", {ia} = {acc}"
        out = e.name()
        e.op(f"{out}:{2 * len(lk) + 1} = scf.for {e.name()} = {z} to {c} step {o} iter_args({args}) -> ({types}) {{")
        e.indent += "  "; e.depth += 1
        sub = dict(ins); lm = []
        t2 = e.name(); e.op(f"{t2} = pulse.shift_phase {sub[dk[0]][1]}, {ia} : {T}, f64 -> {T}"); sub[dk[0]] = (sub[dk[0]][0], t2)
        step = e.number(round(rng.uniform(0.01, 0.5), 3)); na = e.name(); e.op(f"{na} = arith.addf {ia}, {step} : f64")
        if rng.random() < 0.75:
            pair = [("h", dk[0]), ("x", dk[1])] if rng.random() < 0.7 else [("x", dk[0]), ("h", dk[1])]
            for g, k in pair:
                gate = GATES[g]
                if form == "kept": e.gates.add(g)
                left = Program._apply(e, form, gate, [sub[k]]); sub[k] = left[0]
        else:
            for _ in range(rng.randint(1, 3)): e.s_gate(sub, dk)
        rk = [k for k in lk if k[0] == "r"]
        if rk and rng.random() < 0.5:
            e.s_readout(sub, rk[0], lm)
            if rng.random() < 0.5: e.s_if(sub, dk, lm)
        if li > 0 and rng.random() < 0.15 and rounds <= 2000:
            e.s_loop(sub, dk, lm, 10)
        if rng.random() < 0.3: e.s_sync(sub, rng.sample(lk, 2))
        e.op("scf.yield " + ", ".join(f"{sub[k][0]}, {sub[k][1]}" for k in lk) + f", {na} : {types}")
        e.indent = e.indent[:-2]; e.depth -= 1; e.op("}")
        for i, k in enumerate(lk):
            st[k] = (f"{out}#{2 * i}", f"{out}#{2 * i + 1}")
        acc = f"{out}#{2 * len(lk)}"
        if rng.random() < 0.35: e.s_drive(st, rng.choice(dkeys), rng.choice([24, 40]))
        if rng.random() < 0.2: e.s_readout(st, rng.choice([k for k in keys if k[0] == "r"]), meas)
    if rng.random() < 0.5: e.s_readout(st, rng.choice([k for k in keys if k[0] == "r"]), meas)
    defs = "\n".join(GATES[g].function() for g in sorted(e.gates)) if e.gates else ""
    text = "\n".join([f"module attributes {{{attr}}} {{", defs, "  func.func @kernel() {", *e.lines, "    return", "  }", "}", ""])
    lims = []
    for _ in range(3):
        lim = {"max_drives": rng.choice([2, 2, 3]), "max_readouts": rng.choice([1, 1, 2])}
        if rng.random() < 0.5: lim["switch_penalty"] = rng.choice([1, 2, 4])
        if rng.random() < 0.3: lim["readout_latency"] = rng.choice([10, 30, 101])
        lims.append(lim)
    return text, [("alap_rcp", lims[0]), ("alap_rcp", lims[1]), ("alap_rcp", lims[2]), ("alap", {}), ("rcp", dict(lims[0]))]


def program_s(seed: int):
    """Set S (read 5): set R with some loops (inner, outer, nested) stating a period (pulse.period_cycles)."""
    return program_r(seed, stated=True)


def program_r(seed: int, stated: bool = False):
    """Set R (E4-UNC read 4): aimed at the walk under the last end. Owned controllers (starts uncertain, 70%) or
    not (one controller, or every start known), two to four loops of h/x on two lines with a carried phase, a
    late-held line (wait 300-9000, then a drive or readout) after loops and at the end so a tail passes the last
    operation, several loops after such a tail, and some loops nested in an outer loop of 3-40 rounds; alap_rcp
    with switch_penalty 4 often, plus alap and rcp."""
    from gen import Gen, D, R, T
    rng = random.Random(seed)
    srng = random.Random(seed * 7919 + 1)
    def state(periods=(240, 360, 600, 1200, 4800)):
        if stated and srng.random() < 0.5:
            e.lines[-1] += f" {{pulse.period_cycles = {srng.choice(periods)} : i64}}"
    owned = rng.random() < 0.7
    if owned:
        grids = list(rng.choice(GRIDS))
    else:
        grids = list(rng.choice([(4,), (3,), (4, 3), (4, 3, 5)]))
    n = len(grids)
    qudits = rng.choice([3, 4])
    owners = [q % n for q in range(qudits)]; rng.shuffle(owners)
    ctrls = []
    for g in grids:
        f = [f"grid_cycles = {g}"] if g > 1 else []
        if owned: f.append(f"start_uncertainty_cycles = {rng.choice([1, 1, 2, 3])}")
        if rng.random() < 0.3: f.append(f"peer_latency_cycles = {rng.choice([0, 10, 45])}")
        ctrls.append("#pulse.controller<" + ", ".join(f) + ">" if f else "#pulse.controller<>")
    lines = []
    for q, o in enumerate(owners):
        for k in ("drive", "readout"):
            dl = f", delay_cycles = {rng.choice([1, 3, 7])}" if rng.random() < 0.3 else ""
            lines.append(f"#pulse.line<{k}, qudits = [{q}], controller = {o}{dl}>")
    attr = ("pulse.control_system = #pulse.control_system<clock_period_fs = 1000000,"
            f" lines = [{', '.join(lines)}], controllers = [{', '.join(ctrls)}]>")
    form = rng.choice(["kept", "in_place"])
    e = Gen(rng, form, None); e.rcp = True
    for q in range(qudits):
        e.op(f"%q{q} = pulse.qudit_alloc {{qudit = {q} : i64}} : !pulse.qudit")
    st = {}
    for q in range(qudits):
        l, t = e.name(), e.name(); e.op(f"{l}, {t} = pulse.get_drive_line %q{q} : (!pulse.qudit) -> ({D}, {T})"); st[("d", q)] = (l, t)
        l, t = e.name(), e.name(); e.op(f"{l}, {t} = pulse.get_readout_line %q{q} : (!pulse.qudit) -> ({R}, {T})"); st[("r", q)] = (l, t)
    keys = sorted(st)
    dkeys = [k for k in keys if k[0] == "d"]
    meas = []

    def hold(s):
        for k in rng.sample(keys, rng.choice([1, 1, 2])):
            e.s_wait(s, k, rng.choice([300, 700, 2000, 9000]) + rng.choice([0, 1, 2, 3]))
            if k[0] == "d": e.s_drive(s, k, rng.choice([24, 40]))
            else: e.s_readout(s, k, meas)

    def loop(s, acc, rounds, body_extra):
        a = rng.choice(dkeys)
        others = [k for k in dkeys if owners[k[1]] != owners[a[1]]] or [k for k in dkeys if k != a]
        dk = [a, rng.choice(others)]
        lk = list(dk)
        if rng.random() < 0.4: lk.append(("r", rng.randrange(qudits)))
        z, o, c = e.name(), e.name(), e.name()
        e.op(f"{z} = arith.constant 0 : index"); e.op(f"{o} = arith.constant 1 : index"); e.op(f"{c} = arith.constant {rounds} : index")
        ins = {k: (e.name(), e.name()) for k in lk}
        ia = e.name()
        types = ", ".join(f"{e.kind(k)}, {T}" for k in lk) + ", f64"
        args = ", ".join(f"{ins[k][i]} = {s[k][i]}" for k in lk for i in (0, 1)) + f", {ia} = {acc}"
        out = e.name()
        e.op(f"{out}:{2 * len(lk) + 1} = scf.for {e.name()} = {z} to {c} step {o} iter_args({args}) -> ({types}) {{")
        e.indent += "  "; e.depth += 1
        sub = dict(ins); lm = []
        t2 = e.name(); e.op(f"{t2} = pulse.shift_phase {sub[dk[0]][1]}, {ia} : {T}, f64 -> {T}"); sub[dk[0]] = (sub[dk[0]][0], t2)
        step = e.number(round(rng.uniform(0.01, 0.5), 3)); na = e.name(); e.op(f"{na} = arith.addf {ia}, {step} : f64")
        if rng.random() < 0.75:
            pair = [("h", dk[0]), ("x", dk[1])] if rng.random() < 0.7 else [("x", dk[0]), ("h", dk[1])]
            for g, k in pair:
                gate = GATES[g]
                if form == "kept": e.gates.add(g)
                left = Program._apply(e, form, gate, [sub[k]]); sub[k] = left[0]
        else:
            for _ in range(rng.randint(1, 3)): e.s_gate(sub, dk)
        rk = [k for k in lk if k[0] == "r"]
        if rk and rng.random() < 0.4:
            e.s_readout(sub, rk[0], lm)
            if rng.random() < 0.5: e.s_if(sub, dk, lm)
        body_extra(sub, dk)
        e.op("scf.yield " + ", ".join(f"{sub[k][0]}, {sub[k][1]}" for k in lk) + f", {na} : {types}")
        e.indent = e.indent[:-2]; e.depth -= 1; e.op("}"); state()
        for i, k in enumerate(lk):
            s[k] = (f"{out}#{2 * i}", f"{out}#{2 * i + 1}")
        return f"{out}#{2 * len(lk)}"

    acc = e.number(0.0)
    if rng.random() < 0.4: hold(st)
    for li in range(rng.choice([2, 3, 3, 4])):
        if rng.random() < 0.25:
            # an outer loop of a few rounds around an owned loop (and a held line in the outer round sometimes)
            outer = rng.choice([3, 7, 40])
            z, o, c = e.name(), e.name(), e.name()
            e.op(f"{z} = arith.constant 0 : index"); e.op(f"{o} = arith.constant 1 : index"); e.op(f"{c} = arith.constant {outer} : index")
            ins = {k: (e.name(), e.name()) for k in keys}
            ia = e.name()
            types = ", ".join(f"{e.kind(k)}, {T}" for k in keys) + ", f64"
            args = ", ".join(f"{ins[k][i]} = {st[k][i]}" for k in keys for i in (0, 1)) + f", {ia} = {acc}"
            out = e.name()
            e.op(f"{out}:{2 * len(keys) + 1} = scf.for {e.name()} = {z} to {c} step {o} iter_args({args}) -> ({types}) {{")
            e.indent += "  "; e.depth += 1
            sub = dict(ins)
            na = loop(sub, ia, rng.choice([40, 200, 600]), lambda s_, d_: None)
            if rng.random() < 0.5: e.s_readout(sub, rng.choice([k for k in keys if k[0] == "r"]), [])
            e.op("scf.yield " + ", ".join(f"{sub[k][0]}, {sub[k][1]}" for k in keys) + f", {na} : {types}")
            e.indent = e.indent[:-2]; e.depth -= 1; e.op("}"); state((600000, 3600000))
            for i, k in enumerate(keys):
                st[k] = (f"{out}#{2 * i}", f"{out}#{2 * i + 1}")
            acc = f"{out}#{2 * len(keys)}"
        else:
            extra = (lambda s_, d_: e.s_loop(s_, d_, [], 20)) if rng.random() < 0.15 else (lambda s_, d_: None)
            acc = loop(st, acc, rng.choice([600, 2000, 2000, 5000]), extra)
        if rng.random() < 0.5: hold(st)
    # a tail past the last operation: a late-held line at the end, or a final readout
    if rng.random() < 0.7: hold(st)
    if rng.random() < 0.5: e.s_readout(st, rng.choice([k for k in keys if k[0] == "r"]), meas)
    defs = "\n".join(GATES[g].function() for g in sorted(e.gates)) if e.gates else ""
    text = "\n".join([f"module attributes {{{attr}}} {{", defs, "  func.func @kernel() {", *e.lines, "    return", "  }", "}", ""])
    lims = []
    for _ in range(3):
        lim = {"max_drives": rng.choice([2, 2, 3]), "max_readouts": rng.choice([1, 2])}
        if rng.random() < 0.6: lim["switch_penalty"] = rng.choice([1, 2, 4, 4])
        if rng.random() < 0.25: lim["readout_latency"] = rng.choice([10, 30, 101])
        lims.append(lim)
    return text, [("alap_rcp", lims[0]), ("alap_rcp", lims[1]), ("alap_rcp", lims[2]), ("alap", {}), ("rcp", dict(lims[0]))]
