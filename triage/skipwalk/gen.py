"""Random Pulse MLIR programs with loops on several controllers' grids (read 1 of E4)."""
from __future__ import annotations
import math, random
from tests._calls_kept_programs import Emitter, GATES, Program

D = "!pulse.drive_line"; R = "!pulse.readout_line"; T = "!pulse.tone"; W = "!pulse.waveform"
M = "!pulse.measurement"
GRIDS = [1, 2, 3, 4, 5, 6, 8, 12]
CYCLES = [8, 12, 16, 20, 24, 30, 40, 41, 66, 100]


class Gen(Emitter):
    def __init__(self, rng, form, kinds):
        super().__init__("    ")
        self.rng = rng; self.form = form; self.gates = set(); self.kinds = kinds
        self.walked = 1  # product bound of rounds, for the walking reference
        self.depth = 0

    def kind(self, key):
        return D if key[0] == "d" else R

    def ic(self, v):
        m = self.name(); self.op(f"{m} = arith.constant {v} : i64"); return m

    def wave(self, cyc):
        c = self.ic(cyc); a = self.number(round(self.rng.uniform(0.05, 0.4), 3)); z = self.number(0.0)
        m = self.name(); self.op(f"{m} = pulse.square {c}, {a}, {z} : i64, f64, f64 -> {W}"); return m

    def s_drive(self, st, key, cyc=None):
        cyc = cyc or self.rng.choice(CYCLES)
        l, t = st[key]; w = self.wave(cyc); a, b = self.name(), self.name()
        self.op(f"{a}, {b} = pulse.drive {l}, {w}, {t} : {D}, {W}, {T} -> {D}, {T}")
        st[key] = (a, b)

    def s_wait(self, st, key, cyc=None):
        cyc = cyc or self.rng.choice(CYCLES)
        k = self.kind(key); l, t = st[key]; c = self.ic(cyc); du = self.name()
        self.op(f"{du} = pulse.duration_from_int {c} : (i64) -> !pulse.duration")
        m = self.name(); self.op(f"{m} = pulse.wait {l}, {du} : ({k}, !pulse.duration) -> {k}")
        st[key] = (m, t)

    def s_sync(self, st, keys):
        m = self.name(); ks = ", ".join(self.kind(k) for k in keys)
        self.op(f"{m}:{len(keys)} = pulse.sync {', '.join(st[k][0] for k in keys)} : {ks} -> {ks}")
        for i, k in enumerate(keys):
            st[k] = (f"{m}#{i}", st[k][1])

    def s_rz(self, st, key):
        v = self.number(round(self.rng.uniform(0, 3), 3)); t = self.name()
        self.op(f"{t} = pulse.shift_phase {st[key][1]}, {v} : {T}, f64 -> {T}")
        st[key] = (st[key][0], t)

    def s_readout(self, st, key, meas):
        cyc = self.rng.choice([40, 100, 200])
        l, t = st[key]; w = self.wave(cyc); a, b, m = self.name(), self.name(), self.name()
        self.op(f"{a}, {b}, {m} = pulse.readout {l}, {w}, {t}, iq : {R}, {W}, {T} -> {R}, {T}, {M}")
        st[key] = (a, b); meas.append(m)

    def s_gate(self, st, dkeys):
        rng = self.rng
        if len(dkeys) >= 2 and rng.random() < 0.5:
            g = rng.choice(["cx", "cx_tuned", "cz"]); keys = rng.sample(dkeys, 2)
        else:
            g = rng.choice(["x", "h", "y"]); keys = [rng.choice(dkeys)]
        gate = GATES[g]
        form = self.form if self.form != "mixed" else rng.choice(["kept", "in_place", "blocks"])
        if form == "blocks" and self.rcp:
            form = "kept"
        if form == "kept":
            self.gates.add(g)
        left = Program._apply(self, form, gate, [st[k] for k in keys])
        for k, v in zip(keys, left):
            st[k] = v

    def body(self, st, keys, meas, n, rounds_left):
        rng = self.rng
        dkeys = [k for k in keys if k[0] == "d"]; rkeys = [k for k in keys if k[0] == "r"]
        for _ in range(n):
            x = rng.random()
            if x < 0.22 and dkeys:
                self.s_drive(st, rng.choice(dkeys))
            elif x < 0.30:
                self.s_wait(st, rng.choice(keys))
            elif x < 0.40 and len(keys) >= 2:
                self.s_sync(st, rng.sample(keys, rng.choice([2, 2, 3]) if len(keys) > 2 else 2))
            elif x < 0.45 and dkeys:
                self.s_rz(st, rng.choice(dkeys))
            elif x < 0.62 and dkeys:
                self.s_gate(st, dkeys)
            elif x < 0.70 and rkeys:
                self.s_readout(st, rng.choice(rkeys), meas)
            elif x < 0.82 and meas and self.depth < 3:
                self.s_if(st, keys, meas)
            elif x < 0.97 and self.depth < 2 and rounds_left > 2:
                self.s_loop(st, keys, meas, rounds_left)
            elif dkeys:
                self.s_drive(st, rng.choice(dkeys))

    def s_if(self, st, keys, meas):
        rng = self.rng
        m = rng.choice(meas)
        bit = self.name(); self.op(f"{bit} = pulse.is_set {m} : {M} -> i1")
        arm_keys = [k for k in keys if k[0] == "d"]
        arm_keys = rng.sample(arm_keys, rng.randint(1, len(arm_keys))) if arm_keys else []
        if not arm_keys:
            return
        types = ", ".join(f"{self.kind(k)}, {T}" for k in arm_keys)
        out = self.name()
        self.op(f"{out}:{2 * len(arm_keys)} = scf.if {bit} -> ({types}) {{")
        self.depth += 1; self.indent += "  "
        for arm in (0, 1):
            if arm:
                self.indent = self.indent[:-2]; self.op("} else {"); self.indent += "  "
            sub = dict(st)
            if rng.random() < 0.75:
                self.body(sub, arm_keys, [], rng.randint(1, 3), 1)
            self.op("scf.yield " + ", ".join(f"{sub[k][0]}, {sub[k][1]}" for k in arm_keys) + f" : {types}")
        self.indent = self.indent[:-2]; self.depth -= 1
        self.op("}")
        for i, k in enumerate(arm_keys):
            st[k] = (f"{out}#{2 * i}", f"{out}#{2 * i + 1}")

    def s_loop(self, st, keys, meas, rounds_left):
        rng = self.rng
        trips = rng.choice([2, 3, 5, 7, 40, 100, 1000, 5000, 10000])
        trips = max(2, min(trips, rounds_left))
        carried = rng.sample(keys, rng.randint(1, len(keys)))
        z, o, c = self.name(), self.name(), self.name()
        self.op(f"{z} = arith.constant 0 : index"); self.op(f"{o} = arith.constant 1 : index")
        self.op(f"{c} = arith.constant {trips} : index")
        inner = {k: (self.name(), self.name()) for k in carried}
        types = ", ".join(f"{self.kind(k)}, {T}" for k in carried)
        args = ", ".join(f"{inner[k][i]} = {st[k][i]}" for k in carried for i in (0, 1))
        out = self.name()
        self.op(f"{out}:{2 * len(carried)} = scf.for {self.name()} = {z} to {c} step {o} iter_args({args}) -> ({types}) {{")
        self.depth += 1; self.indent += "  "
        sub = dict(inner)
        self.body(sub, carried, list(meas), rng.randint(1, 5), rounds_left // trips)
        self.op("scf.yield " + ", ".join(f"{sub[k][0]}, {sub[k][1]}" for k in carried) + f" : {types}")
        self.indent = self.indent[:-2]; self.depth -= 1
        self.op("}")
        for i, k in enumerate(carried):
            st[k] = (f"{out}#{2 * i}", f"{out}#{2 * i + 1}")


def machine_attr(rng, qudits, delays=True):
    n = rng.choice([1, 2, 2, 3, 3])
    grids = [rng.choice(GRIDS) for _ in range(n)]
    owners = [rng.randrange(n) for _ in range(qudits)]
    if rng.random() < 0.1:
        owners[rng.randrange(qudits)] = None
    uncertain = rng.random() < 0.3
    ctrls = []
    for g in grids:
        f = []
        if g > 1: f.append(f"grid_cycles = {g}")
        if rng.random() < 0.6: f.append(f"feedback_latency_cycles = {rng.choice([0, 7, 20, 50])}")
        if n > 1 and rng.random() < 0.8: f.append(f"peer_latency_cycles = {rng.choice([0, 10, 45])}")
        if uncertain and rng.random() < 0.7: f.append(f"start_uncertainty_cycles = {rng.choice([1, 2, 3])}")
        ctrls.append("#pulse.controller<" + ", ".join(f) + ">")
    lines = []
    for q, o in enumerate(owners):
        if o is None: continue
        for kind in ("drive", "readout"):
            dl = f", delay_cycles = {rng.choice([1, 3, 7])}" if delays and rng.random() < 0.15 else ""
            lines.append(f"#pulse.line<{kind}, qudits = [{q}], controller = {o}{dl}>")
    return ("pulse.control_system = #pulse.control_system<clock_period_fs = 1000000,"
            f" lines = [{', '.join(lines)}], controllers = [{', '.join(ctrls)}]>"), grids, owners


def program(seed: int, budget: int = 200_000):
    """(text, description) of a random program."""
    rng = random.Random(seed)
    qudits = rng.choice([2, 3, 3, 4])
    form = rng.choice(["kept", "kept", "in_place", "blocks", "mixed"])
    policy = rng.choice(["asap", "alap", "rcp", "alap_rcp"])
    attr, grids, owners = machine_attr(rng, qudits, delays=form in ("in_place", "blocks"))
    e = Gen(rng, form, None)
    e.rcp = "rcp" in policy
    for q in range(qudits):
        e.op(f"%q{q} = pulse.qudit_alloc {{qudit = {q} : i64}} : !pulse.qudit")
    st = {}
    for q in range(qudits):
        l, t = e.name(), e.name()
        e.op(f"{l}, {t} = pulse.get_drive_line %q{q} : (!pulse.qudit) -> ({D}, {T})"); st[("d", q)] = (l, t)
    for q in range(qudits):
        if rng.random() < 0.6:
            l, t = e.name(), e.name()
            e.op(f"{l}, {t} = pulse.get_readout_line %q{q} : (!pulse.qudit) -> ({R}, {T})"); st[("r", q)] = (l, t)
    keys = sorted(st)
    meas = []
    # a measurement from before every loop, often late (late-binding outside bound)
    rkeys = [k for k in keys if k[0] == "r"]
    if rkeys and rng.random() < 0.5:
        k = rng.choice(rkeys)
        if rng.random() < 0.6:
            e.s_wait(st, k, rng.choice([500, 5000, 66 * 5000, 180 * 5000 + 7]))
        e.s_readout(st, k, meas)
    # late offsets on some lines
    for k in keys:
        if rng.random() < 0.25:
            e.s_wait(st, k, rng.choice([97, 1000, 66 * 5000 + 13, 114 * 5000]))
    e.body(st, keys, meas, rng.randint(2, 6), budget)
    # guarantee at least one loop at top
    if "scf.for" not in "\n".join(e.lines):
        e.s_loop(st, keys, meas, budget)
    for k in keys:
        if rng.random() < 0.2:
            e.s_wait(st, k, rng.choice([97, 1000, 5000 * 66]))
    if rng.random() < 0.4 and len(keys) >= 2:
        e.s_sync(st, rng.sample(keys, 2))
    if rng.random() < 0.3:
        e.body(st, keys, [], rng.randint(1, 3), 1)
    defs = "\n".join(GATES[g].function() for g in sorted(e.gates)) if e.gates else ""
    text = "\n".join([f"module attributes {{{attr}}} {{", defs, "  func.func @kernel() {", *e.lines,
                      "    return", "  }", "}", ""])
    limits = {}
    if "rcp" in policy:
        limits = {"max_drives": rng.choice([1, 2, 2, 3]), "max_readouts": rng.choice([1, 2])}
        if rng.random() < 0.3:
            limits["switch_penalty"] = rng.choice([1, 4])
    if rng.random() < 0.2:
        limits["readout_latency"] = rng.choice([10, 30])
    return text, policy, limits, dict(grids=grids, owners=owners, form=form)


def program2(seed: int):
    """The calls-kept generator's programs on its machines, loops of many rounds."""
    from tests._calls_kept_programs import generate, machines, Machine
    rng = random.Random(seed)
    p = generate(1, seed)[0]
    mach = machines(1, seed + 7)[0]
    if rng.random() < 0.3:
        mach = Machine(rng.choice([(4, 3, 5), (4, 6), (3, 5), (2, 3, 4)]), mach.owners)
    p.runs = [(rng.choice([7, 100, 1000, 10000]) if t is not None else None, s) for t, s in p.runs]
    if not any(t for t, _ in p.runs):
        p.runs.append((rng.choice([100, 1000, 10000]), [("y", (0,), 0), ("cx", (0, 1), 0)]))
    policy = rng.choice(["asap", "alap", "rcp", "alap_rcp"])
    form = rng.choice(["kept", "in_place"] + ([] if "rcp" in policy else ["blocks"]))
    limits = {"max_drives": rng.choice([1, 2, 3]), "max_readouts": 1} if "rcp" in policy else {}
    return p.text(form, mach), policy, limits, dict(grids=mach.grids, owners=mach.owners, form=form)
