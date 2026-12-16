"""Reader's own generator (CALDB-E read 1): programs of calls on several
controllers, with measured branches, loops, kernel syncs and tone changes,
written as calls ("kept") and with each gate's operations in place.

Every definition is "tight": its own schedule is the as-soon-as-possible
schedule of its operations on lines that start an operation every cycle,
except GAP (a writer's gap without a wait) and LATE (not rigid), which are
marked so the comparison knows what to expect."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

D, R, T, W = "!pulse.drive_line", "!pulse.readout_line", "!pulse.tone", "!pulse.waveform"
M = "!pulse.measurement"


SCALE = 1  # p7 sets 12: every duration and start times SCALE, the gap gate's 7 cycles kept


class E:
    def __init__(self, indent="    ", timed=False):
        self.lines, self.indent, self.timed, self.n = [], indent, timed, 0

    def nm(self):
        self.n += 1
        return f"%v{self.n}"

    def op(self, s):
        self.lines.append(self.indent + s)

    def at(self, start, cycles):
        return (f" <{{duration_cycles = {cycles * SCALE} : i64, start_cycles = {round(start * SCALE)} : i64}}>"
                if self.timed else "")

    def sq(self, cycles, amp):
        c, a, z, w = self.nm(), self.nm(), self.nm(), self.nm()
        self.op(f"{c} = arith.constant {cycles * SCALE} : i64")
        self.op(f"{a} = arith.constant {amp} : f64")
        self.op(f"{z} = arith.constant 0.0 : f64")
        self.op(f"{w} = pulse.square {c}, {a}, {z} : i64, f64, f64 -> {W}")
        return w

    def drive(self, ln, cycles, amp, start=0):
        w, l, t = self.sq(cycles, amp), self.nm(), self.nm()
        self.op(f"{l}, {t} = pulse.drive {ln[0]}, {w}, {ln[1]}{self.at(start, cycles)} : {D}, {W}, {T} -> {D}, {T}")
        return (l, t)

    def readout(self, ln, cycles, amp, start=0):
        w, l, t, m = self.sq(cycles, amp), self.nm(), self.nm(), self.nm()
        self.op(
            f"{l}, {t}, {m} = pulse.readout {ln[0]}, {w}, {ln[1]}, iq{self.at(start, cycles)}"
            f" : {R}, {W}, {T} -> {R}, {T}, {M}"
        )
        return (l, t), m

    def wait(self, ln, cycles, start=0):
        c, d, l = self.nm(), self.nm(), self.nm()
        self.op(f"{c} = arith.constant {cycles * SCALE} : i64")
        self.op(f"{d} = pulse.duration_from_int {c} : (i64) -> !pulse.duration")
        self.op(f"{l} = pulse.wait {ln[0]}, {d}{self.at(start, cycles)} : ({D}, !pulse.duration) -> {D}")
        return (l, ln[1])

    def sync(self, a, b, kinds=(D, D)):
        s = self.nm()
        self.op(f"{s}:2 = pulse.sync {a[0]}, {b[0]} : {kinds[0]}, {kinds[1]} -> {kinds[0]}, {kinds[1]}")
        return (f"{s}#0", a[1]), (f"{s}#1", b[1])

    def phase(self, ln, value, start=0):
        v, t = self.nm(), self.nm()
        self.op(f"{v} = arith.constant {value} : f64")
        self.op(f"{t} = pulse.shift_phase {ln[1]}, {v}{self.at(start, 0)} : {T}, f64 -> {T}")
        return (ln[0], t)


# name -> (qudits, readout?, body(e, lines) -> (lines, measurement|None), tight, rigid)
def _x(e, L):
    return [e.drive(L[0], 40, 0.25, 0)], None


def _xw(e, L):
    a = e.drive(L[0], 24, 0.2, 0)
    a = e.wait(a, 16, 24)
    return [e.drive(a, 24, 0.2, 40)], None


def _ph(e, L):
    a = e.phase(L[0], 0.7, 0)
    a = e.drive(a, 36, 0.15, 0)
    return [e.phase(a, 0.3, 36)], None


def _gap(e, L):
    a = e.drive(L[0], 30, 0.2, 0)
    return [e.drive(a, 30, 0.2, 30 + 7 / SCALE)], None


def _cx(e, L):
    c, t = e.sync(L[0], L[1])
    t = e.drive(t, 30, 0.2, 0)
    c, t = e.sync(c, t)
    return [c, t], None


def _cxx(e, L):
    c, t = e.sync(L[0], L[1])
    c = e.drive(c, 20, 0.1, 0)
    t = e.drive(t, 26, 0.12, 0)
    c, t = e.sync(c, t)
    return [c, t], None


def _cxw(e, L):
    c, t = e.sync(L[0], L[1])
    t = e.drive(t, 18, 0.2, 0)
    c = e.wait(c, 10, 0)
    c, t = e.sync(c, t)
    c = e.drive(c, 14, 0.2, 18)
    c, t = e.sync(c, t)
    return [c, t], None


def _late(e, L):
    t = e.drive(L[1], 40, 0.15, 0)
    c, t = e.sync(L[0], t)
    c = e.drive(c, 24, 0.15, 40)
    return [c, t], None


def _mz(e, L):
    r, m = e.readout(L[0], 100, 0.05, 0)
    return [r], m


GATES = {
    "x": (1, False, _x, True, True),
    "xw": (1, False, _xw, True, True),
    "ph": (1, False, _ph, True, True),
    "gap": (1, False, _gap, False, True),
    "cx": (2, False, _cx, True, True),
    "cxx": (2, False, _cxx, True, True),
    "cxw": (2, False, _cxw, True, True),
    "late": (2, False, _late, True, False),
    "mz": (1, True, _mz, True, True),
}


def definition(name):
    q, ro, body, _, _ = GATES[name]
    e = E(timed=True)
    kind = R if ro else D
    L = [(f"%l{i}", f"%t{i}") for i in range(q)]
    left, m = body(e, L)
    ends = []
    import re

    for cyc, st in re.findall(r"duration_cycles = (\d+) : i64, start_cycles = (\d+)", "\n".join(e.lines)):
        ends.append(int(cyc) + int(st))
    types = ", ".join([f"{kind}, {T}"] * q) + (f", {M}" if m else "")
    ret = ", ".join(n for ln in left for n in ln) + (f", {m}" if m else "")
    args = ", ".join(f"{l}: {kind}, {t}: {T}" for l, t in L)
    return "\n".join(
        [
            f"  func.func private @{name}({args}) -> ({types}) attributes {{pulse.length_cycles = {max(ends)} : i64,"
            " pulse.schedule_state = #pulse.schedule_state<timed>} {",
            *e.lines,
            f"    return {ret} : {types}",
            "  }",
        ]
    )


@dataclass
class Machine:
    grids: tuple
    owners: tuple  # per qudit: controller or None
    feedback: tuple
    peer: tuple

    def grid(self, q):
        o = self.owners[q]
        return math.lcm(*self.grids) if o is None else self.grids[o]

    def attribute(self):
        lines = ", ".join(
            f"#pulse.line<{k}, qudits = [{q}], controller = {o}>"
            for q, o in enumerate(self.owners)
            if o is not None
            for k in ("drive", "readout")
        )
        cs = []
        for g, f, p in zip(self.grids, self.feedback, self.peer):
            parts = []
            if g > 1:
                parts.append(f"grid_cycles = {g}")
            if f:
                parts.append(f"feedback_latency_cycles = {f}")
            if p:
                parts.append(f"peer_latency_cycles = {p}")
            cs.append("#pulse.controller<" + ", ".join(parts) + ">")
        return (
            "pulse.control_system = #pulse.control_system<clock_period_fs = 1000000,"
            f" lines = [{lines}], controllers = [{', '.join(cs)}]>"
        )


# A statement: ("g", name, qudits) | ("rz", q) | ("sync", a, b) | ("loop", n, [stmts]) | ("if", qread, [stmts])
@dataclass
class Prog:
    qudits: int
    stmts: list = field(default_factory=list)
    read_call: bool = True

    def names(self):
        out = set()

        def walk(ss):
            for s in ss:
                if s[0] == "g":
                    out.add(s[1])
                elif s[0] in ("loop",):
                    walk(s[2])
                elif s[0] == "if":
                    if self.read_call:
                        out.add("mz")
                    walk(s[2])

        walk(self.stmts)
        return out

    def tight(self):
        return not ({"gap", "late"} & self.names())

    def text(self, form, machine):
        e = E()
        st = {}
        for q in range(self.qudits):
            e.op(f"%q{q} = pulse.qudit_alloc {{qudit = {q} : i64}} : !pulse.qudit")
        for q in range(self.qudits):
            l, t = e.nm(), e.nm()
            e.op(f"{l}, {t} = pulse.get_drive_line %q{q} : (!pulse.qudit) -> ({D}, {T})")
            st[q] = (l, t)
        rd = {}
        for q in range(self.qudits):
            l, t = e.nm(), e.nm()
            e.op(f"{l}, {t} = pulse.get_readout_line %q{q} : (!pulse.qudit) -> ({R}, {T})")
            rd[q] = (l, t)
        self._stmts(e, form, self.stmts, st, rd)
        defs = "\n".join(definition(n) for n in sorted(self.names())) if form == "kept" else ""
        return "\n".join(
            [f"module attributes {{{machine.attribute()}}} {{", defs, "  func.func @kernel() {", *e.lines, "    return", "  }", "}", ""]
        )

    def _apply(self, e, form, name, lines):
        q, ro, body, _, _ = GATES[name]
        if form == "in_place" or (name == "mz" and not self.read_call):
            left, m = body(e, lines)
            return left, m
        kind = R if ro else D
        types = ", ".join([f"{kind}, {T}"] * q) + (f", {M}" if ro else "")
        args = ", ".join(n for ln in lines for n in ln)
        argt = ", ".join([f"{kind}, {T}"] * q)
        made = e.nm()
        count = 2 * q + (1 if ro else 0)
        e.op(f"{made}:{count} = pulse.call @{name}({args}) : ({argt}) -> ({types})")
        left = [(f"{made}#{2 * k}", f"{made}#{2 * k + 1}") for k in range(q)]
        return left, (f"{made}#{2 * q}" if ro else None)

    def _stmts(self, e, form, ss, st, rd):
        for s in ss:
            if s[0] == "g":
                name, on = s[1], s[2]
                left, _ = self._apply(e, form, name, [st[q] for q in on])
                for q, ln in zip(on, left):
                    st[q] = ln
            elif s[0] == "rz":
                st[s[1]] = e.phase(st[s[1]], 0.11)
            elif s[0] == "sync":
                a, b = s[1], s[2]
                st[a], st[b] = e.sync(st[a], st[b])
            elif s[0] == "loop":
                n, body = s[1], s[2]
                keys = [("d", q) for q in sorted(st)] + [("r", q) for q in sorted(rd)]
                cur = {k: (st if k[0] == "d" else rd)[k[1]] for k in keys}
                kinds = {k: (D if k[0] == "d" else R) for k in keys}
                z, o, c, out = e.nm(), e.nm(), e.nm(), e.nm()
                e.op(f"{z} = arith.constant 0 : index")
                e.op(f"{o} = arith.constant 1 : index")
                e.op(f"{c} = arith.constant {n} : index")
                inner = {k: (e.nm(), e.nm()) for k in keys}
                types = ", ".join(f"{kinds[k]}, {T}" for k in keys)
                ia = ", ".join(f"{inner[k][j]} = {cur[k][j]}" for k in keys for j in (0, 1))
                e.op(f"{out}:{2 * len(keys)} = scf.for {e.nm()} = {z} to {c} step {o} iter_args({ia}) -> ({types}) {{")
                e.indent += "  "
                sub = {k[1]: inner[k] for k in keys if k[0] == "d"}
                subr = {k[1]: inner[k] for k in keys if k[0] == "r"}
                self._stmts(e, form, body, sub, subr)
                e.op("scf.yield " + ", ".join(x for k in keys for x in (sub if k[0] == "d" else subr)[k[1]]) + f" : {types}")
                e.indent = e.indent[:-2]
                e.op("}")
                for i, k in enumerate(keys):
                    (st if k[0] == "d" else rd)[k[1]] = (f"{out}#{2 * i}", f"{out}#{2 * i + 1}")
            elif s[0] == "if":
                qr, body = s[1], s[2]
                left, m = self._apply(e, form, "mz", [rd[qr]])
                rd[qr] = left[0]
                bit = e.nm()
                e.op(f"{bit} = pulse.is_set {m} : {M} -> i1")
                touched = sorted({q for x in body for q in (x[2] if x[0] == "g" else (x[1],))})
                types = ", ".join([f"{D}, {T}"] * len(touched))
                out = e.nm()
                e.op(f"{out}:{2 * len(touched)} = scf.if {bit} -> ({types}) {{")
                e.indent += "  "
                sub = dict(st)
                self._stmts(e, form, body, sub, rd)
                e.op("scf.yield " + ", ".join(n for q in touched for n in sub[q]) + f" : {types}")
                e.indent = e.indent[:-2]
                e.op("} else {")
                e.op("  scf.yield " + ", ".join(n for q in touched for n in st[q]) + f" : {types}")
                e.op("}")
                for i, q in enumerate(touched):
                    st[q] = (f"{out}#{2 * i}", f"{out}#{2 * i + 1}")


def gen_prog(rng, qudits, allow=("x", "xw", "ph", "cx", "cxx", "cxw"), loops=True, branches=True):
    def stmts(k, depth=0, in_if=False):
        out = []
        for _ in range(k):
            r = rng.random()
            if loops and depth == 0 and r < 0.15:
                out.append(("loop", rng.choice([2, 3, 7]), stmts(rng.randrange(1, 4), depth + 1)))
            elif branches and depth <= 1 and not in_if and r < 0.30:
                out.append(("if", rng.randrange(qudits), [g for g in stmts(rng.randrange(1, 3), depth + 1, True) if g[0] == "g"] or [("g", "x", (rng.randrange(qudits),))]))
            elif r < 0.38 and not in_if:
                a, b = rng.sample(range(qudits), 2)
                out.append(("sync", a, b))
            elif r < 0.45 and not in_if:
                out.append(("rz", rng.randrange(qudits)))
            else:
                name = rng.choice(allow)
                n = GATES[name][0]
                out.append(("g", name, tuple(rng.sample(range(qudits), n))))
        return out

    return Prog(qudits, stmts(rng.randrange(2, 8)))


def gen_machine(rng, qudits):
    k = rng.choice([2, 2, 3])
    grids = tuple(rng.sample([1, 2, 3, 4, 5, 6, 8, 12], k))
    import os
    if os.environ.get("SAME_GRID"):
        grids = (int(os.environ["SAME_GRID"]),) * k
    owners = [q % k for q in range(qudits)]
    rng.shuffle(owners)
    if rng.random() < 0.15:
        owners[rng.randrange(qudits)] = None
    fb = tuple(rng.choice([0, 0, 4, 13, 30]) for _ in range(k))
    peer = tuple(rng.choice([0, 0, 7, 20]) for _ in range(k))
    if os.environ.get("UNIFORM_LAT"):
        fb, peer = (fb[0],) * k, (0,) * k
    if os.environ.get("SINGLE"):
        return Machine((int(os.environ["SINGLE"]),), tuple(0 for _ in owners), fb[:1], (0,))
    return Machine(grids, tuple(owners), fb, peer)
