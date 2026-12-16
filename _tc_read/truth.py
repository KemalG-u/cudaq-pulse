"""Ground truth per measurement outcome, from a lowered program's printed MLIR.

Independent of the compiler's walks and of tests/explain.py. Each path picks
an arm for every scf.if it meets; loops run all their trips, every op at
start_cycles + sum(i_k * period_k). The tone model: a change at s takes
effect at max(s, reach), reach being the latest end of a drive on the tone
on THIS path; between effects the tone turns at (f - f_ref). Rows are keyed
(start, line, kind) -> (frequency, phase).
"""

from __future__ import annotations

import math
import re
from fractions import Fraction

OP = re.compile(r"^\s*(?:(?P<res>%[\w#:, %]+?)\s*=\s*)?(?P<op>[a-z_]+\.[a-z_]+)\b(?P<rest>.*)$")
OPERAND = re.compile(r"%[\w]+(?:#\d+)?")


class Node:
    def __init__(self, op, res, rest):
        self.op, self.res, self.rest = op, res, rest
        head = rest.split("<{")[0].split(" {")[0].split(" : ")[0].split(" -> ")[0]
        self.operands = OPERAND.findall(head)
        self.blocks = []  # for: [body]; if: [then, else]


def results(text):
    names = []
    for part in (text or "").split(","):
        part = part.strip()
        if ":" in part:
            base, n = part.split(":")
            names += [f"{base}#{i}" for i in range(int(n))]
        elif part:
            names.append(part)
    return names


def parse(text):
    stack = None
    for raw in text.splitlines():
        s = raw.strip()
        if stack is None:
            if s.startswith("func.func @main"):
                stack = [([], None)]
            continue
        if s == "} else {":
            stack[-1][1].blocks.append([])
            stack[-1] = (stack[-1][1].blocks[-1], stack[-1][1])
            continue
        if s == "}" or s.startswith("} {") or s.startswith("} attributes"):
            if len(stack) == 1:
                return stack[0][0]
            stack.pop()
            continue
        m = OP.match(raw)
        if m is None:
            continue
        n = Node(m.group("op"), results(m.group("res")), m.group("rest"))
        stack[-1][0].append(n)
        if s.endswith("{") and n.op in ("scf.for", "scf.if"):
            n.blocks.append([])
            stack.append((n.blocks[-1], n))
    raise ValueError("unparsed")


class Tone:
    def __init__(self, hz, phase):
        self.ref = hz
        self.f = hz
        self.p0 = phase  # radians at t0
        self.t0 = 0
        self.reach = 0
        self.last_drive_start = 0

    def at(self, t, sec):
        return self.p0 + 2 * math.pi * float(Fraction(self.f - self.ref) * (t - self.t0) * sec)


class Path:
    def __init__(self, text, lines, choose):
        period = int(re.search(r"clock_period_fs = (\d+)", text).group(1))
        self.sec = Fraction(period, 10**15)
        self.index = {(l["role"], l["qudit"]): l["line"] for l in lines}
        self.choose = choose
        self.const = {}
        self.qudit = {}
        self.out = {}
        self.overlap = False
        self.ops = parse(text)

    def run(self):
        self.block(self.ops, {}, ())
        return self.out

    def start(self, n, iters):
        m = re.search(r"start_cycles = (-?\d+)", n.rest)
        if m is None:
            return None
        s = int(m.group(1))
        p = re.search(r"period_cycles = array<i64: ([-\d, ]+)>", n.rest)
        if p:
            periods = [int(x) for x in p.group(1).split(",")]
            # periods of the loops around the op, outermost first
            its = iters[-len(periods):] if periods else ()
            s += sum(i * q for i, q in zip(its, periods, strict=True))
        return s

    def block(self, ops, env, iters):
        for n in ops:
            y = self.node(n, env, iters)
            if y is not None:
                return y
        return []

    def node(self, n, env, iters):
        op, rest, ops, res = n.op, n.rest, n.operands, n.res
        if op == "arith.constant":
            m = re.match(r"\s*([-+0-9.eEinfa]+|true|false)", rest)
            if m and (": f64" in rest):
                self.const[res[0]] = float(m.group(1))
            elif m and (": index" in rest or ": i64" in rest):
                self.const[res[0]] = int(m.group(1))
        elif op == "pulse.qudit_alloc":
            self.qudit[res[0]] = int(re.search(r"qudit = (\d+)", rest).group(1))
        elif op in ("pulse.get_drive_line", "pulse.get_readout_line"):
            role = "drive" if op == "pulse.get_drive_line" else "readout"
            hz = float(re.search(r"frequency_hz = ([^ ]+) ", rest).group(1))
            env[res[0]] = self.index.get((role, self.qudit[ops[0]]))
            env[res[1]] = Tone(hz, 0.0)
        elif op == "pulse.tone":
            env[res[0]] = Tone(self.const[ops[0]], self.const[ops[1]])
        elif op in ("pulse.wait", "pulse.sync"):
            for a, b in zip(ops, res, strict=False):
                env[b] = env.get(a)
        elif op in ("pulse.shift_phase", "pulse.set_phase", "pulse.shift_frequency", "pulse.set_frequency"):
            t = env[ops[0]]
            v = self.const[ops[1]]
            s = self.start(n, iters)
            e = max(s, t.reach)
            if e < t.t0:
                e = t.t0  # changes in program order
            t.p0, t.t0 = t.at(e, self.sec), e
            if op == "pulse.shift_phase":
                t.p0 += v
            elif op == "pulse.set_phase":
                t.p0 = v
            elif op == "pulse.shift_frequency":
                t.f += v
            else:
                t.f = v
            env[res[0]] = t
        elif op in ("pulse.drive", "pulse.readout"):
            line, t = env[ops[0]], env[ops[2]]
            s = self.start(n, iters)
            if s < t.t0:
                self.overlap = True
            off = re.search(r"frame_phase_offset = ([^ :}>,]+)", rest)
            if off:
                t.p0 += float(off.group(1))  # a shift the drive carries: it stays
            ph = t.at(s, self.sec)
            kind = "drive" if op == "pulse.drive" else "readout"
            self.out[(s, line, kind)] = (t.f, ph)
            if op == "pulse.drive":
                d = int(re.search(r"duration_cycles = (\d+)", rest).group(1))
                if s < t.reach:
                    self.overlap = True
                t.reach = max(t.reach, s + d)
            env[res[0]] = line
            env[res[1]] = t
            for r in res[2:]:
                env[r] = None
        elif op == "pulse.is_set":
            env[res[0]] = "bit"
        elif op == "scf.if":
            arm = 0 if self.choose() else 1
            blocks = n.blocks + [[]] * (2 - len(n.blocks))
            y = self.block(blocks[arm], env, iters) if blocks[arm] else []
            for r, v in zip(res, y, strict=False):
                env[r] = v
        elif op == "scf.for":
            m = re.search(r"%\w+ = (%\w+) to (%\w+) step (%\w+) iter_args\((.*)\) ->", rest)
            lo, hi, st = (self.const[m.group(i)] for i in (1, 2, 3))
            pairs = [p.split(" = ") for p in m.group(4).split(", ")]
            args = [a.strip() for a, _ in pairs]
            vals = [env.get(b.strip()) for _, b in pairs]
            for i in range(lo, hi, st):
                for a, v in zip(args, vals, strict=True):
                    env[a] = v
                # start_cycles are those of the loop's first trip (its lower bound)
                vals = self.block(n.blocks[0], env, (*iters, (i - lo) // st))
            for r, v in zip(res, vals, strict=False):
                env[r] = v
        elif op == "scf.yield":
            return [env.get(o) for o in ops]
        return None
