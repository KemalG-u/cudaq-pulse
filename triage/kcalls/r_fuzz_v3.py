"""Random kernels that call definitions vs hand-written pulse.load shots."""
import os, sys, random, importlib.util, traceback, warnings, re
sys.path.insert(0, os.getcwd())
warnings.simplefilter("ignore")
import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.controller import DriveLine, ReadoutLine
from tests.test_calibration_definitions import _ALIASES, _TIMED, X, CX, MZ, MR, block, with_block

N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
SEED0 = int(sys.argv[2]) if len(sys.argv) > 2 else 1
SIM = os.environ.get("SIM", "1") == "1"
GEN = "/opt/dlami/nvme/kc/gen"
os.makedirs(GEN, exist_ok=True)

WIDE = (_ALIASES + """module {
  func.func @wide(%amp: f64, %width: i64, %q: !pulse.qudit) TIMED {
    %zero = arith.constant 0.0 : f64
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
    %w = pulse.square %width, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
        : !d, !pulse.waveform, !t -> !d, !t
    return
  }
}""").replace("TIMED", _TIMED)
GAP = (_ALIASES + """module {
  func.func @gap(%g: f64, %amp: f64, %q: !pulse.qudit) TIMED {
    %zero = arith.constant 0.0 : f64
    %n = arith.constant 16 : i64
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 16 : i64, start_cycles = 0 : i64}>
        : !d, !pulse.waveform, !t -> !d, !t
    %cycles = arith.fptosi %g : f64 to i64
    %length = pulse.duration_from_int %cycles : (i64) -> !pulse.duration
    %d2 = pulse.wait %d1, %length <{duration_cycles = 8 : i64, start_cycles = 16 : i64}> : (!d, !pulse.duration) -> !d
    %d3, %t3 = pulse.drive %d2, %w, %t1 <{duration_cycles = 16 : i64, start_cycles = 24 : i64}>
        : !d, !pulse.waveform, !t -> !d, !t
    return
  }
}""").replace("TIMED", _TIMED)
RZ = (_ALIASES + """module {
  func.func @rz(%phi: f64, %q: !pulse.qudit) TIMED {
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
    %t1 = pulse.shift_phase %t, %phi <{duration_cycles = 0 : i64, start_cycles = 0 : i64}> : !t, f64 -> !t
    return
  }
}""").replace("TIMED", _TIMED)
# two i64 values and a f64 value, mixed order
MIX = (_ALIASES + """module {
  func.func @mix(%n1: i64, %amp: f64, %n2: i64, %c: !pulse.qudit, %u: !pulse.qudit) TIMED {
    %zero = arith.constant 0.0 : f64
    %dc, %tc = pulse.get_drive_line %c : (!pulse.qudit) -> (!d, !t)
    %du, %tu = pulse.get_drive_line %u : (!pulse.qudit) -> (!d, !t)
    %w1 = pulse.square %n1, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %w2 = pulse.square %n2, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %dc1, %tc1 = pulse.drive %dc, %w1, %tc <{duration_cycles = 24 : i64, start_cycles = 0 : i64}>
        : !d, !pulse.waveform, !t -> !d, !t
    %du1, %tu1 = pulse.drive %du, %w2, %tu <{duration_cycles = 32 : i64, start_cycles = 4 : i64}>
        : !d, !pulse.waveform, !t -> !d, !t
    return
  }
}""").replace("TIMED", _TIMED)
CZ = open("examples/transmon/transmon_surface17_flux_cz_call.py").read().split('CZ = """', 1)[1].split('"""', 1)[0]

DEFS = {"x": X, "cx": CX, "mz": MZ, "mr": MR, "wide": WIDE, "gap": GAP, "rz": RZ, "mix": MIX, "cz": CZ}
# name -> (values [(name, kind, length)], n qudits, per-qudit uses (drive, readout), coupling, returns measurement)
SIG = {
    "x": ([("amp", "f64", False)], 1, [(1, 0)], 0, False),
    "wide": ([("amp", "f64", False), ("width", "i64", True)], 1, [(1, 0)], 0, False),
    "gap": ([("g", "f64", True), ("amp", "f64", False)], 1, [(1, 0)], 0, False),
    "rz": ([("phi", "f64", False)], 1, [(1, 0)], 0, False),
    "cx": ([("amp", "f64", False)], 2, [(1, 0), (1, 0)], 0, False),
    "mix": ([("n1", "i64", True), ("amp", "f64", False), ("n2", "i64", True)], 2, [(1, 0), (1, 0)], 0, False),
    "mz": ([("amp", "f64", False)], 1, [(1, 1)], 0, True),
    "mr": ([("amp", "f64", False)], 1, [(0, 1)], 0, True),
    "cz": ([("amplitude", "f64", False), ("transition", "f64", False), ("park", "f64", False),
            ("phase_aux", "f64", False), ("phase_data", "f64", False),
            ("plateau", "i64", True), ("edge", "i64", True), ("buffer", "i64", True)], 2, [(1, 0), (1, 0)], 2, False),
}

plain = pulse.quantum_system("transmon_surface17")
SYSTEM = plain.replace(mlir_definitions=DEFS)
LABEL = {i: SYSTEM._description.qudits[SYSTEM.qudits[i].index].label for i in range(17)}
POL = ("asap", "alap", "rcp", "alap_rcp")


def gen_program(rng):
    """Return a list of statements and the qudits used (indices of system)."""
    use_cz = rng.random() < 0.25
    pool = [10, 3] + rng.sample([0, 1, 2, 4, 9, 11], rng.choice([0, 1, 2]))
    nargs = rng.choice([0, 1, 2])
    args = [f"a{i}" for i in range(nargs)]
    named = {}  # named -> number (to keep consistency)

    def value(defn, qs, vname, kind, length):
        locus = "__".join(LABEL[q] for q in qs)
        key = f"{locus}.{defn}.{vname}"
        if key in named:
            return ("lit", named[key])
        if not length and kind == "f64" and args and rng.random() < 0.35:
            return ("arg", rng.choice(args))
        if kind == "i64":
            num = {"width": rng.choice([8, 24, 40, 56]), "n1": rng.choice([8, 24]), "n2": rng.choice([16, 32]),
                   "plateau": rng.choice([62, 64]), "edge": 2, "buffer": rng.choice([8, 4])}[vname]
        elif length:
            num = float(rng.choice([4, 8, 20]))
        else:
            num = round(rng.uniform(-0.3, 0.3), 3) if vname != "phi" else round(rng.uniform(-3, 3), 3)
            if vname in ("amp", "amplitude", "transition", "park"):
                num = abs(num) + 0.01
        named[key] = num
        return ("lit", num)

    def gen_call(allow_meas=True, only=None):
        choices = [d for d in SIG if (d != "cz" or use_cz) and (allow_meas or not SIG[d][4])]
        if only:
            choices = only
        d = rng.choice(choices)
        vals, nq, uses, coup, meas = SIG[d]
        if d == "cz":
            qs = [10, 3]
        else:
            qs = rng.sample(pool, nq)
        vs = {vn: value(d, qs, vn, kind, ln) for vn, kind, ln in vals}
        return ("call", d, qs, vs)

    def gen_block(depth, n):
        out = []
        for _ in range(n):
            r = rng.random()
            if depth < 2 and r < 0.15:
                out.append(("loop", rng.choice([3, 5]), gen_block(depth + 1, rng.randint(1, 3))))
            elif depth < 2 and r < 0.3:
                m = gen_call(only=["mz", "mr"])
                out.append(("if", m, gen_block(depth + 1, rng.randint(1, 2)),
                            gen_block(depth + 1, rng.randint(0, 1)) if rng.random() < 0.5 else []))
            else:
                out.append(gen_call())
        return out

    body = gen_block(0, rng.randint(2, 6))
    return body, args, use_cz


def used_lines(body, acc):
    for s in body:
        if s[0] == "call":
            _, d, qs, _ = s
            uses = SIG[d][2]
            for q, (dr, ro) in zip(qs, uses):
                if dr or ro:
                    acc.setdefault((q, "d"), None)  # call passes drive whenever drive line exists
                if ro:
                    acc.setdefault((q, "r"), None)
            if SIG[d][3]:
                for q in qs:
                    acc.setdefault((q, "f"), None)
        elif s[0] == "loop":
            used_lines(s[2], acc)
        elif s[0] == "if":
            used_lines([s[1]], acc)
            used_lines(s[2], acc)
            used_lines(s[3], acc)
    return list(acc)


def kernel_source(body, args, qudits, prefetch):
    qn = {q: f"q{q}" for q in qudits}
    lines = [
        "import cudaq_pulse as pulse",
        "from cudaq_pulse.ops import call, get_drive_line, get_readout_line, get_coupling_line",
        "@pulse.kernel",
        f"def k({', '.join([qn[q] for q in qudits] + [a + ': float' for a in args])}):",
    ]
    if prefetch:
        for (q, kind) in prefetch:
            fn = {"d": "get_drive_line", "r": "get_readout_line", "f": "get_coupling_line"}[kind]
            lines.append(f"    _{kind}{q} = {fn}({qn[q]})")
    counter = [0]

    def emit_call(s, ind, assign=None):
        _, d, qs, vs = s
        kv = ", ".join(f"{vn}={v[1] if v[0] == 'arg' else repr(v[1])}" for vn, v in vs.items())
        text = f'call("{d}", {", ".join(qn[q] for q in qs)}, {kv})'
        lines.append(" " * ind + (f"{assign} = " if assign else "") + text)

    def emit(body, ind):
        for s in body:
            if s[0] == "call":
                emit_call(s, ind)
            elif s[0] == "loop":
                lines.append(" " * ind + f"for _ in range({s[1]}):")
                emit(s[2], ind + 4)
            elif s[0] == "if":
                counter[0] += 1
                m = f"m{counter[0]}"
                emit_call(s[1], ind, m)
                lines.append(" " * ind + f"if {m}:")
                if s[2]:
                    emit(s[2], ind + 4)
                else:
                    lines.append(" " * (ind + 4) + "pass")
                if s[3]:
                    lines.append(" " * ind + "else:")
                    emit(s[3], ind + 4)
    emit(body, 4)
    lines.append("    return")
    return "\n".join(lines) + "\n"


def call_keys(s):
    _, d, qs, _ = s
    vals, nq, uses, coup, meas = SIG[d]
    keys = []
    for q, (dr, ro) in zip(qs, uses):
        if dr or ro:
            keys.append((q, "d"))
        if ro:
            keys.append((q, "r"))
    if coup:
        keys += [(q, "f") for q in qs]
    return keys


def block_keys(body, acc=None):
    acc = {} if acc is None else acc
    for s in body:
        if s[0] == "call":
            for k in call_keys(s):
                acc.setdefault(k, None)
        elif s[0] == "loop":
            block_keys(s[2], acc)
        elif s[0] == "if":
            block_keys([s[1]], acc)
            block_keys(s[2], acc)
            block_keys(s[3], acc)
    return acc


class Shot:
    def __init__(self, qudits, args, prefetch, lazy):
        self.n = 0
        self.ops = []
        self.cur = {}
        self.qudits = qudits
        self.lazy = lazy
        self.params = []  # (name, ssa) f64 entry args in order
        self.pnames = list(args)
        self.argssa = {a: f"%arg_{a}" for a in args}
        self.named_ssa = {}
        self.consts = {}
        self.prefetch = prefetch

    def fresh(self, p="v"):
        self.n += 1
        return f"%{p}{self.n}"

    def fetch(self, q, kind, out):
        if kind == "d":
            a, b = self.fresh("d"), self.fresh("t")
            out.append(f"{a}, {b} = pulse.get_drive_line %q{q} : (!pulse.qudit) -> (!d, !t)")
            self.cur[(q, "d")] = [a, b]
        elif kind == "r":
            a, b = self.fresh("r"), self.fresh("t")
            out.append(f"{a}, {b} = pulse.get_readout_line %q{q} : (!pulse.qudit) -> (!r, !t)")
            self.cur[(q, "r")] = [a, b]
        else:
            a = self.fresh("f")
            out.append(f"{a} = pulse.get_coupling_line %q{q} : (!pulse.qudit) -> !pulse.coupling_line")
            self.cur[(q, "f")] = [a]

    def types(self, key):
        return {"d": ["!d", "!t"], "r": ["!r", "!t"], "f": ["!pulse.coupling_line"]}[key[1]]

    def value_ssa(self, d, qs, vn, kind, length, v, out):
        if v[0] == "arg":
            return self.argssa[v[1]]
        locus = "__".join(LABEL[q] for q in qs)
        key = f"{locus}.{d}.{vn}"
        if key not in self.named_ssa:
            self.named_ssa[key] = f"%n{len(self.named_ssa)}"
            self.pnames.append(key)
            self.params.append((key, v[1] if kind == "i64" else float(v[1]), kind))
        return self.named_ssa[key]

    def call(self, s, out):
        _, d, qs, vs = s
        vals, nq, uses, coup, meas = SIG[d]
        operands, otypes = [], []
        for vn, kind, length in vals:
            operands.append(self.value_ssa(d, qs, vn, kind, length, vs[vn], out))
            otypes.append(kind)
        keys = []
        for q, (dr, ro) in zip(qs, uses):
            if dr or ro:
                keys.append((q, "d"))
            if ro:
                keys.append((q, "r"))
        if coup:
            keys += [(q, "f") for q in qs]
        for k in keys:
            if k not in self.cur:
                assert self.lazy, (k, self.cur)
                self.fetch(k[0], k[1], out)
            operands += self.cur[k]
            otypes += self.types(k)
        results, rtypes = [], []
        for k in keys:
            new = [self.fresh("l") for _ in self.cur[k]]
            results += new
            rtypes += self.types(k)
        m = None
        if meas:
            m = self.fresh("m")
            results.append(m)
            rtypes.append("!pulse.measurement")
        out.append(f"{', '.join(results)} = pulse.call @{d}({', '.join(operands)}) : ({', '.join(otypes)}) -> ({', '.join(rtypes)})")
        i = 0
        for k in keys:
            nl = len(self.cur[k])
            self.cur[k] = results[i:i + nl]
            i += nl
        return m

    def block(self, body, out):
        for s in body:
            if s[0] == "call":
                self.call(s, out)
            elif s[0] == "loop":
                used = block_keys(s[2])
                if os.environ.get("ALL_LINES") != "1":
                    for k in used:
                        if k not in self.cur:
                            self.fetch(k[0], k[1], out)
                keys = [k for k in self.cur if (k in used or os.environ.get("ALL_LINES") == "1")]
                c0, c1, cn = self.fresh("i"), self.fresh("i"), self.fresh("i")
                out.append(f"{c0} = arith.constant 0 : index")
                out.append(f"{c1} = arith.constant 1 : index")
                out.append(f"{cn} = arith.constant {s[1]} : index")
                iters, inits, tys = [], [], []
                for k in keys:
                    for v, t in zip(self.cur[k], self.types(k)):
                        a = self.fresh("it")
                        iters.append(a)
                        inits.append(v)
                        tys.append(t)
                res = [self.fresh("o") for _ in iters]
                iv = self.fresh("iv")
                inner = []
                j = 0
                for k in keys:
                    nl = len(self.cur[k])
                    self.cur[k] = iters[j:j + nl]
                    j += nl
                self.block(s[2], inner)
                yv = [v for k in keys for v in self.cur[k]]
                inner.append(f"scf.yield {', '.join(yv)} : {', '.join(tys)}")
                out.append(f"{', '.join(res)} = scf.for {iv} = {c0} to {cn} step {c1} iter_args({', '.join(f'{a} = {b}' for a, b in zip(iters, inits))}) -> ({', '.join(tys)}) {{")
                out += ["  " + x for x in inner]
                out.append("}")
                j = 0
                for k in keys:
                    nl = len(self.cur[k])
                    self.cur[k] = res[j:j + nl]
                    j += nl
            elif s[0] == "if":
                m = self.call(s[1], out)
                bit = self.fresh("b")
                out.append(f"{bit} = pulse.is_set {m} : !pulse.measurement -> i1")
                used = block_keys(s[2] + s[3])
                if os.environ.get("ALL_LINES") != "1":
                    for k in used:
                        if k not in self.cur:
                            self.fetch(k[0], k[1], out)
                keys = [k for k in self.cur if (k in used or os.environ.get("ALL_LINES") == "1")]
                tys = [t for k in keys for t in self.types(k)]
                before = {k: list(v) for k, v in self.cur.items()}
                arms = []
                for arm in (s[2], s[3]):
                    self.cur = {k: list(v) for k, v in before.items()}
                    inner = []
                    self.block(arm, inner)
                    inner.append(f"scf.yield {', '.join(v for k in keys for v in self.cur[k])} : {', '.join(tys)}")
                    arms.append(inner)
                res = [self.fresh("y") for _ in tys]
                out.append(f"{', '.join(res)} = scf.if {bit} -> ({', '.join(tys)}) {{")
                out += ["  " + x for x in arms[0]]
                out.append("} else {")
                out += ["  " + x for x in arms[1]]
                out.append("}")
                self.cur = {k: list(v) for k, v in before.items()}
                j = 0
                for k in keys:
                    nl = len(before[k])
                    self.cur[k] = res[j:j + nl]
                    j += nl

    def text(self, body, args):
        out = []
        for (q, kind) in self.prefetch:
            self.fetch(q, kind, out)
        self.block(body, out)
        out.append("return")
        entry_args = [f"%arg_{a}: f64" for a in args] + [f"{self.named_ssa[k]}: {kind}" for k, _, kind in self.params]
        entry_args += [f"%q{q}: !pulse.qudit" for q in self.qudits]
        names = ", ".join(f'"{n}"' for n in self.pnames)
        coup = "pulse.coupling_lines, " if any(k[1] == "f" for k in self.cur) or "get_coupling_line" in "\n".join(out) else ""
        head = f"module attributes {{{coup}pulse.param_names = [{names}]}} {{\n  func.func @shot({', '.join(entry_args)}) {{\n"
        return _ALIASES + head + "\n".join("    " + x for x in out) + "\n  }\n}\n"


def control_system(rng, qudits, use_cz):
    kind = rng.choice(["none", "none", "limits", "delays", "multi"] if not use_cz else ["none", "limits"])
    if kind == "none":
        return kind, None
    if kind == "limits":
        return kind, pulse.ControlSystem(max_concurrent_drives=rng.choice([1, 2]), max_concurrent_readouts=1)
    if kind == "delays":
        return kind, pulse.ControlSystem(controllers=[pulse.Controller(
            drive_lines=[DriveLine(q, delay_ns=rng.choice([0.0, 2.5, 4.0, 8.0])) for q in range(17)],
            readout_lines=[ReadoutLine(q, delay_ns=rng.choice([0.0, 1.5, 4.0])) for q in range(17)])])
    half = sorted(qudits)[: max(1, len(qudits) // 2)]
    rest = [q for q in range(17) if q not in half]
    return kind, pulse.ControlSystem(controllers=[
        pulse.Controller(drive_lines=half, readout_lines=half),
        pulse.Controller(drive_lines=rest, readout_lines=rest)])


def ev(p):
    return [(e.kind, e.qudit, e.start_cycles, e.duration_cycles) for e in p.schedule]


def ex(p):
    try:
        o = p.export_to_controller()
    except Exception as e:
        return ("noexport", type(e).__name__, list(map(repr, p.lines)) if hasattr(p, "lines") else None)
    o.pop("metadata", None)
    o.pop("program_id", None)
    return o


def first_diff(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if a.get(k) != b.get(k):
                return first_diff(a.get(k), b.get(k), f"{path}.{k}")
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            for i, (x, y) in enumerate(zip(a, b)):
                if x != y:
                    return f"{path}: len {len(a)} vs {len(b)}; first diff at [{i}]: {str(x)[:400]} != {str(y)[:400]}"
            return f"{path}: len {len(a)} vs {len(b)}; extra {str((a[len(b):] or b[len(a):])[:2])[:400]}"
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                return first_diff(x, y, f"{path}[{i}]")
    return f"{path}: {str(a)[:400]} != {str(b)[:400]}"


def simulate_pair(p1, p2, has_meas):
    if has_meas:
        r1 = pulse.simulate(p1, levels=2, shots_count=24, seed=7)
        r2 = pulse.simulate(p2, levels=2, shots_count=24, seed=7)
        return np.array_equal(np.asarray(r1.records), np.asarray(r2.records))
    r1 = pulse.simulate(p1, levels=2).density_matrix
    r2 = pulse.simulate(p2, levels=2).density_matrix
    return bool(np.allclose(r1, r2, atol=1e-10))


def has_measure(body):
    for s in body:
        if s[0] == "call" and SIG[s[1]][4]:
            return True
        if s[0] == "if":
            return True
        if s[0] == "loop" and has_measure(s[2]):
            return True
    return False


ONLY = set(map(int, sys.argv[3].split(","))) if len(sys.argv) > 3 and sys.argv[3] != "-" else None
EXCL = set(sys.argv[4].split(",")) if len(sys.argv) > 4 else set()
for _d in EXCL:
    SIG.pop(_d, None)
stats = {"same": 0, "both_refused": 0, "diff": 0, "only_one_refused": 0}
for it in range(N):
    seed = SEED0 * 100000 + it
    if ONLY and seed not in ONLY:
        continue
    rng = random.Random(seed)
    body, args, use_cz = gen_program(rng)
    qudits = sorted({q for q, _ in used_lines(body, {})} | ({10, 3} if use_cz else set()))
    lazy = not any(s[0] in ("loop", "if") for s in body) and rng.random() < 0.6
    pre = [] if lazy else used_lines(body, {})
    ksrc = kernel_source(body, args, qudits, pre)
    path = f"{GEN}/k_{seed}.py"
    with open(path, "w") as f:
        f.write(ksrc)
    spec = importlib.util.spec_from_file_location(f"k_{seed}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    shot = Shot(qudits, args, pre, lazy)
    stext = shot.text(body, args)
    with open(f"{GEN}/s_{seed}.mlir", "w") as f:
        f.write(stext)
    policy = rng.choice(POL)
    cskind, cs = control_system(rng, qudits, use_cz)
    argv = {a: round(rng.uniform(0.05, 0.3), 3) for a in args}
    qh = [SYSTEM.qudits[q] for q in qudits]
    opts = {"schedule": policy}
    if cs is not None:
        opts["control_system"] = cs
    err = [None, None]
    try:
        kp = pulse.compile(mod.k, **opts).lower(*qh, *argv.values())
    except Exception as e:
        err[0] = f"{type(e).__name__}: {str(e)[:300]}"
    try:
        values = dict(argv)
        values.update({k: v for k, v, _ in shot.params})
        lp = pulse.load(stext, entry="shot", qudits=qh, values=values, **opts)
    except Exception as e:
        err[1] = f"{type(e).__name__}: {str(e)[:300]}"
    if ONLY and os.environ.get("SRC", "1") == "1":
        print(ksrc); print(stext)
    tag = f"[{seed}] policy={policy} cs={cskind} lazy={lazy} cz={use_cz} q={qudits}"
    if err[0] or err[1]:
        if err[0] and err[1]:
            stats["both_refused"] += 1
            print(f"{tag} BOTH REFUSED\n   K: {err[0]}\n   L: {err[1]}")
        else:
            stats["only_one_refused"] += 1
            print(f"{tag} ONE REFUSED\n   K: {err[0]}\n   L: {err[1]}")
        continue
    problems = []
    try:
        ev(kp)
    except Exception as e:
        problems.append(f"kernel schedule raised {type(e).__name__}: {str(e)[:200]}")
    try:
        ev(lp)
    except Exception as e:
        problems.append(f"load schedule raised {type(e).__name__}: {str(e)[:200]}")
    if problems:
        stats["diff"] += 1
        print(f"{tag} DIFF")
        for p in problems:
            print("   ", p)
        continue
    if ONLY:
        _k, _l = ev(kp), ev(lp)
        _i = next((i for i, (x, y) in enumerate(zip(_k, _l)) if x != y), None)
        if _i is not None:
            print("first schedule diff at", _i, "of", len(_k), len(_l))
            print("  K", _k[max(0, _i - 3): _i + 4]); print("  L", _l[max(0, _i - 3): _i + 4])
        ek, el = ex(kp), ex(lp)
        if isinstance(ek, dict) and isinstance(el, dict):
            for i, (a, b) in enumerate(zip(ek["events"], el["events"])):
                if a != b:
                    print("  first export diff", i); print("   K", a); print("   L", b); break
    if ev(kp) != ev(lp):
        problems.append(f"schedule {first_diff(ev(kp), ev(lp))}")
    e1, e2 = ex(kp), ex(lp)
    if e1 != e2:
        problems.append(f"export {first_diff(e1, e2)}")
    if kp.generic.parameters != lp.generic.parameters:
        problems.append(f"parameters {kp.generic.parameters} vs {lp.generic.parameters}")
    if tuple(kp.arguments) != tuple(lp.arguments):
        problems.append(f"arguments {kp.arguments} vs {lp.arguments}")
    # rebind a random named f64 and an i64 length
    rb = {}
    fnames = [n for n, _, kind in shot.params if n not in getattr(kp.generic, '_fixed', {})]
    if fnames:
        rb[rng.choice(fnames)] = 0.123
    if args:
        rb[args[0]] = 0.211
    lens = [(n, v) for n, v in getattr(kp.generic, "_fixed", {}).items()]
    if lens and rng.random() < 0.7:
        n, v = rng.choice(lens)
        rb[n] = v + 8 if isinstance(v, int) else v + 4.0
    if rb:
        try:
            k2 = kp.rebind(rb)
            # fresh compile with those numbers: regenerate via load with new values
            l2vals = dict(values)
            for n, v in rb.items():
                l2vals[n] = v
            l2 = lp.rebind(rb)
            if ev(k2) != ev(l2):
                problems.append(f"rebind {rb} schedule {first_diff(ev(k2), ev(l2))}")
            if ex(k2) != ex(l2):
                problems.append(f"rebind {rb} export {first_diff(ex(k2), ex(l2))}")
            if tuple(k2.arguments) != tuple(l2.arguments):
                problems.append(f"rebind {rb} arguments {k2.arguments} vs {l2.arguments}")
        except Exception as e:
            problems.append(f"rebind {rb} raised {type(e).__name__}: {str(e)[:300]}")
    def _has_if(b):
        return any(x[0] == 'if' or (x[0] == 'loop' and _has_if(x[2])) for x in b)
    if SIM and not use_cz and len(qudits) <= 4 and not problems and not _has_if(body):
        try:
            if not simulate_pair(kp, lp, has_measure(body)):
                problems.append("simulated state/records differ")
        except Exception as e:
            problems.append(f"simulate raised {type(e).__name__}: {str(e)[:200]}")
    if problems:
        stats["diff"] += 1
        print(f"{tag} DIFF")
        for p in problems:
            print("   ", p)
    else:
        stats["same"] += 1
print("STATS", stats)
