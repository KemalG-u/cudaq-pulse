"""late.py: programs whose lines settle late. Some lines are kept busy before the loops (a long drive or wait) and
inside the loops are only synced, never driven, so where they are free stays flat for some rounds and then rises.
Deep nests (to 6), trips past 3, syncs of busy with driven lines, measured ifs, kept calls, carried amounts.
mode: late (mixed), lated (deep, 4..6 loops, small trips), lateh (2..3 loops, 20..400 trips)."""
import random

CH = ("shift_frequency", "set_frequency", "shift_phase", "set_phase")


def gen(seed, mode):
    rng = random.Random(seed * 7919 + {"late": 1, "lated": 2, "lateh": 3}[mode])
    lines = ["d0", "d1", "d2", "ro"]
    busy = rng.sample(["d0", "d1", "d2"], rng.choice((1, 1, 2)))
    free = [l for l in lines if l not in busy]
    use_if = rng.random() < 0.35
    use_call = rng.random() < 0.3 and "d0" not in busy
    use_carry = rng.random() < 0.3
    maxdepth = {"late": 4, "lated": 6, "lateh": 3}[mode]
    pool = {"late": (2, 3, 4, 5, 7, 9), "lated": (2, 2, 3, 4, 5), "lateh": (20, 37, 100, 400, 3, 5)}[mode]
    body = []

    def change(ind, tone):
        kind = rng.choice(CH)
        if use_carry and rng.random() < 0.3 and depth_now[0] > 0:
            v = "ph" if "phase" in kind else "fr"
            if kind.startswith("set"):
                kind = "shift" + kind[3:]
        elif kind == "shift_frequency":
            v = repr(round(rng.choice((-1, 1)) * rng.uniform(1e5, 5e6), 1))
        elif kind == "set_frequency":
            v = repr(round({"d0": 5.0e9, "d1": 5.1e9, "d2": 5.2e9, "ro": 5.1e9}[tone] + rng.uniform(-4e6, 4e6), 1))
        else:
            v = repr(round(rng.uniform(-3, 3), 3))
        body.append(f"{ind}{kind}({tone}.tone, {v})")

    depth_now = [0]

    def stmts(depth, ind, n, in_if=False):
        for _ in range(n):
            p = rng.random()
            if p < 0.16:
                l = rng.choice(free)
                if l == "ro":
                    body.append(f"{ind}readout(ro, square({rng.choice((16, 32))}, 0.05))")
                else:
                    body.append(f"{ind}drive({l}, square({rng.choice((8, 16, 24, 40))}, 0.1))")
            elif p < 0.28:
                body.append(f"{ind}wait({rng.choice(free)}, {rng.choice((8, 16, 32, 56))})")
            elif p < 0.46:
                k = rng.choice((2, 2, 3))
                pick = set(rng.sample(busy, 1)) | set(rng.sample(free, k - 1))
                body.append(f"{ind}sync({', '.join(sorted(pick))})")
            elif p < 0.72:
                change(ind, rng.choice(lines))
            elif p < 0.78 and use_call:
                body.append(f"{ind}gate(a)")
            elif p < 0.84 and use_if and not in_if and "ro" in free:
                body.append(f"{ind}if readout(ro, square(16, 0.05)):")
                stmts(depth, ind + "    ", rng.randint(1, 3), True)
                body.append(f"{ind}else:")
                stmts(depth, ind + "    ", rng.randint(1, 3), True)
            elif depth < maxdepth and not in_if:
                if use_carry and rng.random() < 0.5:
                    body.append(f"{ind}for _ in range({rng.choice(pool)}):")
                    depth_now[0] += 1
                    stmts(depth + 1, ind + "    ", rng.randint(2, 5))
                    body.append(f"{ind}    ph = ph + {round(rng.uniform(0.01, 0.5), 3)}")
                    body.append(f"{ind}    fr = fr + {round(rng.uniform(1e3, 1e5), 1)}")
                    depth_now[0] -= 1
                else:
                    body.append(f"{ind}for _ in range({rng.choice(pool)}):")
                    depth_now[0] += 1
                    stmts(depth + 1, ind + "    ", rng.randint(2, 5))
                    depth_now[0] -= 1
            else:
                body.append(f"{ind}drive({rng.choice([l for l in free if l != 'ro'] or ['d0'])}, square(24, 0.1))")

    pre = []
    for b in busy:
        if b in ("d0", "d1", "d2"):
            pre.append(f"    drive({b}, square({rng.choice((200, 400, 800, 1600, 3000))}, 0.1))")
        else:
            pre.append(f"    wait({b}, {rng.choice((400, 1600))})")
    if mode == "lated":
        # make sure the nest is deep
        body.append("    for _ in range(2):")
        depth_now[0] += 1
        stmts(1, "        ", rng.randint(2, 4))
        depth_now[0] -= 1
    stmts(0, "    ", rng.randint(3, 7))
    src = [
        "import cudaq_pulse as pulse",
        "from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, "
        "set_frequency, set_phase, shift_frequency, shift_phase, square, sync, wait",
        "",
        '@pulse.kernel(schedule="asap")',
        "def gate(q):",
        "    d = get_drive_line(q)",
        "    drive(d, square(24, 0.2))",
        "    wait(d, 16)",
        "    shift_frequency(d.tone, 1.5e6)",
        "    drive(d, square(16, 0.2))",
        "    wait(d, 8)",
        "",
        "def program(a, b, c):",
        "    d0 = get_drive_line(a)",
        "    d1 = get_drive_line(b)",
        "    d2 = get_drive_line(c)",
        "    ro = get_readout_line(b)",
        "    ph = 0.1",
        "    fr = 1.0e5",
        *pre,
        *body,
        "    drive(d0, square(16, 0.1))",
        "    drive(d1, square(16, 0.1))",
        "    drive(d2, square(16, 0.1))",
        "    readout(ro, square(16, 0.05))",
        "",
    ]
    return "\n".join(src), {}
