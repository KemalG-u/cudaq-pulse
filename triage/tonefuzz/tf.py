"""tf.py MODE FIRST COUNT: TONE-START READ4's late programs (late.py) under
each policy at the default unroll threshold; print, per seed, how many tone
changes start past the next drive or readout of their tone (fz4.past_drive)
and how many start before the line is ready (READ1's oracle, fz.walk_tree)."""
import importlib.util
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".rd_tsr1"))
import fz  # noqa: E402
import late  # noqa: E402
from fz4 import past_drive  # noqa: E402

import cudaq_pulse as pulse  # noqa: E402
from tests._handles import ladder_target, with_line_delays  # noqa: E402

mode, first, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
tmp = tempfile.mkdtemp()
for seed in range(first, first + count):
    rec = {"seed": seed, "mode": mode}
    try:
        src, delays = late.gen(seed, mode)
        path = os.path.join(tmp, f"p_{mode}_{seed}.py")
        open(path, "w").write(src)
        spec = importlib.util.spec_from_file_location(f"p_{mode}_{seed}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        kernel = pulse.kernel(mod.program)
        if delays:
            controllers = [pulse.Controller(drive_lines=[0, 1, 2, 3], readout_lines=[0, 1, 2, 3])]
            qpu = ladder_target(4, control_system=pulse.ControlSystem(controllers=with_line_delays(controllers, delays)))
        else:
            qpu = ladder_target(4)
        clock = qpu.clock_ghz
        for policy in fz.POLICIES:
            try:
                s = pulse.compile(kernel, schedule=policy, quantum_system=qpu).lower(*qpu.qudits[:3])
                lines, nodes = s._module.site_tree()[:2]
                ld = {i: (round(delays.get((ln[0], ln[1]), 0.0) * clock)
                          if isinstance(ln, tuple) and len(ln) == 2 else 0) for i, ln in enumerate(lines)}
                try:
                    ch, _, _ = fz.walk_tree(nodes, ld)
                    early = sum(1 for c in ch if c[3] < c[4])
                    rec[policy] = [len(past_drive(nodes)), early, len(ch)]
                except OverflowError:
                    rec[policy] = "too large"
            except Exception as e:  # noqa: BLE001
                rec[policy] = f"ERR {type(e).__name__}: {str(e)[:160]}"
    except Exception as e:  # noqa: BLE001
        rec["fatal"] = f"{type(e).__name__}: {str(e)[:300]}"
    print(json.dumps(rec), flush=True)
