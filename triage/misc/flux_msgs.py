"""REVISIT 2026-12-10 (FLUX-CZ F6): (a) a non-positive length value passed to
a definition is refused without naming the value; (b) rebind's unknown-name
message lists only the float values, not the lengths."""
import os
import sys

src = open(os.path.join(sys.argv[1], "examples/transmon/transmon_surface17_flux_cz.py")).read()
src = src.split("# [end values]")[0]
ns = {"__name__": "flux"}
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(src, "flux_cz_head", "exec"), ns)
pulse, PAIR, program, values, shot, pair = (ns[k] for k in ("pulse", "PAIR", "program", "values", "shot", "pair"))
for name in ("step", "ramp", "plateau", "buffer"):
    for how in ("load", "rebind"):
        try:
            if how == "load":
                pulse.load(shot(), entry="shot", qudits=pair, schedule="asap", values={**values, f"{PAIR}.cz.{name}": 0})
            else:
                program.rebind({f"{PAIR}.cz.{name}": 0})
            print(f"{name}=0 via {how}: accepted")
        except Exception as e:  # noqa: BLE001
            print(f"{name}=0 via {how}: {type(e).__name__}: {str(e)[:300]}")
try:
    program.rebind({"no_such_value": 1.0})
except Exception as e:  # noqa: BLE001
    print("unknown name:", type(e).__name__, str(e)[:600])
print("program.arguments:", getattr(program, "arguments", None))
