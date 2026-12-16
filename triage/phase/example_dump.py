import contextlib, importlib.util, io, json, sys
import cudaq_pulse as pulse
spec = importlib.util.spec_from_file_location("ex", sys.argv[1]); ex = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(ex)
p = pulse.compile(ex.memory, quantum_system=ex.qs).lower(ex.qs.qudits[:17], ex.calibration(ex.qs), 2)
json.dump(p.export_to_controller(), open(sys.argv[2], "w"), sort_keys=True, indent=1)
