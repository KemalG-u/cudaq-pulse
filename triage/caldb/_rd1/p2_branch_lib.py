"""p2: a readout on controller 0 (grid g0, feedback f0), a gate on qudit 1 where its outcome is set.
Readout and arm gate each as a call or in place; the arm gate on controller 0 or 1.
usage: python _rd1/p2_branch.py"""

import itertools
import sys

sys.path.insert(0, "_rd1")
import p1_fuzz_lib as L  # noqa: E402
from gen import GATES, Machine, Prog  # noqa: E402


class Mixed(Prog):
    """read_call / arm_call choose call or in place per gate."""

    def __init__(self, qudits, stmts, read_call, arm_call):
        super().__init__(qudits, stmts)
        self.read_call, self.arm_call = read_call, arm_call

    def names(self):
        out = super().names()
        if not self.read_call:
            out.discard("mz")
        if not self.arm_call:
            out = {n for n in out if n == "mz"}
        return out

    def _apply(self, e, form, name, lines):
        if form == "kept":
            use = self.read_call if name == "mz" else self.arm_call
            return super()._apply(e, "kept" if use else "in_place", name, lines)
        return super()._apply(e, form, name, lines)


