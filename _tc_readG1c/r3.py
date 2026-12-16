"""One case: python -m _tc_readG1c.r3 '<kw dict>' 'trips list' [check]"""
import ast, sys
from _tc_readG1c.probe import check, big
kw = ast.literal_eval(sys.argv[1]); trips = ast.literal_eval(sys.argv[2])
if len(sys.argv) > 3:
    check(str(trips), kw, [trips])
else:
    big(str(kw), kw, trips)
