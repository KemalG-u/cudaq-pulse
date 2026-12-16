import sys
from _tc_read.fuzz1 import lower
from _tc_read.gen import program
seed, thr = int(sys.argv[1]), int(sys.argv[2])
src, clock = program(seed)
_, low = lower(src, clock, thr, None)
print(low.mlir())
