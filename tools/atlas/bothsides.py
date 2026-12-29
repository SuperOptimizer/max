"""bothsides.py PIECES.txt SCROLL [--reserved]: the boxes of a strip that are read on both sides, every tenth by lot, for ink.py's BOTH: zNNNNN-yNNNNN-xNNNNN,.. in the order of PIECES.txt (tools/atlas/boxes.py)"""
import re, sys
import numpy as np
B = [re.search(r"z\d{5}-y\d{5}-x\d{5}", l).group() for l in open(sys.argv[1]) if l.strip()]; n = len(B); assert len(set(B)) == n
k = np.random.default_rng([2712, int(re.search(r"\d+", sys.argv[2]).group()), int("--reserved" in sys.argv)]).permutation(n)[:-(-n // 10)]
print(",".join(B[i] for i in sorted(k)))
