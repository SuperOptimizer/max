#!/bin/sh
# infer.sh DIR: trains 300 steps on mkblob.py's item (9.362 um), runs infer over it, and checks what comes back on the scan's grid: ink where the CT is
# over 128, no shift, and a second run that leaves the finished chunks alone. P (96): the side of the crops it learns on, STEPS (300); Q (P), T (Q / 2): the side of the windows it reads, and what is kept of them. Without a card, in some minutes: NWC_BACKEND=cpu MCUDA_BACKEND=cpu P=32 STEPS=200 Q=128 T=96
HM=${MAX_HOME:-$(cygpath -m ~ 2>/dev/null || echo ~)}   # the folder that holds the working folders
[ -n "$NWC_MCC" ] || export NWC_MCC=$HM/win/mcc/mcc.exe NWC_CACHE=$HM/ink/cache NWC_ACT=bf16
export NWC_TUNE=0 NWC_SEARCH=0
set -e; P=${P:-96} STEPS=${STEPS:-300} Q=${Q:-$P}; T=${T:-$((Q / 2))}
PY=$(python3 -c "" 2>/dev/null && echo python3 || echo python); D=$1; [ -f "$D/items.tsv" ] || $PY tests/mkblob.py "$D"
[ ! -e "$D/i" ] || { echo "$D/i exists" >&2; exit 1; }
out/train "$D/items.tsv" "$D/i" --p $P --steps $STEPS --warmup 20 --save $STEPS --ema .95 2>&1 | tail -1
out/infer "$D/i/last.nwc" "$D/ct" "$D/i/ink" --um 9.362 --p $Q --t $T 2>&1 | tail -1
out/infer "$D/i/last.nwc" "$D/ct" "$D/i/ink" --um 9.362 --p $Q --t $T 2>&1 | tail -1
$PY - "$D" <<'P'
import sys; sys.path.insert(0, "tools")
import numpy as np
from zr import read
d = sys.argv[1]; n = (160, 176, 192); ct = read(d + "/ct", 0, 0, 0, *n).astype(int); g = read(d + "/i/ink", 0, 0, 0, *n) / 255.
e = [float(np.abs(np.roll(g, s, a) - (ct > 128))[8:-8, 8:-8, 8:-8].mean()) for a in range(3) for s in (-1, 0, 1)]
wrong = float(((g > .5) != (ct > 128)).mean()); print("wrong %.4f; mean error at shifts -1 0 1 along z, y, x:" % wrong, np.round(e, 4))
assert wrong < .05 and all(e[3 * a + 1] < min(e[3 * a], e[3 * a + 2]) for a in range(3)); print("ok")
P
