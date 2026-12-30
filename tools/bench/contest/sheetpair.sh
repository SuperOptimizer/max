# sheetpair.sh S UM NAME VOLUME ZLO ZHI UMB T1 T2 ..: layings T cut to the heights ZLO .. ZHI, each cut into sheets anew, and every pair held against one another (sheetcut.py versus; sheetsteps.py for the steps within the sheets). The rule for a scroll whose sense is not settled, set before the look, 30 December 2026: the two-slab laying with the other sense (opentest.sh) may lie at most .05 worse on the laying of all slabs than the two-slab laying with the same sense, in both directions, and at most .001 of the steps may jump
S=$1; UM=$2; N=$3; V=$4; A=$5; B=$6; U=$7; shift 7; cd /root; . /root/env.sh; export UM
for T in "$@"; do D=/root/pair$S/$T; [ -e $D/sheets/sheets.tsv ] && continue; rm -rf "/root/pair${S:?}/${T:?}"; mkdir -p $D; for f in s.txt s.xyz.f4 s.ct.u8; do ln -s /root/$T/lay/$f $D/$f; done
 python3 -W ignore - /root/$T/lay/s $D/s $A $B <<'P'
import sys, os, numpy as np
I, O, a, b = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]); h, w = map(int, open(I + ".txt").read().split()[:2]); g = np.fromfile(I + ".g.u8", "u1").reshape(h, w); X = np.memmap(I + ".xyz.f4", "f4", "r", shape=(h, w, 3))
for c in range(0, w, 4096): z = np.asarray(X[:, c:c + 4096, 0]) * 2 - .5; s = g[:, c:c + 4096]; s[~((z >= a) & (z < b))] = 0
g.tofile(O + ".g.u8"); print(I, "followed there", round((g >= 2).sum() * (8e-4 * float(os.environ["UM"])) ** 2, 1), "cm2")
P
 python3 -W ignore pkg/sheetcut.py $D/s $U $D/sheets $N $V --um $UM | tail -1; done
for a in "$@"; do for b in "$@"; do [ $a \< $b ] && { echo "== $a and $b"; python3 -W ignore pkg/sheetcut.py versus /root/pair$S/$a/sheets /root/pair$S/$b/sheets | cut -c1-260; }; done; done
