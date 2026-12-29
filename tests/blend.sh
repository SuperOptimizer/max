#!/bin/sh
# blend.sh DIR: after infer.sh DIR. infer --blend against the same mean worked out by numpy from --raw's windows (they lie alike when the step is --t): probabilities and logits, on a scan's grid of 9.362 um, the volume's ends included; a box of it alone gives the same
# chunks; a step of a third too: ink where the CT is over 128, no shift. --windows: every window named gives --blend's bytes; mid over seven chunks of --list, and the same windows by a file, against numpy's mean of those windows alone
HM=${MAX_HOME:-$(cygpath -m ~ 2>/dev/null || echo ~)}   # the folder that holds the working folders
[ -n "$NWC_MCC" ] || export NWC_MCC=$HM/win/mcc/mcc.exe NWC_CACHE=$HM/ink/cache NWC_TUNE=0 NWC_SEARCH=0 NWC_ACT=bf16
set -e
PY=$(python3 -c "" 2>/dev/null && echo python3 || echo python); D=$1
[ ! -e "$D/i/bp" ] || { echo "$D/i/bp exists" >&2; exit 1; }
I="out/infer $D/i/last.nwc $D/ct"; O="--um 9.362 --p 96"
$I "$D/i/r" $O --t 48 --raw "$D/i/raw" 2>&1 | tail -1
$I "$D/i/bp" $O --t 48 --blend 48 2>&1 | tail -2; $I "$D/i/bl" $O --t 48 --blend 48 --mean l 2>&1 | tail -1
$I "$D/i/bb" $O --t 48 --blend 48 --box 48,48,96,48,96,48 2>&1 | tail -2; $I "$D/i/b3" $O --t 64 --blend 32 2>&1 | tail -2
$PY -c "
import sys; d=sys.argv[1]; a=[(z,y,x) for z in range(4) for y in range(4) for x in range(4)]; w=lambda f,l: open(d+'/i/'+f,'w',newline='\n').write(''.join('%d %d %d\n'%t for t in l)); w('all.win',a); w('some.lst',[(0,0,0),(1,1,1),(1,1,2),(2,1,2),(2,3,1),(3,3,3),(3,0,2)])" "$D"
$I "$D/i/bw" $O --t 48 --blend 48 --windows "$D/i/all.win" 2>&1 | tail -2; $I "$D/i/bm" $O --t 48 --blend 48 --list "$D/i/some.lst" --windows mid 2>&1 | tail -2; $I "$D/i/bf" $O --t 48 --blend 48 --windows "$D/i/some.lst" 2>&1 | tail -2
cut -f4-6 "$D/i/raw/windows.tsv" | tail -1 > "$D/i/at.txt"; mkdir -p "$D/i/raw2"; $I none $O --t 48 --at "$D/i/at.txt" --raw "$D/i/raw2" 2>&1 | tail -1
$PY - "$D" <<'P'
import sys,json; sys.path.insert(0, "tools")
import numpy as np
from zr import read
d = sys.argv[1]; n = np.array((160, 176, 192)); ct = read(d + "/ct", 0, 0, 0, *n).astype(int); P = 96; S = 9.6 / 9.362; e = S * (P - 1); R = lambda f: read(d + "/i/" + f, 0, 0, 0, *n) / 255.
W = list({tuple(l.split("\t")[3:6]): l.split("\t") for l in open(d + "/i/raw/windows.tsv")}.values()); num = {k: np.zeros(n) for k in "pls"}; den = np.zeros(n); dsm = np.zeros(n); some = {tuple(map(int, l.split())) for l in open(d + "/i/some.lst")}
sat = {tuple(l.split("\t")[3:6]) for l in open(d + "/i/raw/windows.tsv") if tuple(map(int, l.split("\t")[:3])) in some}   # (by place: at the volume's end two numbers can be one window)
for w in W:
    o = np.array(w[3:6], float); a = np.fromfile(d + "/i/raw/%s.%s.%s.u8" % tuple(w[:3]), np.uint8).reshape((P,) * 3).astype(float); a = (a - 128) / 16; h = []; i = []; t = []
    for k in range(3):   # .01: raw's places are printed to two decimals
        x = (np.arange(n[k]) - o[k]) / S; lo = x + .5 if o[k] > .01 else 1e9; hi = P - .5 - x if o[k] < n[k] - 2 - e - .01 else 1e9; g = np.clip((np.minimum(lo, hi) - 8) / 48, 0, 1) * ((x > -.01) & ((x < P - .99) | (o[k] >= n[k] - 2 - e - .01)))
        x = np.clip(x, 0, P - 1.000001); h.append(g); i.append(x.astype(int)); t.append(x - x.astype(int))
    v = 0
    for q in np.ndindex(2, 2, 2): v = v + a[np.ix_(*[i[k] + q[k] for k in range(3)])] * np.einsum('i,j,k', *[t[k] if q[k] else 1 - t[k] for k in range(3)])
    g = (h[0][:, None, None] * h[1][None, :, None] * h[2][None, None]); den += g; num["l"] += g * v; num["p"] += g / (1 + np.exp(-v))
    if tuple(w[3:6]) in sat: dsm += g; num["s"] += g / (1 + np.exp(-v))
w = W[-1]; q = [np.fromfile(d + f, np.uint8).astype(int) for f in ("/i/raw/%s.%s.%s.u8" % tuple(w[:3]), "/i/raw2/0.0.0.u8")]; assert np.abs(q[0] - q[1]).max() <= 2 and (q[0] > 0).any(), np.abs(q[0] - q[1]).max()
assert den.min() > 0, "a voxel no window speaks for"
z = ct == 0
for k in range(3): z = z | np.roll(z, 1, k) | np.roll(z, -1, k) | np.roll(z, 2, k) | np.roll(z, -2, k)   # raw writes 0 where a window's cell has no scan
m = ~z & (np.abs(num["l"] / den) < 6)
for k, f in (("p", "bp"), ("l", "bl")):
    a = num[k] / den; a = a if k == "p" else 1 / (1 + np.exp(-a)); q = np.abs(R(f) - a)[m]; print(f, "against numpy: mean %.4f, most %.4f" % (q.mean(), q.max())); assert m.mean() > .2 and q.mean() < .006 and q.max() < .06
a, b = R("bp"), R("bw"); q = np.abs(a - b) * 255; print("every window named against --blend alone: %.1e of the voxels other, by 1 of 255" % (q > .5).mean()); assert q.max() < 1.5 and (q > .5).mean() < 1e-3   # (the sum hangs on which window is done first)
a = np.where(dsm > 1e-6, num["s"] / np.maximum(dsm, 1e-6), 0)   # the windows of some.lst alone
q = np.abs(R("bf") - a)[m]; print("named windows against numpy: mean %.4f, most %.4f; they reach %.2f of the volume" % (q.mean(), q.max(), (dsm > 0).mean())); assert q.mean() < .006 and np.quantile(q, .9999) < .06
b, c = R("bm"), R("bf"); k = np.zeros(n, bool)
for z, y, x in some: k[z*48:z*48+48, y*48:y*48+48, x*48:x*48+48] = 1
assert np.abs(b[k] - c[k]).max() * 255 < 1.5 and not b[~k].any() and dsm[k].min() > 0; import os; assert not os.path.exists(d + "/i/bf/0/3/0")
a, b = R("bp"), R("bb"); s = np.s_[48:96, 48:144, 96:144]; assert np.abs(a[s] - b[s]).max() < .012, np.abs(a[s] - b[s]).max(); b[s] = 0; assert not b.any()
g = R("b3"); er = [float(np.abs(np.roll(g, s, k) - (ct > 128))[8:-8, 8:-8, 8:-8].mean()) for k in range(3) for s in (-1, 0, 1)]; wrong = float(((g > .5) != (ct > 128)).mean()); print("a step of a third: wrong %.4f; mean error at shifts -1 0 1 along z, y, x:" % wrong, np.round(er, 4))
assert wrong < .05 and all(er[3 * k + 1] < min(er[3 * k], er[3 * k + 2]) for k in range(3)) and json.load(open(d + "/i/b3/.zattrs"))["blend"]["step"] == 32; print("ok")
P
# a volume whose first 100 voxels along x hold nothing: --windows mid without --list runs the windows whose middle holds scan, the bytes those of the same windows by a file
$PY - "$D" <<'P'
import sys, shutil; sys.path.insert(0, "tools"); import numpy as np
from zr import read
d = sys.argv[1]; n = (160, 176, 192); a = read(d + "/ct", 0, 0, 0, *n).copy(); a[:, :, :100] = 0; import os; os.makedirs(d + "/i/ct0"); shutil.copy(d + "/ct/.zarray", d + "/i/ct0/.zarray"); a.tofile(d + "/i/ct0/0.0.0")
open(d + "/i/x.win", "w", newline="\n").write("".join("%d %d %d\n" % (z, y, x) for z in range(4) for y in range(4) for x in (2, 3)))
P
for a in "bm0 mid" "bf0 $D/i/x.win"; do set -- $a; out/infer "$D/i/last.nwc" "$D/i/ct0" "$D/i/$1" $O --t 48 --blend 48 --windows "$2" 2>&1 | tail -2; done
$PY - "$D" <<'P'
import sys; sys.path.insert(0, "tools"); import numpy as np
from zr import read
d = sys.argv[1]; a, b = (read(d + "/i/" + f, 0, 0, 0, 160, 176, 192).astype(int) for f in ("bm0", "bf0")); q = np.abs(a - b); print("windows left out as they are read against the same by a file: %.1e of the voxels other, by at most %d of 255" % ((q > 0).mean(), q.max()))
assert q.max() <= 1 and (q > 0).mean() < 1e-3 and (a[:, :, 100:] > 0).mean() > .1 and not a[:, :, :100].any(); print("ok")
P
