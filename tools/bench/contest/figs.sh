# figs.sh SCROLL DIR Z: the closing figures of a laid strip (after lay.sh): grades, fibres, height steps, red ground, which way the strip faces, its highest z, the strip and one section as pictures; into DIR/figs.txt
S=$1; B=$2; Z=$3; cd /root/$S; . /root/env.sh; export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4; P="nice python3 -W ignore"; F=$B/figs.txt; date -u > $F
export UM=$(python3 -c "import json; print(json.load(open('/root/pkg/$S.json')).get('um', 9.362))")   # um a voxel, for the tools that tell millimetres
grep -h "papyrus followed\|bridged ground:\|marked:" logs/layall*.log | tail -3 >> $F; head -5 $B/fibstep.txt >> $F; tail -1 $B/fibstep.txt >> $F
[ -e max/tools/bench/p3/levelsteps.py ] || { cp /root/pkg/levelsteps.py max/tools/bench/p3/; python3 /root/pkg/reum.py . $UM levelsteps.py; }; $P max/tools/bench/p3/levelsteps.py $B/s umb0.txt $B/levelsteps.tsv > $B/levelsteps.txt 2>&1 & 
$P /root/pkg/redkind.py $B/s $B/sl.npz > $B/redkind.txt 2>&1 &
$P /root/pkg/secstrip.py $B/s lay/raw3 $Z $B/sec.jpg >> $F 2>&1 &
$P - $B/s umb0.txt >> $F 2>&1 <<'Y' &
import sys, numpy as np
O = sys.argv[1]; T = open(O + ".txt").read().split(); h, w = int(T[0]), int(T[1]); X = np.memmap(O + ".xyz.f4", "f4", "r", shape=(h, w, 3)); G = np.memmap(O + ".g.u8", "u1", "r", shape=(h, w)); U = np.loadtxt(sys.argv[2]); mx = -1; mn = 1e9; n = np.zeros(3); dz = []; dT = []
for r in range(0, h - 8, 16): a = np.asarray(X[r]); mx = np.fmax(mx, np.nanmax(a[:, 0]) if np.isfinite(a[:, 0]).any() else -1); mn = np.fmin(mn, np.nanmin(a[:, 0]) if np.isfinite(a[:, 0]).any() else 1e9)
R = np.random.default_rng(1); r, c = R.integers(0, h - 8, 400000), R.integers(0, w - 8, 400000); k = np.lexsort((c, r)); r, c = r[k], c[k]; p, a, b = X[r, c], X[r + 6, c], X[r, c + 6]; ok = np.isfinite(p + a + b).all(1) & (G[r, c] >= 2) & (G[r + 6, c] >= 2) & (G[r, c + 6] >= 2); p, a, b = (v[ok] * 2 - .5 for v in (p, a, b))
print("node files z y x or x y z: spread of the three", np.round(p.std(0)), "lowest and highest of the first, level-0 voxels", mn * 2 - .5, mx * 2 - .5); dr, dc = a - p, b - p; print("up the rows the first coordinate grows by", round(float(np.median(dr[:, 0])), 2), "voxels in 6 nodes (24 cells wanted)")
u = np.stack([np.interp(p[:, 0], U[:, 0], U[:, i]) for i in (1, 2)], 1); out = p[:, 1:] - u; out /= np.linalg.norm(out, axis=1, keepdims=True)
zyx = np.cross(dr[:, ::-1], dc[:, ::-1])   # in (x, y, z)
zyx /= np.maximum(np.linalg.norm(zyx, axis=1, keepdims=True), 1e-9); s = zyx[:, 1] * out[:, 0] + zyx[:, 0] * out[:, 1]; print(f"d_row x d_col in (x, y, z) points away from the centre line at {(s > .5).mean():.3f} of the known ground, towards it at {(s < -.5).mean():.3f} (within 60 degrees of the ray)")
Y
wait; cat $B/levelsteps.txt $B/redkind.txt >> $F; python3 -c "
from PIL import Image; Image.MAX_IMAGE_PIXELS = None
im = Image.open('$B/s.png').convert('RGB'); im.save('$B/s.jpg', quality=88); print(im.size)" >> $F; echo "FIGS DONE" >> $F
