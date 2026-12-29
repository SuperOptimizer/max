"""marklow.py O FACES.tsv TILES.tsv BAD.tsv: a whole strip whose count slips at single faces of units.py's cubes (facegate.py's two tables): trusted and "sure" ground within 256 voxels of the bad places goes down to likely. Bad places: the tiles of 512 x 512 voxels, on faces marked bad, where over .05 of the links are unmet.
Reads O.g0.u8 (the grades before "sure" was marked; else O.g.u8) and O.sure.u8, writes O.g-out.u8 and O.sure-out.u8 (mkpub.sh takes them when they are there) and BAD.tsv, for the folder that goes out. For strips of the RESERVED kind only: a lower strip whose gate fails does not go out (docs/unroll.md)"""
import sys, os, numpy as np
O, FA, TI, BAD = sys.argv[1:5]; h, w = (int(v) for v in open(O + ".txt").read().split()[:2]); rows = lambda f: [l.rstrip("\n").split("\t") for l in open(f)]
bad = {(r[0], r[1]) for r in rows(FA)[1:] if r[6] == "1"}; T = rows(TI); T = [T[0]] + [r for r in T[1:] if (r[0], r[1]) in bad]; open(BAD, "w", newline="\n").write("".join("\t".join(r) + "\n" for r in T)); assert len(T) > 1, "no bad place in the table"
S = {}   # which bits of 256 voxels lie by a bad place
for a, p, u, v, *_ in T[1:]:
    d = "zyx".index(a); o = [i for i in range(3) if i != d]
    for s in (-1, 0):
        for i in range(2):
            for j in range(2): c = [0, 0, 0]; c[d] = int(p) // 256 + s; c[o[0]] = int(u) // 256 + i; c[o[1]] = int(v) // 256 + j; S[tuple(c)] = 1
M = np.zeros((128, 64, 64), bool); M[tuple(np.array(list(S)).T)] = True
G = np.fromfile(O + (".g0.u8" if os.path.exists(O + ".g0.u8") else ".g.u8"), "u1").reshape(h, w); Q = np.fromfile(O + ".sure.u8", "u1").reshape(h, w); X = np.memmap(O + ".xyz.f4", "f4", "r", shape=(h, w, 3)); n = np.zeros(3, "i8")
for r in range(0, h, 64):
    x = np.asarray(X[r:r + 64]); f = np.isfinite(x[..., 0]); c = np.where(f[..., None], (x * 2 - .5) // 256, 0).astype("i4").clip(0, (127, 63, 63)); m = M[c[..., 0], c[..., 1], c[..., 2]] & f; g, q = G[r:r + 64], Q[r:r + 64]; n += (m & (g >= 2)).sum(), (m & (g == 3)).sum(), (m & (q > 0)).sum(); g[m & (g == 3)] = 2; q[m] = 0
G.tofile(O + ".g-out.u8"); Q.tofile(O + ".sure-out.u8"); print(f"{len(T) - 1} bad places on {len(bad)} faces: known ground within 256 voxels of them {n[0]} pixels, of it trusted, now likely {n[1]}, sure, no longer {n[2]}")
