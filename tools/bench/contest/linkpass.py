"""linkpass.py K OUT SRC P [SRC P ..]: tile folders SRC/P/L* (org.txt, tiles.tsv; SRC may hold {k}: slab K and its neighbours) as one pass a grid for `uw vote` over slab K's first 704 slices: OUT/<name><P> with hard links, places + 192; name: the letter before the colon, NAME:SRC"""
import sys, os, glob, numpy as np
A = sys.argv[1:]; k = int(A[0]); OUT = A[1]; T = {int(l.split()[0]): list(map(int, l.split()[1:])) for l in open("slabs.txt")}; SH = [(0, 0, 0), (18, 56, 96), (38, 114, 38), (56, 18, 134)]; z, y, ny, x, nx = T[k]; o = np.array([z, y, x]); n = np.array([704, ny, nx]); base = np.array([T[0][0], T[0][1], T[0][3]])
for ns, p in zip(A[2::2], map(int, A[3::2])):
    nm, src = ns.split(":"); d = f"{OUT}/{nm}{p}"; os.makedirs(d, exist_ok=True); L = []; seen = set()
    for g in [q for j in ((k, k - 1, k + 1) if "{k}" in src else (k,)) for q in sorted(glob.glob(f"{src.replace('{k}', str(j))}/{p}/L*")) if os.path.exists(q + "/org.txt")]:
        O = np.array(list(map(int, open(g + "/org.txt").read().split())))
        for w in (l.split() for f in glob.glob(g + "/tiles*.tsv") for l in open(f)):
            if not (w and w[0].isdigit()): continue
            at = O + np.array(list(map(int, w[4:7]))) - o; u = f"{g}/t{int(w[0]):07d}.bin"
            if not os.path.exists(u) or tuple(at) in seen or not ((at > 8 - 192) & (at < n - 8)).all(): continue
            q = (at + o - base - SH[p]) / 154; assert abs(q[0] - np.rint(q[0])) < 1e-6, (g, at)   # layers on the lattice; in y and x the last tile lies at the box's end, as in whole9.py
            seen.add(tuple(at)); L.append((tuple(int(v) for v in np.rint(q).astype(int) + 200), tuple(at), u))
    with open(d + "/tiles.tsv", "w") as f:
        for c, (g, at, u) in enumerate(sorted(L)): h = f"{d}/t{c:07d}.bin"; os.path.exists(h) and os.remove(h); os.link(u, h); f.write("\t".join([str(c), *map(str, g), *map(str, np.array(at) + 192)]) + "\n")
    print(nm, p, len(L), "tiles; layers at", sorted({a[1][0] for a in L}), flush=True)
