"""jprep.py K P...: slab K's own tiles of the grids P as passes in the slab's frame: boxes/t/gP (hard links, tiles.tsv), for the judge's spacing planes and for a vote kept whole (uw vote --keep 1); NZ 704. Tiles of the neighbours that reach in go to boxes/t/nP with places + 192, as whole9.py's vote has them"""
import sys, os, glob, numpy as np
sys.path.insert(0, "max/tools/bench/p3"); A = sys.argv[1:]; sys.argv = sys.argv[:1]; import whole9 as W
k = int(A[0]); z, y, ny, x, nx = W.T[k]; o = np.array([z, y, x]); n = np.array([704, ny, nx]); base = np.array([W.T[0][0], W.T[0][1], W.T[0][3]])
for p in map(int, A[1:]):
    for nm, js, off in (("g", (k,), 0), ("n", (k, k - 1, k + 1), 192)):
        d = f"boxes/t/{nm}{p}"; os.makedirs(d, exist_ok=True); L = []; seen = set()
        for g in [q for j in js for q in sorted(glob.glob(f"w/T/{j}/{p}/*")) if os.path.exists(q + "/org.txt")]:
            O = np.array(list(map(int, open(g + "/org.txt").read().split())))
            for w in W.rows(g):
                at = O + np.array(list(map(int, w[4:7]))) - o; u = f"{g}/t{int(w[0]):07d}.bin"
                if not os.path.exists(u) or tuple(at) in seen or not (((at >= 0).all() and at[0] + 192 <= n[0]) if off == 0 else ((at > 8 - 192) & (at < n - 8)).all()): continue
                seen.add(tuple(at)); L.append((tuple(int(v) for v in np.rint((at + o - base - W.SH[p]) / 154).astype(int) + 200), tuple(at), u))
        with open(d + "/tiles.tsv", "w") as f:
            for c, (g, at, u) in enumerate(sorted(L)):
                h = f"{d}/t{c:07d}.bin"; os.path.exists(h) and os.remove(h); os.link(u, h); f.write("\t".join([str(c), *map(str, g), *map(str, np.array(at) + off)]) + "\n")
        print(nm, p, len(L), "tiles", flush=True)
