"""score.py MAP LABELS.zarr OUT.json [--moved 100] [--near 0] [--ink 127] [--blank 13] [--pieces TSV SCAN [--most 2000]]: a gambiarra map against people's 3D labels. MAP: the map's level 1 (a folder, 9.6 um); LABELS: a zarr v2 of u8 (0 not labelled, 1 blank, 2 blank by its place only,
3 .. 255 ink's share, 1 + 254 p; over --ink ink, 1 and 3 .. --blank blank, the rest is left out), on the same grid. With --pieces the labels lie on another scan's grid: the table's lines (kind, set, known, ink, "z y x d scan - um labels M") whose set is LABELS' name and whose
scan begins with SCAN give boxes of that scan's finest voxels p, and the label of p is at floor(M p + .5).
The order (AUC) of ink over blank, its error by drawing whole blocks of 1,024 cells, the map's 10th, 50th and 90th percentile on both; and the same for the map moved sideways by 100 cells: what the place alone gives. --near 2: the map's highest value within 2 cells
instead of the cell's own. Needs BOX, max's program box, and zstandard"""
import functools, glob, json, os, random, subprocess, sys, tempfile, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np, zstandard
def auc(I, B):   # from two histograms of 256
    n, m = I.sum(), B.sum(); return float(((np.cumsum(B) - B / 2) * I).sum() / n / m) if n and m else None
def main():
    M, L, out = sys.argv[1:4]; L = L.rstrip("/"); opt = lambda k, d: int(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d; mv, near = opt("--moved", 100), opt("--near", 0); C = json.load(open(L + "/.zarray"))["chunks"]; T = tempfile.mkdtemp()
    @functools.lru_cache(2000)
    def chunk(k):
        try: return np.frombuffer(zstandard.ZstdDecompressor().decompress(open(L + "/" + ".".join(map(str, k)), "rb").read(), max_output_size=int(np.prod(C))), np.uint8).reshape(C)
        except FileNotFoundError: return None
    def labels(o, M4, n):   # the labels at the centres of n^3 cells of 4 fine voxels from cell o on
        g = [(np.arange(a, a + n) + .5) * 4 - .5 for a in o]; q = np.zeros((n, n, n), np.uint8); X = [np.floor(M4[i, 0] * g[0][:, None, None] + M4[i, 1] * g[1][None, :, None] + M4[i, 2] * g[2][None, None, :] + M4[i, 3] + .5).astype(np.int64) for i in range(3)]; k = (X[0] // C[0] << 40) + (X[1] // C[1] << 20) + X[2] // C[2]
        for u in np.unique(k):
            c = chunk((int(u >> 40), int(u >> 20 & 0xFFFFF), int(u & 0xFFFFF))) if u >= 0 else None
            if c is not None: m = k == u; q[m] = c[X[0][m] % C[0], X[1][m] % C[1], X[2][m] % C[2]]
        return q
    if "--pieces" in sys.argv:
        t, scan = sys.argv[sys.argv.index("--pieces") + 1:][:2]; P = [l.rstrip("\n").split("\t") for l in open(t)]; P = [p[4].split(" ") for p in P if p[1] == os.path.basename(L) and p[4].split(" ")[4].split("/")[-2].startswith(scan)]; random.Random(0).shuffle(P); print(len(P), "pieces on that scan")
        jobs = [("-".join(p[:3]), [int(v) // 4 for v in p[:3]], functools.partial(labels, [int(v) // 4 for v in p[:3]], np.array(p[-12:], float).reshape(3, 4), int(p[3]) // 4)) for p in P[:opt("--most", 2000)]]
    else: jobs = [(os.path.basename(f), [int(v) * c for v, c in zip(os.path.basename(f).split("."), C)], functools.partial(chunk, tuple(map(int, os.path.basename(f).split("."))))) for f in sorted(glob.glob(L + "/[0-9]*"))]
    def one(j):
        k, o, l = j; l = l(); i, b = l > opt("--ink", 127), (l == 1) | (l >= 3) & (l <= opt("--blank", 13)); h = []; D = l.shape
        if not i.any() and not b.any(): return None
        t = f"{T}/{k}"; n = [c + mv for c in D]; subprocess.run([os.environ["BOX"], M, *map(str, o), *map(str, n), t], check=True, stdout=subprocess.DEVNULL); a = np.fromfile(t, np.uint8).reshape(n); os.remove(t)
        for ax in range(3) if near else ():
            b0 = a.copy()
            for s in range(1, near + 1): c, e = [slice(None)] * 3, [slice(None)] * 3; c[ax], e[ax] = slice(s, None), slice(None, -s); c, e = tuple(c), tuple(e); np.maximum(a[e], b0[c], out=a[e]); np.maximum(a[c], b0[e], out=a[c])
        for z, y, x in ((0, 0, 0), (0, mv, 0), (0, 0, mv), (mv, 0, 0)): m = a[z:z + D[0], y:y + D[1], x:x + D[2]]; r = m > 0; h += [np.bincount(m[i & r], minlength=256), np.bincount(m[b & r], minlength=256)]
        return k, h + [np.array([i.sum(), b.sum(), (i & (a[:D[0], :D[1], :D[2]] > 0)).sum()] + [0] * 253)], tuple(v // 1024 for v in o)
    with ThreadPoolExecutor(int(os.environ.get("CORES") or 12)) as E: K, H, W0 = zip(*(r for r in E.map(one, jobs) if r))
    H = np.array(H).astype(float); S = H.sum(0); g = np.random.default_rng(0); U = {k: i for i, k in enumerate(sorted(set(W0)))}; G = np.zeros((len(U), 2, 256)); [np.add.at(G, U[k], h[:2]) for k, h in zip(W0, H)]
    A = [auc(*np.tensordot(np.bincount(g.integers(0, len(G), len(G)), minlength=len(G)), G, 1)) for _ in range(300)]; A = [a for a in A if a is not None]
    q = lambda h: [int(np.searchsorted(np.cumsum(h), h.sum() * p)) for p in (.1, .5, .9)]; c = [auc(*h[:2]) for h in H]
    R = dict(near=near, map=M, labels=L, boxes=len(H), blocks=len(G), ink=int(S[8][0]), blank=int(S[8][1]), read=float(S[8][2] / max(1, S[8][0])), auc=auc(S[0], S[1]), auc_90=[float(v) for v in np.percentile(A, [5, 95])], moved=[auc(S[2 * k], S[2 * k + 1]) for k in (1, 2, 3)], ink_pct=q(S[0]), blank_pct=q(S[1]),
        ink_over_0=float(S[0][128:].sum() / S[0].sum()), blank_over_0=float(S[1][128:].sum() / S[1].sum()), by_box={k: (round(a, 3), int(h[0].sum()), int(h[1].sum())) for k, a, h in zip(K, c, H) if a is not None})
    json.dump(R, open(out, "w"), indent=1); print({k: v for k, v in R.items() if k != "by_box"}); v = [a for a in c if a is not None]; print("boxes with both kinds:", len(v), "median AUC %.3f" % np.median(v), "over .5:", sum(a > .5 for a in v))
main()
