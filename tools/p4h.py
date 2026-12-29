"""p4h.py: Paris 4's native ink labels (p4h, boxes b0..b3), evaluation only.

  p4h.py locate CT_L2 P4H OUT.tsv    finds each box in the scan's 9.6 um level from its own 9.362 um CT (vol9.zarr): normalised correlation
                                     over whole voxels near the coarse guess below, the fraction by a parabola. OUT: box, corner z y x in 9.6 um
                                     voxels (the centre of vol9's voxel 0), correlation, the runner-up beyond 3 voxels
  p4h.py score P4H LOC.tsv NAME=ZARR...   scores on the labels. ZARR: ink (u8) on the scan's 9.6 um grid, or a pattern with {b} (0..3): on that
                                     box's vol9 grid. "ct:" before a path: brightness, scored in both directions, the better one given.
  p4h.py raster P4H OUTDIR SEED      for pictures only (valview.py): OUTDIR/bK/lab.zarr, the points as a label volume on the box's vol9 grid (255 ink, 1 blank), the surface moved 2.5 voxels along its normal and 3 voxels thick, and bK/boxes.txt:
                                     two ink voxels drawn by SEED within 100 voxels of the middle, whose sheets are shown
Definitions are mega's tools/ink3d.py's: at each labelled surface point the volume is sampled (trilinear) along the normal every 0.25 voxel
of 9.362 um. vox: AUC over all the samples at |t| <= 1.5; k2: AUC of the maximum over |t| <= 2; k2s: k2 after moving the surface 2.5 voxels
along its normal (the labels lie that far inside the ink: mega, 2026-12-17); AP and the ink share go with k2. The four boxes pooled, then
each box's k2. surf.bin: int64 n, float32 pos[n][3], nrm[n][3], uint8 ink[n]. Points outside a volume do not occur (checked)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zr import read
UM9, UM2, R = 9.362, 9.6, 9.362 / 9.6
GUESS = [(53216, 16128, 19072), (49984, 18048, 15872), (53184, 15488, 17792), (53184, 16128, 20352)]   # 2.4 um voxels, +-32 (76.8 um level)
def tri(a, q):
    i = np.floor(q).astype(np.int64); w = (q - i).astype(np.float32)
    assert (i >= 0).all() and (i + 1 < np.array(a.shape)).all(), "a point outside the volume"
    r = np.zeros(len(q), np.float32)
    for c in range(8):
        d = np.array([c >> 2, c >> 1 & 1, c & 1]); r += np.prod(np.where(d, w, 1 - w), 1) * a[tuple((i + d).T)]
    return r
def surf(d):
    b = open(d + "/surf.bin", "rb").read(); n = int(np.frombuffer(b, np.int64, 1)[0]); assert len(b) == 8 + 25 * n
    f = np.frombuffer(b, np.float32, 6 * n, 8).reshape(2, n, 3); return f[0].astype(np.float64), f[1].astype(np.float64), np.frombuffer(b, np.uint8, n, 8 + 24 * n) > 0
def auc_ap(s, y):
    o = np.argsort(-s, kind="stable"); s, y = s[o], y[o]; e = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
    tp = np.cumsum(y)[e].astype(float); fp = e + 1 - tp; p, n = tp[-1], fp[-1]; dt = np.diff(np.r_[0, tp]); df = np.diff(np.r_[0, fp])
    return float((df * (tp - dt / 2)).sum() / p / n), float((dt * tp / (tp + fp)).sum() / p)
def locate(ctp, d, out):
    f = open(out, "w", newline="\n")
    for k, g in enumerate(GUESS):
        v = read(f"{d}/b{k}/p4h-b{k}/vol9.zarr", 0, 0, 0, 328, 328, 328).astype(np.float32); c0 = np.array(g) // 4 - 14
        V = read(ctp, *c0, 352, 352, 352).astype(np.float32)
        ax = np.arange(24, 296) / R; g3 = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)   # (272 scan voxels a side)
        T = tri(v, g3).reshape(272, 272, 272); S = (slice(None, None, 3),) * 3; t = T[S]; t = (t - t.mean()) / t.std(); C = np.zeros((29, 29, 29))
        def at(s):
            u = V[s[0] + 24:s[0] + 296, s[1] + 24:s[1] + 296, s[2] + 24:s[2] + 296][S]; return float(((u - u.mean()) * t).mean() / u.std())
        for s in np.ndindex(29, 29, 29): C[s] = at(s)
        b = np.array(np.unravel_index(C.argmax(), C.shape)); m = C.max(); fr = np.zeros(3)
        for a in range(3):
            if 0 < b[a] < 28:
                e = np.eye(3, dtype=int)[a]; l, h = C[tuple(b - e)], C[tuple(b + e)]; fr[a] = .5 * (l - h) / (l - 2 * m + h)
        far = np.max(np.abs(np.indices(C.shape) - b[:, None, None, None]), 0) > 3; p = c0 + b + fr
        f.write(f"b{k}\t" + "\t".join(f"{q:.3f}" for q in p) + f"\t{m:.4f}\t{C[far].max():.4f}\n"); f.flush(); print(k, p, m, C[far].max(), "at", b, flush=True)
def score(d, loc, specs):
    O = {l.split("\t")[0]: np.array(list(map(float, l.split("\t")[1:4]))) for l in open(loc)}; T = np.arange(-2, 2.001, .25); F = [surf(f"{d}/b{k}/p4h-b{k}") for k in range(4)]
    y = np.concatenate([f[2] for f in F]); print(f"{len(y)} points, ink {y.mean():.4f}\nname\tvox\tk2\tk2s\tAPk2\tb0\tb1\tb2\tb3")
    for sp in specs:
        nm, p = sp.split("=", 1); ct = p.startswith("ct:"); p = p[3:] if ct else p; M, M2 = [], []
        for k, (pos, nrm, ink) in enumerate(F):
            q = pos if "{b}" in p else O[f"b{k}"] + pos * R; st = 1 if "{b}" in p else R
            lo = np.maximum(np.floor(q.min(0)).astype(int) - 8, 0); hi = np.ceil(q.max(0)).astype(int) + 8
            a = read(p.replace("{b}", str(k)), *lo, *(hi - lo)).astype(np.float32); f = lambda sh: np.stack([tri(a, q - lo + (t + sh) * st * nrm) for t in T], 1)
            M.append(f(0)); M2.append(f(2.5))
        P, P2 = np.concatenate(M), np.concatenate(M2); band = np.abs(T) <= 1.5; Y = np.repeat(y, band.sum())
        def row(g):
            v = [auc_ap(g(P[:, band]).ravel(), Y)[0], *auc_ap(g(P).max(1), y), auc_ap(g(P2).max(1), y)[0]]
            return [v[0], v[1], v[3], v[2]] + [auc_ap(g(m).max(1), f[2])[0] for m, f in zip(M, F)]
        r = row(lambda x: x)
        if ct: r2 = row(lambda x: -x); nm, r = (nm + "(dark)", r2) if r2[1] > r[1] else (nm + "(bright)", r)
        print(nm + "\t" + "\t".join(f"{v:.4f}" for v in r), flush=True)
def raster(d, od, seed):
    r = np.random.default_rng(int(seed))
    for k in range(4):
        o = f"{od}/b{k}"; pos, nrm, ink = surf(f"{d}/b{k}/p4h-b{k}"); a = np.zeros((384,) * 3, "u1"); os.makedirs(o + "/lab.zarr")
        for v, m in ((1, ~ink), (255, ink)):
            for t in np.arange(1, 4.01, .5): a[tuple(np.clip(np.round(pos[m] + t * nrm[m]).astype(int), 0, 327).T)] = v
        open(o + "/lab.zarr/.zarray", "w").write(json.dumps(dict(zarr_format=2, shape=[384] * 3, chunks=[128] * 3, dtype="|u1", compressor=None, fill_value=0, order="C", filters=None)))
        for c in np.ndindex(3, 3, 3): open(o + "/lab.zarr/" + ".".join(map(str, c)), "wb").write(a[tuple(slice(128 * i, 128 * i + 128) for i in c)].tobytes())
        I = np.argwhere((a == 255) & (np.abs(np.indices(a.shape) - 164).max(0) < 100)); s = [I[r.integers(len(I))] for _ in range(2)]
        open(o + "/boxes.txt", "w", newline="\n").write("".join(",".join(map(str, [0, 0, 0, 328, 328, 328, *q])) + "\n" for q in s)); print(k, len(ink), "points, ink", ink.mean().round(3), s)
if __name__ == "__main__":
    if sys.argv[1] == "locate": locate(*sys.argv[2:5])
    elif sys.argv[1] == "raster": raster(*sys.argv[2:5])
    else: score(sys.argv[2], sys.argv[3], sys.argv[4:])
