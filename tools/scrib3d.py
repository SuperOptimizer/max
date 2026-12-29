"""scrib3d.py SCROLL OUT.zarr SHAPE(z,y,x) [--kind hand|grown|all] [--boxes FILE --keep MM (2.5)] [--labels ink,no_ink,...]: the stos 3D labels (tools/stos.py) as the trainer's voxels, on the native 9 um grid where
the scroll has a real scan and a transform, else on level 2 of the 2.4 um scan. A hand scribble is a line drawn in the 2.4 um voxels with a tube of radius 1 there, which is what stos itself was taught; a 9.6 um voxel
is 64 of those. Its share of the tube decides: a voxel with 3 or more of its points (tube voxels; for grown regions 8 or more) takes the label, all else stays unknown; one with ink and blank both is unknown.
255 ink; 1 no_ink (a person's word, on the sheet), and verso, verso_fibre, air too (hard blanks). Points within MM of the boxes are left out. Prints the voxels by label."""
import collections, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stos
from labels3d import B, Z, un, write
K = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if a * a + b * b + c * c <= 1])
def main():
    a = sys.argv[1:]; opt = {"--kind": "hand", "--boxes": "", "--keep": "2.5", "--labels": "ink,no_ink,verso,verso_fibre,air"}
    for k in opt:
        if k in a: i = a.index(k); opt[k] = a[i + 1]; del a[i:i + 2]
    s, out, shape = a[0], a[1], tuple(map(int, a[2].split(","))); reg = os.path.exists(f"{stos.R}/dl/reg/{s}/field.f32"); g = stos.Reg(s).native if reg else stos.level2; um = 9.362 if reg else 9.6
    if os.path.exists(out): raise SystemExit(out + " exists")
    X = np.array([[float(t) for t in l.split()[:6]] for l in open(opt["--boxes"]) if l.strip() and l[0] != "#"]) if opt["--boxes"] else np.zeros((0, 6)); m = float(opt["--keep"]) * 1000 / um; want = opt["--labels"].split(","); N = collections.Counter(); V = {}; C = collections.Counter()
    for _, i, l, gr, p in stos.rows(s):
        if l not in want or gr and opt["--kind"] == "hand" or not gr and opt["--kind"] == "grown": continue
        p = np.unique(np.rint(p).astype(np.int64)[:, None] + K, axis=0).reshape(-1, 3) if not gr else np.rint(p); p = np.unique(p, axis=0); q = np.rint(g(p.astype(np.float64))).astype(np.int64); k = ((q >= 0) & (q < shape)).all(1)
        for b in X: k &= np.linalg.norm(np.maximum(np.maximum(b[:3] - q, q - b[3:]), 0), axis=1) > m
        N[l, "left out"] += int((~k).sum()); v, n = np.unique(q[k], axis=0, return_counts=True); v = v[n >= (8 if gr else 3)]; C[l] += 1
        for c in np.unique(v // B, axis=0):
            u = v[(v // B == c).all(1)] - c * B; t = V.setdefault(tuple(map(int, c)), np.zeros((B, B, B), np.uint8)); o = t[tuple(u.T)]; w = 1 if l == "ink" else 2; t[tuple(u.T)] = o | w
            if l == "ink": N["ink"] += int(((o & 1) == 0).sum())
            else: N["blank"] += int(((o & 2) == 0).sum())
    T = {}; both = 0
    for c, t in V.items(): both += int((t == 3).sum()); T[c] = np.where(t == 3, 0, np.where(t == 1, 255, np.where(t == 2, 1, 0))).astype(np.uint8)
    write(out, shape, T, B); W = {}
    for k, v in T.items():
        r = v.reshape(16, 8, 16, 8, 16, 8).max((1, 3, 5)); o = [16 * (i % 8) for i in k]; W.setdefault(tuple(i // 8 for i in k), np.zeros((B, B, B), np.uint8))[o[0]:o[0] + 16, o[1]:o[1] + 16, o[2]:o[2] + 16] = r
    write(out[:-5] + "-c8.zarr", tuple((v + 7) // 8 for v in shape), W, B); print(s, opt["--kind"], dict(C), "voxels ink %d, blank %d, both (unknown) %d," % (N["ink"] - both, N["blank"] - both, both), "chunks", len(T), "points left out", {k[0]: v for k, v in N.items() if isinstance(k, tuple) and v})
if __name__ == "__main__": main()
