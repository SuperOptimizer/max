"""merge.py OUT.zarr RANK:IN.zarr ... [--jobs N (6)]: several label volumes of one scan as one. Voxel by voxel: a source that knows beats one that does not; a lower RANK wins; within a rank, ink against blank on the face is
unknown (neither is better known), else the one listed first. Blank by place (2) gives way to anything else of any rank. Writes OUT.zarr and OUT-c8.zarr; prints for each source its voxels that stay, and per pair ink
against blank where both know. Also the cells of 128^3 with 1/200 or more known (what src/train.c draws from)."""
import collections, glob, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from numcodecs import Zstd
B = 128
def rd(f): return np.frombuffer(Zstd().decode(open(f, "rb").read()), np.uint8).reshape(B, B, B)
def one(a):
    k, S, out = a; V = [(i, r, rd(f"{p}/{k}").ravel()) for i, (r, p) in enumerate(S) if os.path.exists(f"{p}/{k}")]; at = np.flatnonzero(np.bitwise_or.reduce([v for _, _, v in V])); V = [(i, r, v[at]) for i, r, v in V]   # the known voxels alone
    o = np.zeros(len(at), np.uint8); src = np.full(len(at), 255, np.uint8); rk = np.full(len(at), 99, np.int16); n = {}; dead = np.zeros(len(at), bool)
    for x, (i, r, v) in enumerate(V):
        for j, _, w in V[:x]: n[j, i] = np.bincount(np.where(w > 2, 0, 2)[(w > 0) & (w != 2) & (v > 0) & (v != 2)] + np.where(v > 2, 0, 1)[(w > 0) & (w != 2) & (v > 0) & (v != 2)], minlength=4)
        face = (v > 0) & (v != 2); free = (o == 0) | (o == 2); t = face & free & ~dead; same = face & ~free & (rk == r) & ((o > 2) != (v > 2)); o[t], src[t], rk[t] = v[t], i, r; o[same] = 0; dead |= same; t = (v == 2) & (o == 0) & ~dead; o[t], src[t] = 2, i
    c = [[int(((src == i) & (o > 127)).sum()), int(((src == i) & (o == 1)).sum()), int(((src == i) & (o == 2)).sum())] for i in range(len(S))]; f = np.zeros(B ** 3, np.uint8); f[at] = o
    if o.any(): open(f"{out}/{k}", "wb").write(Zstd(5).encode(f.tobytes()))
    return k, f.reshape(16, 8, 16, 8, 16, 8).max((1, 3, 5)), int((o > 0).sum()), c, n, int(dead.sum())
def main():
    a = sys.argv[1:]; J = 6
    if "--jobs" in a: i = a.index("--jobs"); J = int(a[i + 1]); del a[i:i + 2]
    out = a[0]; S = sorted([(int(t.split(":", 1)[0]), t.split(":", 1)[1]) for t in a[1:]], key=lambda t: t[0]); Z = [json.load(open(p + "/.zarray")) for _, p in S]; assert all(z["shape"] == Z[0]["shape"] for z in Z), [z["shape"] for z in Z]
    os.makedirs(out); json.dump(Z[0], open(out + "/.zarray", "w")); K = sorted({os.path.basename(f) for _, p in S for f in glob.glob(p + "/*.*.*")}); T = np.zeros((len(S), 3), np.int64); N = collections.defaultdict(lambda: np.zeros(4, np.int64)); C = {}; cells = dead = 0
    with ProcessPoolExecutor(J) as e:
        for k, m, kn, c, n, d in e.map(one, [(k, S, out) for k in K], chunksize=8):
            T += c; cells += kn * 200 >= B ** 3; dead += d; u = [int(v) for v in k.split(".")]; q = [16 * (v % 8) for v in u]
            if m.any(): C.setdefault(tuple(v // 8 for v in u), np.zeros((B,) * 3, np.uint8))[q[0]:q[0] + 16, q[1]:q[1] + 16, q[2]:q[2] + 16] = m
            for p, v in n.items(): N[p] += v
    c8 = out[:-5] + "-c8.zarr"; os.makedirs(c8); json.dump(dict(Z[0], shape=[(s + 7) // 8 for s in Z[0]["shape"]]), open(c8 + "/.zarray", "w"))
    for k, v in C.items(): open(c8 + "/%d.%d.%d" % k, "wb").write(Zstd(5).encode(v.tobytes()))
    nm = [os.path.basename(p)[:-5] for _, p in S]; print("==", os.path.basename(out)[:-5], "ink %d, blank %d, by place %d voxels; %d cells of 1/200 or more; %d voxels unknown for ink against blank" % (*T.sum(0), cells, dead))
    for i, (r, _) in enumerate(S): print("  ", r, nm[i], "stay: ink %d, blank %d, by place %d" % tuple(T[i]))
    for (i, j), v in sorted(N.items()):
        if v.sum(): print("  ", nm[i], "/", nm[j], "both ink %d, ink/blank %d, blank/ink %d, both blank %d" % tuple(v))
if __name__ == "__main__": main()
