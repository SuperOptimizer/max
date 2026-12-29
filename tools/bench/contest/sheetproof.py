"""sheetproof.py OLD NEW CT OUT N SEED [all|bend|R,C;R,C...]: were the nodes that src/seam.c took out of a strip on another sheet than the ground round them? (docs/wsm.md, "The saw")
Places by lot among the nodes with bit 4 of NEW.hop, trusted or likely ground, each node alike, so by area; bend: only where the strip as it stood turns by 45 degrees and more within 6 nodes each way; or the places named. Places whose scan is not all on the disk are drawn again.
OUT-k.jpg, five places each: the scan cut along the strip and up it, 48 nodes, in the frame of the smoothed new surface; above alone, below with the old nodes: green kept, red taken out, and yellow where a taken node was put (closed); right of it the scan on the old and on the new surface, 3.6 mm wide, holes blue.
The nodes taken out were rightly so if the sheet of the green ones runs on from both sides past the red ones, wrongly if it goes down (up) to them. Whorls, like the grain of planed wood, say that a surface cuts through the layers. OUT.tsv: number, row, column, how far the old node lies from the frame, voxels, 1 closed 0 a hole.
sheetproof.py pair A B CT OUT N SEED [all|bend|at=FILE:CODES|lost=FILE:CODES]: two maps of one strip in one grid, places by lot where both have a node, trusted or likely, and these lie over 5 voxels apart across the sheet. Each place twice, one map a picture, which is first by lot: the frame is the smoothed middle of both; dots green, the node drawn white.
at=FILE:CODES: only places of these codes in FILE (a byte a node). lost=FILE:CODES: instead the places A has and B has not, of these codes in loss.py's file; A always first.
OUT.key.tsv says which was which (number, row, column, first map A or B, how far apart): not to be looked at before the verdicts are written down.
CT: a zarr on this disk, read by vcbox (tools/bench/p3/vcbox.c); DIR=URL: the pieces wanted are fetched from URL first (tools/atlas/ct.py)"""
import sys, os, subprocess, tempfile, numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import map_coordinates, gaussian_filter, zoom
from PIL import Image
T = 24; D = 36; K = T + 2
def load(o, e, ty="u1", c=()):
    if os.path.exists(f"{o}.{e}.npy"): return np.load(f"{o}.{e}.npy", "r")
    h, w = map(int, open(o + ".txt").read().split()[:2]); return np.memmap(f"{o}.{e}." + ("f4" if ty == "f4" else "u8"), ty, "r", shape=(h, w) + c)
def box(CT, lo, hi):
    with tempfile.NamedTemporaryFile(dir="/dev/shm") as f: subprocess.run([os.environ.get("VCBOX", "/root/bin/vcbox"), CT, *map(str, lo), *map(str, hi - lo), f.name, "2"], check=True, stdout=subprocess.DEVNULL); return np.fromfile(f.name, "u1").reshape(hi - lo)
def smooth(S, g, s): f = lambda v: gaussian_filter(v, s); u = f(g.astype("f8")); return np.stack([f(np.where(g, S[..., i], 0)) / np.maximum(u, 1e-9) for i in range(S.shape[2])], 2), u
def flat(S, g, s):   # S smoothed: the means' own middle does not lie at the node beside a hole, so the grid's places are smoothed with it and taken out again
    q = np.stack(np.meshgrid(*map(np.arange, S.shape[:2]), indexing="ij"), 2).astype("f8"); P, u = smooth(S, g, s); m, _ = smooth(q, g, s); a, b = np.gradient(P, axis=0), np.gradient(P, axis=1); d = q - m; return P + a * d[..., :1] + b * d[..., 1:], u
class Place:
    def __init__(s, M, S, H, CT, r, c):
        q = (slice(r - K, r + K + 1), slice(c - K, c + K + 1)); s.old, new, s.h = np.asarray(M[q], "f8") * 2 - .5, np.asarray(S[q], "f8") * 2 - .5, np.asarray(H[q]); s.hole = ~np.isfinite(new[..., 0]); s.ok = np.isfinite(s.old).all() and s.hole.mean() < .7
        if not s.ok: return
        s.ref, u = flat(new, ~s.hole, 2.5); s.new = np.where(s.hole[..., None], flat(new, ~s.hole, 1.2)[0], new); s.n = np.cross(np.gradient(s.ref, axis=0), np.gradient(s.ref, axis=1)); s.n /= np.maximum(np.linalg.norm(s.n, axis=2, keepdims=True), 1e-9)
        X = np.concatenate([(s.ref + d * s.n)[2:-2, 2:-2].reshape(-1, 3) for d in (-D, D)] + [s.old[2:-2, 2:-2].reshape(-1, 3)]); lo, hi = np.floor(X.min(0)).astype(int) - 2, np.ceil(X.max(0)).astype(int) + 3; s.ok = (hi - lo).max() < 900 and (u > 1e-3).all()
        if s.ok: s.V = box(CT, lo, hi).astype("f4"); s.lo = lo; s.ok = (s.at(s.ref[2:-2, 2:-2]) > 0).mean() > .995
        s.off, s.to = (((q - s.ref) * s.n).sum(2) for q in (s.old, s.new))
    def at(s, P): return map_coordinates(s.V, np.moveaxis(P - s.lo, -1, 0), order=1)
    def cut(s, ax):   # columns: 8 to a node, rows: depth
        P, N = (s.ref[K], s.n[K]) if ax else (s.ref[:, K], s.n[:, K]); t = np.linspace(2, 2 * K - 2, 16 * T + 1); j = np.arange(2 * K + 1); p, n = (np.stack([np.interp(t, j, Q[:, i]) for i in range(3)], 1) for Q in (P, N)); d = np.arange(-D, D + 1)[:, None, None]; return s.at(p[None] + d * n[None])
    def face(s, P): return s.at(np.stack([zoom(P[2:-2, 2:-2, i], 6, order=1) for i in range(3)], 2))
class Pair(Place):
    def __init__(s, A, B, CT, r, c, lost=False):
        q = (slice(r - K, r + K + 1), slice(c - K, c + K + 1)); s.S = [np.asarray(m[q], "f8") * 2 - .5 for m in (A, B)]; g = [np.isfinite(v[..., 0]) for v in s.S]; far = np.linalg.norm(np.nan_to_num(s.S[0] - s.S[1]), axis=2) > 60; both = g[0] & g[1] & ~far; m = np.where(both[..., None], (s.S[0] + s.S[1]) / 2, np.where(g[1][..., None], s.S[1], s.S[0])); k = g[0] | g[1]; s.ok = k.mean() > .5
        if not s.ok: return
        s.ref, u = flat(m, k, 2.5); s.n = np.cross(np.gradient(s.ref, axis=0), np.gradient(s.ref, axis=1)); s.n /= np.maximum(np.linalg.norm(s.n, axis=2, keepdims=True), 1e-9); s.gap = float(((s.S[1] - s.S[0]) * s.n).sum(2)[K, K]); s.ok = (lost or 5 < abs(s.gap) < 60) and (u > 1e-3).all()
        if not s.ok: return
        s.g = g; s.S = [np.where(k_[..., None], v, flat(v, k_, 1.2)[0]) if (k_.mean() > .3) else np.where(k_[..., None], v, s.ref) for v, k_ in zip(s.S, g)]; X = np.concatenate([(s.ref + d * s.n)[2:-2, 2:-2].reshape(-1, 3) for d in (-D, D)]); s.lo, s.hi = np.floor(X.min(0)).astype(int) - 2, np.ceil(X.max(0)).astype(int) + 3; s.ok = (s.hi - s.lo).max() < 900; s.CT = CT
    def read(s): s.V = box(s.CT, s.lo, s.hi).astype("f4"); return (s.at(s.ref[2:-2, 2:-2]) > 0).mean() > .995
def drawpair(pl, first):
    F = [pl.face(q) for q in pl.S]; ab = np.percentile(np.concatenate(F), [2, 99.5]); rows = []; I = [pl.cut(ax) for ax in (1, 0)]; Z = [np.kron(grey(i, *np.percentile(i, [2, 99.5])), np.ones((2, 2, 1), "u1")) for i in I]
    for m in (first, 1 - first):
        part = []
        for ax, z in zip((1, 0), Z):
            C = z.copy(); off = ((pl.S[m] - pl.ref) * pl.n).sum(2); off, g = (off[K], pl.g[m][K]) if ax else (off[:, K], pl.g[m][:, K])
            for t in range(2 * T + 1):
                y, x = int(round((off[t + 2] + D) * 2)), t * 16
                if g[t + 2] and 2 <= y < C.shape[0] - 2: C[y - 2:y + 3, max(x - 2, 0):x + 3] = (255, 255, 255) if t == T else (60, 255, 60)
            part += [C, np.full((C.shape[0], 6, 3), 255, "u1")]
        f = grey(F[m], *ab); h = zoom(~pl.g[m][2:-2, 2:-2], 6, order=0); f[h] = f[h] // 2 + np.array([20, 50, 127], "u1"); rows.append((part, f))
    L = np.concatenate([np.concatenate(rows[0][0], 1), np.full((4, sum(q.shape[1] for q in rows[0][0]), 3), 255, "u1"), np.concatenate(rows[1][0], 1)]); hh = max(L.shape[0], rows[0][1].shape[0]); pad = lambda q: np.concatenate([q, np.full((hh - q.shape[0], q.shape[1], 3), 255, "u1")]); return np.concatenate([pad(L), pad(rows[0][1]), np.full((hh, 6, 3), 255, "u1"), pad(rows[1][1])], 1)
def fetch(CT, boxes):
    d, u = CT.split("=", 1); import json; sys.path.insert(0, os.environ.get("ATLAS", "/root/flat")); import ct
    k = np.concatenate([np.stack(np.meshgrid(*[np.arange(a // 128, (b - 1) // 128 + 1) for a, b in zip(lo, hi)], indexing="ij"), -1).reshape(-1, 3) for lo, hi in boxes]); ct.get(u.rstrip("/"), d, k, 24)
def pairs(A, B, GA, GB, R, only):
    h, w = GA.shape; out = []
    for c in range(0, w, 4096):
        s = (slice(None), slice(c, c + 4096)); m = (np.asarray(GA[s]) > 1) & (np.asarray(GB[s]) > 1); d = np.linalg.norm(np.nan_to_num(np.asarray(A[s]) - np.asarray(B[s])), axis=2) * 2; r, q = np.nonzero(m & (d > 5) & (d < 80))
        if only: j = (bend(np.asarray(A[s])) | bend(np.asarray(B[s])))[r, q]; r, q = r[j], q[j]
        out.append(np.c_[r, q + c])
    P = np.concatenate(out); n = len(P); P = P[(P[:, 0] >= K) & (P[:, 0] < h - K) & (P[:, 1] >= K) & (P[:, 1] < w - K)]; return P[R.permutation(len(P))], n
def bend(Z):   # Z: h w 3: does it turn by 45 degrees within 6 nodes each way, along or up
    o = np.zeros(Z.shape[:2], bool)
    for ax in (0, 1):
        t = Z[6:] - Z[:-6] if ax == 0 else Z[:, 6:] - Z[:, :-6]; a, b = (t[:-6], t[6:]) if ax == 0 else (t[:, :-6], t[:, 6:]); la, lb = np.linalg.norm(a, axis=2), np.linalg.norm(b, axis=2); g = ((a * b).sum(2) < .707 * la * lb) & (la > 12) & (lb > 12) & (la < 40) & (lb < 40); o[(slice(6, -6), slice(None)) if ax == 0 else (slice(None), slice(6, -6))] |= g
    return o
def lot(H, G, M, R, only):
    h, w = H.shape; out = []
    for c in range(0, w, 4096):
        r, q = np.nonzero(((np.asarray(H[:, c:c + 4096]) & 4) > 0) & (np.asarray(G[:, c:c + 4096]) > 1))
        if only: a = max(c - 8, 0); j = bend(np.asarray(M[:, a:min(c + 4104, w)]))[r, q + c - a]; r, q = r[j], q[j]
        out.append(np.c_[r, q + c])
    P = np.concatenate(out); P = P[(P[:, 0] >= K) & (P[:, 0] < h - K) & (P[:, 1] >= K) & (P[:, 1] < w - K)]; return P[R.permutation(len(P))]
def grey(I, a, b): return np.stack([((I - a) / max(b - a, 1) * 255).clip(0, 255).astype("u1")] * 3, 2)
def draw(pl):
    part = []
    for ax in (1, 0):
        I = pl.cut(ax); Z = np.kron(grey(I, *np.percentile(I, [2, 99.5])), np.ones((2, 2, 1), "u1")); C = Z.copy(); off, to, h = (q[K] if ax else q[:, K] for q in (pl.off, pl.to, pl.h))
        def dot(t, d, col): y, x = int(round((d + D) * 2)), t * 16; C[max(y - 2, 0):max(y + 3, 0), max(x - 2, 0):x + 3] = col
        for t in range(2 * T + 1):
            if h[t + 2] & 4 and not h[t + 2] & 16: dot(t, to[t + 2], (255, 220, 0))
            dot(t, off[t + 2], (255, 40, 40) if h[t + 2] & 4 else (60, 255, 60))
        C[:6, C.shape[1] // 2 - 1:C.shape[1] // 2 + 2] = 255; part.append(np.concatenate([Z, np.full((3, Z.shape[1], 3), 90, "u1"), C]))
    F = [pl.face(q) for q in (pl.old, pl.new)]; ab = np.percentile(np.concatenate(F), [2, 99.5]); F = [grey(q, *ab) for q in F]; m = zoom(pl.hole[2:-2, 2:-2].astype("u1"), 6, order=0) > 0; F[1][m] = F[1][m] // 2 + np.array([20, 50, 127], "u1"); hh = part[0].shape[0]; j = np.full((hh, 6, 3), 255, "u1")
    pad = lambda q: np.concatenate([q[:hh], np.full((max(hh - q.shape[0], 0), q.shape[1], 3), 255, "u1")]); return np.concatenate([part[0], j, part[1], j, pad(F[0]), j, pad(F[1])], 1)
if __name__ == "__main__" and sys.argv[1] == "pair":
    A, B, CT, OUT, N, SEED = sys.argv[2:8]; N = int(N); R = np.random.default_rng(int(SEED)); a, b = (load(q, "xyz", "f4", (3,)) for q in (A, B)); W = "".join(sys.argv[8:9]); LO = W.startswith("lost="); o = []
    if "=" in W: F, q = W.split("=", 1)[1].rsplit(":", 1); P = np.argwhere(np.isin(np.fromfile(F, "u1").reshape(a.shape[:2]), [int(v) for v in q.split(",")])); n = len(P); P = P[(P >= K).all(1) & (P < np.array(a.shape[:2]) - K).all(1)]; P = P[R.permutation(len(P))[:200 * N]]
    else: P, n = pairs(a, b, load(A, "g"), load(B, "g"), R, W == "bend")
    i = 0; d = CT.split("=")[0]
    with ThreadPoolExecutor(int(os.environ.get("NT", 8))) as TP:
        while len(o) < N and i < len(P):
            L = [Pair(a, b, d, *p, LO) for p in P[i:i + N]]; L = [(x, p) for x, p in zip(L, P[i:i + N]) if x.ok]; i += N
            if "=" in CT and L: fetch(CT, [(x.lo, x.hi) for x, _ in L])
            o += [q for q, ok in zip(L, TP.map(lambda q: q[0].read(), L)) if ok]
        o = o[:N]; first = np.zeros(len(o), int) if LO else R.integers(0, 2, len(o)); im = list(TP.map(lambda q: drawpair(q[0][0], int(q[1])), zip(o, first)))
    rows = [q for x in im for q in (x, np.full((12, x.shape[1], 3), 255, "u1"))]
    for k in range(0, len(rows), 8): Image.fromarray(np.concatenate(rows[k:k + 8])).save(f"{OUT}-{k // 8}.jpg", quality=80)
    open(OUT + ".key.tsv", "w").write("".join(f"{k}\t{p[0]}\t{p[1]}\t{'AB'[f]}\t{x.gap:.1f}\n" for k, ((x, p), f) in enumerate(zip(o, first)))); print(f"{n} nodes differ; {len(o)} places of {i} drawn", flush=True)
elif __name__ == "__main__":
    A, B, CT, OUT, N, SEED = sys.argv[1:7]; N = int(N); how = sys.argv[7] if len(sys.argv) > 7 else "all"; M, S, H, G = load(A, "xyz", "f4", (3,)), load(B, "xyz", "f4", (3,)), load(B, "hop"), load(A, "g"); P = np.array([[int(x) for x in p.split(",")] for p in how.split(";")]) if "," in how else lot(H, G, M, np.random.default_rng(int(SEED)), how == "bend")
    def one(p): pl = Place(M, S, H, CT, *p); return (draw(pl), p, pl.off[K, K], int(not pl.h[K, K] & 16)) if pl.ok else None
    o = []; tried = 0
    with ThreadPoolExecutor(int(os.environ.get("NT", 8))) as TP:
        while len(o) < N and tried < min(len(P), 40 * N): o += [x for x in TP.map(one, P[tried:tried + N]) if x]; tried += N
    o = o[:N]; rows = [q for x in o for q in (x[0], np.full((10, x[0].shape[1], 3), 255, "u1"))]
    for i in range(0, len(rows), 10): Image.fromarray(np.concatenate(rows[i:i + 10])).save(f"{OUT}-{i // 10}.jpg", quality=82)
    open(OUT + ".tsv", "w").write("".join(f"{i}\t{x[1][0]}\t{x[1][1]}\t{x[2]:.1f}\t{x[3]}\n" for i, x in enumerate(o))); print(len(o), "places of", tried, "drawn;", sum(x[3] for x in o), "closed", flush=True)
