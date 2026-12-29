"""flatweb.py DIR LINES.npz F3.npz F3V.npz PUB UMB MAP.json C0 [UP.npz]: do level and upright fibres make a net (docs/fibre.md, 13, the net of both)? Level: the flat net's joined lines, or the 3D net's (F3) cut where they leave the strip (-4.5 .. 4.5 voxels); upright: the 3D net's (F3V) at -1 .. 10 voxels over the strip, or a flat reading of the back (UP). Two lines are tied where they cross and the grey between them does not fall half way to air. Told: how much ground hangs together, crossings between two published numbers, and how pure the pieces are (one number after the angle is taken off)"""
import sys; from flatjudge import *; from flatdraw import Pieces
from flatjump import turns
from flatlinks import firm
def cutlines(G, F, lo, hi, c0):   # a 3D net's lines where they lie on the strip: X, r, c, height, piece
    z = np.load(F); P, o = z["P"], z["off"]; X = []
    for a, b in zip(o, o[1:]):
        p = P[a:b].astype("f8"); l = arc(p)
        if l[-1] >= .39: X.append(even((l, p), .075))
    id = np.repeat(np.arange(len(X)), [len(x) for x in X]); X = np.concatenate(X); r, c, n = G.lay(X); k = (n > lo) & (n < hi) & (c >= c0); X, r, c, n, id, at = X[k], r[k], c[k], n[k], id[k], np.flatnonzero(k); new = np.r_[True, (np.diff(id) != 0) | (np.diff(at) != 1) | (abs(np.diff(r)) > 6) | (abs(np.diff(c)) > 6)]; p = np.cumsum(new) - 1; m = np.bincount(p) >= 6; k = m[p]; _, p = np.unique(p[k], return_inverse=True); return X[k], r[k], c[k], n[k], p
if __name__ == "__main__":
    D, F2, F3, FV, PUB, UMB, MP, c0 = sys.argv[1:9]; c0 = int(c0); UP = sys.argv[9] if len(sys.argv) > 9 else None; G = Ground(D, UMB); M = json.load(open(MP)); M = np.array(M["PHerc0139"]["20250728140407"]["20261223220525"]); P = Pub(PUB, G, M)
    a0 = G.ang(G.X); a0 = np.unwrap(a0 * 2 * np.pi, axis=1) / (2 * np.pi); m0 = np.median(a0, 1); a0 = a0 + np.rint(np.unwrap(m0 * 2 * np.pi) / (2 * np.pi) - m0)[:, None]; q = P.say(G.X.reshape(-1, 3).astype("f8"), G, -1).reshape(a0.shape); N = np.rint(q - a0); print("the strip's cells with a published number", np.isfinite(N[:, c0:]).mean().round(2), "off a whole number by", np.nanmean(abs(q - a0 - N)).round(4))
    rc, no, Z = flat(G, F2, c0, True); L = {}; f = Lines(G, [G.lift(v[:, 0], v[:, 1]) for v in rc], np.concatenate(rc)); L["the flat net's level lines, joined"] = (f.X, np.clip(np.rint(f.rc[:, 0]).astype(int), 0, G.h - 1), f.rc[:, 1].astype(int), np.zeros(len(f.X)), f.id); L["the 3D net's level lines, cut"] = cutlines(G, F3, -4.5, 4.5, c0); V = {"the 3D net's upright lines": cutlines(G, FV, -1, 10, c0)}
    if UP: rc, no, Z = flat(G, UP, c0, True); f = Lines(G, [G.lift(v[:, 0], v[:, 1]) for v in rc], np.concatenate(rc)); d = np.load(D + "/vdepth.npy"); r, c = np.clip(np.rint(f.rc[:, 0]).astype(int), 0, G.h - 1), f.rc[:, 1].astype(int); V["the flat net's upright lines, joined"] = (f.X, r, c, d[r, c], f.id)
    for tl, (X1, r1, c1, n1, p1) in L.items():
        for tv, (X2, r2, c2, n2, p2) in V.items():
            m1 = p1.max() + 1; at = r1 * G.w + c1; o = np.argsort(at, kind="stable"); sat = at[o]; hit = []
            for dr in (-1, 0, 1):   # a level line's neighbours above and below, so that no crossing slips through
                y = (r2 + dr) * G.w + c2; a, b = np.searchsorted(sat, y), np.searchsorted(sat, y, "right"); k = b > a; hit.append(np.stack([o[a[k]], np.flatnonzero(k)], 1))
            H = np.concatenate(hit); key = p1[H[:, 0]].astype("i8") * (p2.max() + 1) + p2[H[:, 1]]; _, i = np.unique(key, return_index=True); H = H[i]; a, b = H.T; S = np.zeros((7, len(a)), "f4"); BX = G.X[r1[a], c1[a]].astype("f8"); nn = G.N[r1[a], c1[a]]; od = np.argsort(c1[a], kind="stable")
            for w in np.array_split(od, max(1, G.w // 512)):   # (the scan's pieces, 512 columns at a time)
                Q = Pieces(D + "/ct", np.concatenate([BX[w] + nn[w] * e for e in (-4, 2, 8)]))
                for j, t in enumerate(np.linspace(0, 1, 7)): S[j, w] = Q.at(BX[w] + nn[w] * (n1[a[w]] + (n2[b[w]] - n1[a[w]]) * t)[:, None])
            half = (112 + 43) / 2; ok = ((S[1:] + S[:-1]) / 2).min(0) > half; g1, g2 = firm(N[r1, c1], p1)[a], firm(N[r2, c2], p2)[b]; j = np.isfinite(g1) & np.isfinite(g2); par = list(range(m1 + p2.max() + 1))
            def root(i):
                while par[i] != i: par[i] = par[par[i]]; i = par[i]
                return i
            for u, v in zip(p1[a][ok].tolist(), (m1 + p2[b][ok]).tolist()): par[root(u)] = root(v)
            R = np.array([root(i) for i in range(len(par))]); cell = np.concatenate([(r1 // 8) * 4096 + c1 // 8, (r2 // 8) * 4096 + c2 // 8]); comp = np.concatenate([R[p1], R[m1 + p2]]); num = np.concatenate([N[r1, c1], N[r2, c2]]); cc = np.concatenate([c1, c2]); uc = np.unique(np.stack([comp, cell], 1), axis=0); sz = np.bincount(uc[:, 0]); top = np.argsort(-sz)[:5]; allc = len(np.unique(cell)); area = .06 * .06
            print(f"{tl} with {tv}: {len(H)} crossings, {ok.mean():.2f} of them on papyrus between; tied across two published numbers {np.mean(g1[ok & j] != g2[ok & j]):.4f} of {(ok & j).sum()}\n   ground lines pass {allc * area:.0f} cm2 of {(G.w - c0) * G.h * 5.6e-5:.0f}; largest pieces {[round(float(sz[t] * area), 1) for t in top]} cm2, the first {sz[top[0]] / allc:.2f} of it")
            for t in top[:3]: k = (comp == t) & np.isfinite(num); v, n = np.unique(num[k], return_counts=True); e = cc[comp == t]; print(f"      columns {e.min()} to {e.max()}, published numbers {dict(zip(v.astype(int).tolist(), (n / n.sum()).round(2).tolist()))}")
