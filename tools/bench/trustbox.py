"""trustbox.py measure BOX...: what sets the hardening (docs/wsm.md, "The fine-tuning trial"): sheet spacing, contrast and sharpness of trusted and doubtful papyrus, and the scan's grain (its spread and its width) in air
trustbox.py pack OUT N_VAL SEED BOX...: the boxes for `wsmtrain train --trust`: OUT/cN.trb and OUT/trust.txt. A window to a cube of 128 voxels whose papyrus is over .8 trusted, its middle moved inside the box; N_VAL of them, drawn, to check on"""
import sys, os, struct, numpy as np
from scipy import ndimage as nd
sys.path.insert(0, "max/tools/bench"); from votemark import Mark, Box
Z = np.load("data/conf/votemark.npz"); FORM, CUT = str(Z["form"]), float(Z["cut"]); AIR = 70; SQMAX = .5   # (grey under it, over a cell of 8 x 4 x 4 or 2^3 smoothed: air; air is about 45, papyrus about 110)
def trust(D):
    m = Mark(D); f = m.f[FORM]; f = np.where(np.isfinite(f), f, 9); return (m.lab >= 0) & (f[np.maximum(m.lab, 0)] <= CUT), m.lab >= 0
def load(D): x = Box(D); ct = np.fromfile(D + "/ct.u8", np.uint8).reshape(x.n); t, has = trust(D); return x, ct, t, has
def ax(n, w): a = np.einsum("ik,jk,k->ij", n, n, w); return np.linalg.eigh(a)[1][:, -1]
md = sys.argv[1]
if md == "measure":
    P = {True: [], False: []}; G = []
    for D in sys.argv[2:]:
        x, ct, t, has = load(D); g = lambda k: np.fromfile(f"{D}/fit-{k}.u8", np.uint8).reshape(x.n // 2)[2::4, 1::2, 1::2].astype("f4"); t1, t2, t3, t4, t5 = (g(k) / 255 for k in ("t1", "t2", "t3", "t4", "t5")); sp = g("sp"); nv = x.nv
        q = nv[0] ** 2 * (1 - t1 - t2).clip(0, 1) + nv[1] ** 2 * t1 + nv[2] ** 2 * t2 + 2 * (nv[0] * nv[1] * (t3 - .5) + nv[0] * nv[2] * (t4 - .5) + nv[1] * nv[2] * (t5 - .5)); den = np.where(sp > 0, 4 / np.maximum(sp, 1) * np.sqrt(q.clip(0, 1)), 0).clip(1 / 30, 1 / 5)
        c = ct.astype("f4"); s1 = nd.gaussian_filter(c, 1); m = nd.uniform_filter(s1, 17)[4::8, 2::4, 2::4]; con = np.sqrt(np.maximum(nd.uniform_filter(s1 * s1, 17)[4::8, 2::4, 2::4] - m * m, 0)); gr = sum(np.gradient(s1, axis=a) ** 2 for a in range(3)); shp = np.sqrt(nd.uniform_filter(gr, 17)[4::8, 2::4, 2::4]) / np.maximum(con, 1); lt = nd.uniform_filter(s1, 9)[4::8, 2::4, 2::4] > AIR
        T = t[2::4, 1::2, 1::2]; ok = lt & (x.pl > 127)
        for v in (True, False): g_ = ok & (T == v); P[v].append(np.stack([1 / den[g_], con[g_], shp[g_]]))
        big = nd.minimum_filter(nd.uniform_filter(s1, 9) < 58, 21); r = c - nd.gaussian_filter(c, 4); a = r[big]; l = [np.mean(r[tuple(slice(0, -k) if q == d else slice(None) for q in range(3))][big[tuple(slice(0, -k) if q == d else slice(None) for q in range(3))]] * r[tuple(slice(k, None) if q == d else slice(None) for q in range(3))][big[tuple(slice(0, -k) if q == d else slice(None) for q in range(3))]]) / a.var() for d in range(3) for k in (1, 2)]; G.append((a.std(), *l)); print(D, "deep air", big.mean().round(4), "grain", a.std().round(2), "met again 1 and 2 voxels on, z y x", np.round(l, 2), "trusted of the light, plain cells", T[ok].mean().round(3), flush=True)
    A, B = (np.concatenate(P[v], 1) for v in (True, False)); q = [10, 25, 50, 75, 90]
    for i, nm in enumerate(("spacing, voxels", "contrast, grey (17^3)", "slope over contrast")): u, v = np.percentile(A[i], q), np.percentile(B[i], q); print(f"{nm}: trusted 10 25 50 75 90 % {np.round(u, 3)}, doubtful {np.round(v, 3)}; trusted over doubtful, quantile by quantile {np.round(u / v, 2)}; trusted middle over doubtful's 10 % {u[2] / v[0]:.2f}")
else:
    OUT, nv, seed = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); os.makedirs(OUT, exist_ok=True); W, L = [], []
    for i, D in enumerate([a for a in sys.argv[5:] if a != "--abs"]):
        x, ct, t, has = load(D); F = np.load(D + "/f-g4.npz"); S = F["num"].astype("f4") + F["phi"].astype("f4") / 254; ok = F["num"] > -32768; S -= np.median(S[ok]); big = ok & (abs(S) > 127); ok &= ~big; w = np.where(ok, np.rint(S * 256), -32768).astype("<i2"); p = f"{OUT}/{os.path.basename(D)}.trb"; n = x.n
        with open(p, "wb") as f: f.write(struct.pack("<8s8q", b"maxtrb1", n[0], n[1], n[2], *[0] * 5)); f.write(ct.tobytes()); f.write(w.tobytes()); f.write((t & ok).astype(np.uint8).tobytes())
        light = nd.uniform_filter(ct[::2, ::2, ::2].astype("f4"), 3) > AIR; sh = 0
        for a in range(0, n[0], 128):
            for b in range(0, n[1], 128):
                for c in range(0, n[2], 128):
                    s = tuple(slice(v // 2, v // 2 + 64) for v in (a, b, c)); li = light[s]
                    if li.mean() < .3: continue
                    if (t[s] & li).sum() / li.sum() <= .8: continue
                    e = tuple(slice(v // k, (v + 128) // k) for v, k in zip((a, b, c), (8, 4, 4))); N = ax(x.nv[(slice(None),) + e].reshape(3, -1), x.pl[e].ravel() / 255.); h = 95.5 * (1 + SQMAX * abs(N) * abs(N).sum()) + 2; m = np.clip(np.array([a, b, c]) + 63.5, h, n - 1 - h)   # (room for the squeeze)
                    if any(w[0] == i and np.linalg.norm(m - w[1:4]) < 64 for w in W): continue
                    W.append((i, *m, *N)); sh += 1
        L.append(f"box {os.path.abspath(p) if '--abs' in sys.argv else os.path.basename(p)}"); print(D, "cubes taken", sh, "turns over 127", big.mean().round(5), "cells trusted", t.mean().round(3), flush=True)
    r = np.random.default_rng(seed).permutation(len(W)); open(OUT + "/trust.txt", "w").write("\n".join(L + [("val " if k < nv else "win ") + "%d %.1f %.1f %.1f %.4f %.4f %.4f" % W[j] for k, j in enumerate(r)]) + "\n"); print(len(W) - nv, "windows to train on,", nv, "to check on")
