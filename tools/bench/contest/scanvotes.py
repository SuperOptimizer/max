"""scanvotes.py J RAW OUT.npz SLAB..: turns between patches that lie straight over each other, by the papyrus between them alone (docs/unroll.md): votes for units.py VOTES=OUT.npz:FIRST, beside v3's links, which say one turn on where v3 has left a sheet out.
From each patch (over 60 faces) outwards along its normal to the nearest other one, .06 mm and more on, its middle within 6 cells of the ray and its normal within 30 degrees: grey over 45 times um between the two planes, in sheets (ONE: grey um of one, linkscan.py's). Within TOL (.25) of 1, 2 or 3, and no more than FARUM (160 um) a sheet apart (farther off the grey of the air adds up): a vote for as many turns, as heavy as the smaller of the two faces / 100. HALF=0 or 1: only from patches of every second block of 64 cells (the others judge: massjudge.py HALF). Which way the count grows outwards and what the cut behind the centre adds are read from v3's links"""
import sys, os, numpy as np
sys.path.insert(0, "max/tools/bench/p3"); AV, sys.argv = sys.argv, sys.argv[:1]; import joinslabs as J
from scipy.spatial import cKDTree
from concurrent.futures import ThreadPoolExecutor
D, RAW, OUT = AV[1:4]; ks = sorted(map(int, AV[4:])); UM = float(os.environ.get("UM", 9.362)); ONE = float(os.environ["ONE"]); TOL = float(os.environ.get("TOL", .25)); HALF = os.environ.get("HALF"); FARUM = float(os.environ.get("FARUM", 160)); ch = {}
def chunk(k):
    if k not in ch: f = f"{RAW}/{k[0]}_{k[1]}_{k[2]}"; ch[k] = np.fromfile(f, "u1").reshape(128, 128, 128) if os.path.exists(f) and os.path.getsize(f) else None
    return ch[k]
def scan(P):
    q = np.rint(P).astype("i4"); b = q >> 7; key = (b[:, 0].astype("i8") << 40) + (b[:, 1].astype("i8") << 20) + b[:, 2]; o = np.zeros(len(q), "u1"); s = np.argsort(key, kind="stable"); t = key[s]; i = np.r_[0, np.nonzero(np.diff(t))[0] + 1, len(t)] if len(t) else np.zeros(1, "i8")
    for u, v in zip(i[:-1], i[1:]):
        e = s[u:v]; c = chunk(tuple(int(x) for x in b[e[0]]))
        if c is not None: r = q[e] & 127; o[e] = c[r[:, 0], r[:, 1], r[:, 2]]
    return o
U = np.loadtxt("umb0.txt"); R = {n: [] for n in "abmws"}; at = 0
for k in ks:
    g = np.load(f"{D}/{k}.geo.npz"); C = g["c"].astype("f8"); V = g["v"].astype("f8"); fa = g["faces"].astype("f8"); V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-6); z = C[:, 0] * 2; Y = C[:, 1:] * 2 - np.c_[np.interp(z, U[:, 0], U[:, 1]), np.interp(z, U[:, 0], U[:, 2])]; V *= np.sign((V[:, 1:] * Y).sum(1))[:, None]
    n, _, E, S = J.graph(D, k); S = J.places(D, k, S); net = J.net(E, S); sen = J.sense(E, S); a, b = E["a"], E["b"]; q = np.nonzero((abs(net) == 1) & (a < len(C)) & (b < len(C)))[0]; h = ((C[b[q]] - C[a[q]]) * V[a[q]]).sum(1); q, h = q[abs(h) > 3], h[abs(h) > 3]; W = np.bincount((np.sign(h) * net[q] > 0).astype(int), E["w"][q].astype("f8"), 2); out = 1 if W[1] > W[0] else -1
    big = np.nonzero(fa > 40)[0]; T = cKDTree(C[big]); Q = np.nonzero(fa > 60)[0]
    if HALF is not None: Q = Q[(C[Q].astype(int) // 64).sum(1) % 2 == int(HALF)]
    Q = Q[np.lexsort((C[Q, 2] // 128, C[Q, 1] // 128, C[Q, 0] // 128))]; HM = 1200 / (2 * UM)
    def one(Q):
        best = np.full(len(Q), 1e9); to = np.zeros(len(Q), "i8")
        for t in np.arange(3, HM, 3.):   # the ray's points; the nearest patch outwards over all of them
            d, j = T.query(C[Q] + V[Q] * t, 5, distance_upper_bound=7); ok = np.isfinite(d); j = big[np.minimum(j, len(big) - 1)]; e = C[j] - C[Q][:, None]; h = (e * V[Q][:, None]).sum(2); lat = np.sqrt(np.maximum((e ** 2).sum(2) - h ** 2, 0)); ok &= (h >= 3) & (lat < 6) & ((V[j] * V[Q][:, None]).sum(2) > .866); h = np.where(ok, h, 1e9); i = h.argmin(1); m = h[np.arange(len(Q)), i]; g = m < best; best[g] = m[g]; to[g] = j[np.arange(len(Q)), i][g]
            if (best < t).mean() > .995: break
        g = best < 1e8; A, B = Q[g], to[g]; M = (C[A] + C[B]) / 2; na, nb = V[A], V[B]; m = na + nb; m /= np.linalg.norm(m, axis=1, keepdims=True); ta = ((C[A] - M) * na).sum(1) / np.maximum((m * na).sum(1), .3); tb = ((C[B] - M) * nb).sum(1) / np.maximum((m * nb).sum(1), .3); t = np.linspace(0, 1, 41)[None, :, None]; v = scan(((M + m * ta[:, None])[:, None] * (1 - t) + (M + m * tb[:, None])[:, None] * t).reshape(-1, 3)).reshape(-1, 41).astype("f4"); L = abs(tb - ta) * 2 * UM; return A, B, np.clip(v - 45, 0, None).mean(1) * L / ONE, L
    with ThreadPoolExecutor(int(os.environ.get("NP", 16))) as p: A, B, s, L = (np.concatenate(v) for v in zip(*p.map(one, [Q[i:i + 20000] for i in range(0, len(Q), 20000)])))
    m = np.rint(s).astype(int); g = (abs(s - m) <= TOL) & (m >= 1) & (m <= 3) & (L <= FARUM * m); X = np.zeros(int(g.sum()), [("a", "i4"), ("b", "i4")]); X["a"], X["b"] = A[g], B[g]; mk = out * m[g] + sen * J.over(X, S); R["a"].append(A[g] + at); R["b"].append(B[g] + at); R["m"].append(mk); R["w"].append(np.minimum(fa[A[g]], fa[B[g]]) / 100); R["s"].append(s[g]); at += n
    print(f"slab {k}: from {len(Q)} patches {len(A)} have one outwards; papyrus between, sheets, 10 25 50 75 90 %: {np.percentile(s, [10, 25, 50, 75, 90]).round(2).tolist()}; votes {g.sum()}: one turn {np.mean(m[g] == 1):.3f}, two {np.mean(m[g] == 2):.3f}, three {np.mean(m[g] == 3):.3f}; count grows outwards {out:+d} (by {W.max() / W.sum():.3f} of the links), over the cut {sen:+d}", flush=True)
a, b, m, w, s = (np.concatenate(R[n]) for n in "abmws"); N = len(a); np.savez(OUT, a=a.astype("i4"), b=b.astype("i4"), m=m.astype("i4"), odds=w.astype("f4"), sheets=s.astype("f4"), b3=np.full((N, 3), -1, "i4"), m3=np.zeros((N, 3), "i4"), la=np.zeros((N, 3), "f4"), s=np.zeros((N, 3), "f4"), T=np.zeros(N, "f4"), ax=np.zeros(N, "i1"), u=np.zeros(N, "i4"), v=np.zeros(N, "i4")); print(f"{N} votes, weight {w.sum():.0f}")
