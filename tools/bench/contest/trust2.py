"""trust2.py DIR BASE ARM ...: the trusted share (form L, cut 0) and the faults a cm where trusted of several fields in DIR/k0..k7, each by its own links, at the same drawn places; differences paired, blocks of 128 voxels drawn 400 times"""
import sys, numpy as np
sys.path.insert(0, "max/tools/bench"); from votemark import Box, Mark, faults, key, q9
np.seterr(all="ignore"); T, A = sys.argv[1], sys.argv[2:]; H = {a: [] for a in A}
for i in range(8):
    D = f"{T}/k{i}"; x = Box(D); C = x.places(40000, np.random.default_rng(100 + i)); kc = 1000 * i + key(C)
    for a in A: m = Mark(D, a); F = faults(D, a); P = F["at"].T; S = F["start"].T; H[a].append((kc, q9(m.mark(C, x.nrm(C), "L")) <= 0, 1000 * i + key(P), q9(m.mark(P, x.nrm(P), "L")) <= 0, 1000 * i + key(S if S.shape[0] == 3 else S.T), F["run"] / 10))
U = np.unique(np.concatenate([np.r_[h[0], h[2], h[4]] for a in A for h in H[a]])); n = len(U); b = lambda k, w: np.bincount(np.searchsorted(U, k), w * 1., n)
V = {a: [sum(b(h[j], w(h)) for h in H[a]) for j, w in ((0, lambda h: np.ones(len(h[0]))), (0, lambda h: h[1]), (2, lambda h: np.ones(len(h[2]))), (2, lambda h: h[3]), (4, lambda h: h[5]))] for a in A}; G = np.random.default_rng(3).integers(0, n, (400, n))
v = lambda s: (lambda a, t, f, ft, L: np.array([t / a, f / L, ft / t * a / L]))(*s); R = {a: (v([q.sum() for q in V[a]]), np.array([v([q[g].sum() for q in V[a]]) for g in G])) for a in A}
for a in A: d = R[a][0] - R[A[0]][0]; e = (R[a][1] - R[A[0]][1]).std(0); print(f"  {a}: " + " | ".join(f"{q} {R[a][0][j]:.3f} ({d[j]:+.3f} +- {e[j]:.3f})" for j, q in enumerate(("trusted", "faults a cm", "faults a cm where trusted"))), flush=True)
