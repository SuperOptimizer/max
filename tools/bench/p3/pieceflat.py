"""pieceflat.py flat HOME O OUT N | cut HOME O OUT ZCELL: pieces of joinslabs.py (O-pieces.npz) for pictures.
flat: the N largest trusted pieces, each meshed (faces between cells where the phase goes through 0, its vertices gathered on a grid of 3 cells), laid flat (least squares conformal, then as rigid as possible), and drawn: OUT-pI.npz: xyz (the scan's voxels z y x of each pixel of 2 voxels, nan outside), nrm; prints area, stretch, and the share of pixels hit from places over 6 voxels apart.
cut: the plane ZCELL (cells of 2 voxels, of the lowest slab) as pieces: OUT-cut.npz: piece, area of each, origin y x.  Run from the machine's root (slabs.txt)"""
import sys, os, time, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.argv, av = sys.argv[:1], sys.argv
import joinslabs as J
from scipy.sparse import csr_matrix, coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
def corner(z0):   # faces of the wanted pieces between planes z0 .. z0 + 15 and the next: midpoint, axis, piece, both cells' phases
    out = []; zs = range(z0, min(z0 + 17, HI + 1, J.NZ)); L = [J.ids(S, z) for z in zs]; W = [np.where(l >= 0, WANT[np.maximum(l, 0) + OFF], -1) for l, _ in L]; K = [np.where(l >= 0, NUM[np.maximum(l, 0) + OFF], 0) for l, _ in L]
    for i in range(min(16, len(L))):
        if zs[i] >= HI: break
        for a in range(3):
            if a == 0:
                if i + 1 >= len(L): continue
                w0, w1, p0, p1, c0 = W[i], W[i + 1], L[i][1], L[i + 1][1], K[i]
            else: k = (slice(None),) * (a - 1); w0, w1, p0, p1 = (X[k + (q,)] for X in (W[i], L[i][1]) for q in (slice(0, -1), slice(1, None))); c0 = K[i][k + (slice(0, -1),)]
            x = (w0 >= 0) & (w0 == w1) & ((p0 < 0) != (p1 < 0)) & (abs(p0 - p1) < 127); y, q = np.nonzero(x); f = p0[x] / (p0[x] - p1[x] + 1e-9); P = np.stack([np.full(len(y), zs[i]), y, q], 1).astype("f4"); P[:, a] += np.clip(f, 0, 1); out.append(np.c_[P, np.full(len(y), a), w0[x], np.sign(p1[x] - p0[x]), c0[x]])
    return np.concatenate(out).astype("f4") if out else np.zeros((0, 7), "f4")
def flat(P, A, sg, cn, up, G=3.):   # faces' midpoints (cells), axes -> vertices, triangles
    q = np.floor(P / G).astype("i8"); q -= q.min(0) - 1; m = q.max(0) + 2; key = (q[:, 0] * m[1] + q[:, 1]) * m[2] + q[:, 2]; u, i = np.unique(key, return_inverse=True); n = len(u); c = np.bincount(i); V = np.stack([np.bincount(i, P[:, k]) / c for k in range(3)], 1); N = np.stack([np.bincount(i, (A == k) * sg) for k in range(3)], 1); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
    j = np.unique(i, return_index=True)[1]; cn, up = cn[j], up[j]; at = np.stack([u // m[2] // m[1], u // m[2] % m[1], u % m[2]], 1); T = []
    ax = abs(N).argmax(1)
    for k in range(3):   # neighbours along the two axes the sheet runs in: a square of four clusters, each the nearest in height along the third
        a, b = [v for v in range(3) if v != k]
        def step(d):
            best = np.full(n, -1); far = np.full(n, 2.5)
            for h in (0, -1, 1): t = at + d; t[:, k] += h; kk = (t[:, 0] * m[1] + t[:, 1]) * m[2] + t[:, 2]; j = np.minimum(np.searchsorted(u, kk), n - 1); ok = u[j] == kk; ok &= ((N[j] * N).sum(1) > .2) & ((cn[j] == cn) | ((up[j] >= 0) & (up >= 0) & (cn[j] + up[j] == cn + up))); e = np.where(ok, abs(((V[j] - V) * N).sum(1)), 9.); g = e < far; best[g], far[g] = j[g], e[g]
            return best
        da, db = np.zeros(3, "i8"), np.zeros(3, "i8"); da[a] = 1; db[b] = 1; x, y = step(da), step(db); z = np.where(x >= 0, y[np.maximum(x, 0)], -1); g = (ax == k) & (x >= 0) & (y >= 0) & (z >= 0); o = np.nonzero(g)[0]; T += [np.stack([o, x[o], z[o]], 1), np.stack([o, z[o], y[o]], 1)]
    T = np.concatenate(T); T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])]; T = T[np.unique(np.sort(T, 1), axis=0, return_index=True)[1]]; X = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); f = (X * N[T].sum(1)).sum(1) < 0; T[f] = T[f][:, ::-1]; ar = np.linalg.norm(X, axis=1) / 2; T = T[ar > .05]
    e = np.r_[T[:, :2], T[:, 1:], T[:, [2, 0]]]; _, l = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)), False); big = np.bincount(l[T[:, 0]]).argmax(); T = T[l[T[:, 0]] == big]; w = np.unique(T); r = np.full(n, -1); r[w] = np.arange(len(w)); return V[w], N[w], r[T]
def frame(V, T):   # each triangle's own axes, area, and the slopes of its three corners' functions in them
    a, b, c = (V[T[:, k]] for k in range(3)); x = b - a; lx = np.linalg.norm(x, axis=1) + 1e-12; ex = x / lx[:, None]; w = c - a; cx = (w * ex).sum(1); v = w - cx[:, None] * ex; h = np.linalg.norm(v, axis=1) + 1e-12; Q = np.stack([np.stack([0 * lx, 0 * lx], 1), np.stack([lx, 0 * lx], 1), np.stack([cx, h], 1)], 1); ar = lx * h / 2; g = np.zeros((len(T), 3, 2))
    for k in range(3): p, q = Q[:, (k + 1) % 3], Q[:, (k + 2) % 3]; g[:, k, 0], g[:, k, 1] = (p[:, 1] - q[:, 1]) / (2 * ar), (q[:, 0] - p[:, 0]) / (2 * ar)
    return ar, g, np.stack([ex, v / h[:, None]], 1)
def grads(n, T, ar, g): r = np.repeat(np.arange(len(T)), 3); s = np.sqrt(ar)[:, None]; return [csr_matrix(((g[:, :, d] * s).ravel(), (r, T.ravel())), (len(T), n)) for d in (0, 1)]
slope = lambda U, T, g: np.stack([np.einsum("mk,mkd->md", U[T][:, :, d], g) for d in (0, 1)], 1)
def rigid(U, T, ar, g, solve, rounds):   # each triangle turned as it lies, then the points that fit all turns best
    n = len(U)
    for _ in range(rounds): X, _, Y = np.linalg.svd(slope(U, T, g)); X[:, :, 1] *= np.sign(np.linalg.det(X @ Y))[:, None]; R = (X @ Y) * ar[:, None, None]; U = solve(np.stack([np.bincount(T.ravel(), np.einsum("md,mkd->mk", R[:, q], g).ravel(), n) for q in range(2)], 1), U)
    return U
def coarse(V, T, G):   # points gathered by cubes of G, only those that hang together inside one: two turns in a cube stay two
    q = np.floor(V / G).astype("i8"); q -= q.min(0); m = q.max(0) + 1; key = (q[:, 0] * m[1] + q[:, 1]) * m[2] + q[:, 2]; e = np.r_[T[:, :2], T[:, 1:], T[:, [2, 0]]]; e = e[key[e[:, 0]] == key[e[:, 1]]]; n = len(V); k, l = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)), False); c = np.bincount(l); W = np.stack([np.bincount(l, V[:, d]) / c for d in range(3)], 1); S_ = l[T]; S_ = S_[(S_[:, 0] != S_[:, 1]) & (S_[:, 1] != S_[:, 2]) & (S_[:, 0] != S_[:, 2])]; return W, S_[np.unique(np.sort(S_, 1), axis=0, return_index=True)[1]], l
def steps(T, ar, g, n, its):   # a few conjugate steps from where the points lie: matrix and slopes of the mesh
    Gx, Gy = grads(n, T, ar, g); L = (Gx.T @ Gx + Gy.T @ Gy).tocsr(); L.setdiag(L.diagonal() + 1e-7); d = 1 / L.diagonal()
    def f(B, U):
        out = U.copy()
        for q in range(2):
            x = U[:, q].copy(); r = B[:, q] + 1e-7 * x - L @ x; y = d * r; p = y; rz = r @ y
            for _ in range(its): Lp = L @ p; a = rz / (p @ Lp + 1e-30); x += a * p; r = r - a * Lp; y = d * r; r2 = r @ y; p = y + r2 / (rz + 1e-30) * p; rz = r2
            out[:, q] = x
        return out
    return f
def lay(V, T):   # coarse mesh: ways along the sheet from 60 points spread over it, laid in the plane by them (landmark scaling), then as rigid as possible; then the fine mesh the same from there
    W, S_, l = coarse(V, T, 10.); ar = frame(W, S_)[0]; S_ = S_[ar > .01]; e = np.r_[S_[:, :2], S_[:, 1:], S_[:, [2, 0]]]; nw = len(W); _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (nw, nw)), False); m = np.bincount(lab[S_[:, 0]]).argmax(); S_ = S_[lab[S_[:, 0]] == m]; used = np.unique(S_); r = np.full(nw, -1); r[used] = np.arange(len(used)); S_ = r[S_]; X = W[used]; n = len(X); e = np.unique(np.sort(np.r_[S_[:, :2], S_[:, 1:], S_[:, [2, 0]]], 1), axis=0); K = csr_matrix((np.linalg.norm(X[e[:, 0]] - X[e[:, 1]], axis=1) + 1e-6, (e[:, 0], e[:, 1])), (n, n)); P = [0]; D = []
    for _ in range(60): D.append(dijkstra(K, False, P[-1])); P.append(int(np.min(D, 0).argmax()))
    D = np.array(D) ** 2; P = P[:60]; Q = D[:, P]; J_ = np.eye(60) - 1 / 60; w, v = np.linalg.eigh(-J_ @ Q @ J_ / 2); v, w = v[:, -2:], w[-2:]; U = (-(D - Q.mean(1)[:, None]).T @ v / 2) / np.sqrt(w); ar, g, fr3 = frame(X, S_); flip = np.linalg.det(slope(U, S_, g)); U[:, 1] *= np.sign((flip * ar).sum()); U = rigid(U, S_, ar, g, steps(S_, ar, g, n, 60), 80); print(f"  coarse: {n} points, laid the wrong way round {(ar * (np.linalg.det(slope(U, S_, g)) < 0)).sum() / ar.sum():.4f}", flush=True)
    D = np.einsum("mij,mjk->mik", slope(U, S_, g), fr3) * ar[:, None, None]; w = np.bincount(S_.ravel(), np.repeat(ar, 3), n); D = np.stack([np.bincount(S_.ravel(), np.repeat(D[:, a, b], 3), n) / np.maximum(w, 1e-9) for a in range(2) for b in range(3)], 1).reshape(n, 2, 3)
    c = r[l]; T = T[(c >= 0)[T].all(1)]; T = T[frame(V, T)[0] > .02]; o = np.unique(T); z = np.full(len(V), -1); z[o] = np.arange(len(o)); T = z[T]; Vf = V[o]; c = c[o]; Uf = U[c] + np.einsum("nij,nj->ni", D[c], Vf - X[c]); ar, g, _ = frame(Vf, T); Uf = rigid(Uf, T, ar, g, steps(T, ar, g, len(Vf), 25), 6); return o, T, Uf, ar, np.linalg.svd(slope(Uf, T, g))[1], n
def draw(V, N, T, U, out):   # points in each triangle, thrown on pixels of one cell
    U = U - U.min(0) + 2; h, w = np.ceil(U.max(0)).astype(int) + 2; k = 10; b = np.array([(i + .33, j + .33) for i in range(k) for j in range(k - i)]) / k; b = np.c_[b, 1 - b.sum(1)]; s = np.zeros((7, h * w))
    for f in np.array_split(T, max(1, len(T) // 200000)): q = np.einsum("bk,mkd->mbd", b, U[f]).reshape(-1, 2).astype(int); i = q[:, 0] * w + q[:, 1]; X = np.einsum("bk,mkd->mbd", b, np.c_[V, N][f]).reshape(-1, 6); s[0] += np.bincount(i, None, h * w); s[1:] += np.stack([np.bincount(i, X[:, d], h * w) for d in range(6)])
    o = s[0] > 0; m = np.full((6, h * w), np.nan); m[:, o] = s[1:, o] / s[0, o]; v = np.zeros(h * w)
    for f in np.array_split(T, max(1, len(T) // 200000)): q = np.einsum("bk,mkd->mbd", b, U[f]).reshape(-1, 2).astype(int); i = q[:, 0] * w + q[:, 1]; X = np.einsum("bk,mkd->mbd", b, V[f]).reshape(-1, 3); np.maximum.at(v, i, np.linalg.norm(X - m[:3, i].T, axis=1))
    np.savez_compressed(out, xyz=(m[:3].T.reshape(h, w, 3) * 2 + 1).astype("f4"), nrm=m[3:].T.reshape(h, w, 3).astype("f4")); return o.sum(), (v[o] > 3).mean(), (h, w)
if __name__ == "__main__":
    H, O, OUT, X = av[2], av[3], av[4], int(av[5]); Z = np.load(O + "-pieces.npz"); ks = [int(k) for k in Z["slabs"]]; NUM = Z["num"]; UM = np.loadtxt("umb0.txt"); at = Z["at"]; z00 = J.T[ks[0]][0]
    if av[1] == "cut":
        i = min(X // J.SP, len(ks) - 1); S = J.load(H, ks[i]); l = J.ids(S, X - i * J.SP)[0]; np.savez_compressed(OUT + "-cut.npz", piece=np.where(l >= 0, Z["piece"][np.maximum(l, 0) + at[i]], -2).astype("i4"), area=Z["area"], o=np.array(S["o"]) * 2, z=z00 + 2 * X); raise SystemExit
    ar = Z["area"]; top = np.argsort(-ar)[:X]; r = np.full(len(ar), -1, "i4"); r[top] = np.arange(X); WANT = np.where(Z["piece"] >= 0, r[np.maximum(Z["piece"], 0)], -1).astype("i4"); R = []
    for i, k in enumerate(ks):
        S = J.load(H, k); OFF = at[i]; LO, HI = 0 if i == 0 else 32, J.NZ - 1 if i == len(ks) - 1 else J.NZ - 32
        with Pool(24) as q: f = np.concatenate(q.map(corner, range(LO, HI, 16)))
        f[:, :3] += np.array([J.T[k][0] / 2, S["o"][0], S["o"][1]]); R.append(f)
    R = np.concatenate(R)
    for t in range(X):
        f = R[R[:, 4] == t]; t0 = time.time(); P = f[:, :3].astype("f8"); cy, cx = (np.interp(2 * P[:, 0] + 1, UM[:, 0], UM[:, d]) for d in (1, 2)); V, N, T = flat(P, f[:, 3].astype(int), f[:, 5], f[:, 6].astype(int), np.where(2 * P[:, 2] + 1 < cx, (2 * P[:, 1] + 1 < cy).astype(int), -1)); print(f"mesh of {len(V)} points, {len(T)} triangles, {time.time() - t0:.0f} s", flush=True); o, T, U, a, sv, nc = lay(V, T); V, N = V[o], N[o]; print(f"laid flat over {nc} points, {time.time() - t0:.0f} s", flush=True); n, two, sh = draw(V, N, T, U, f"{OUT}-p{t}.npz"); w = lambda q: np.sort(sv[:, 0] * 1)[int(q * len(sv))]; print(f"piece {t}: {ar[top[t]]:.2f} cm2 of patches, mesh {len(V)} points {a.sum() * J.C ** 2:.2f} cm2, picture {n * J.C ** 2:.2f} cm2 of {sh}; longest stretch median {w(.5):.3f} 95 % {w(.95):.3f}, shortest 5 % {np.sort(sv[:, 1])[len(sv) // 20]:.3f}; two places on a pixel {two:.4f}; height {np.ptp(V[:, 0]) * J.C * 10:.1f} mm", flush=True)
