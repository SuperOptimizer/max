"""measure.py SEGDIR [--zmin A --zmax B] [--ctdir DIR] [--ct UW SCAN.zarr/0 MASK] [--json OUT]: the measures of docs/unroll.md for one set of sheets (sNNN/x.tif y.tif z.tif filled.png),
points of z in [A, B) only. Without --ctdir no `step`, without --ct no `covered`."""
import argparse, glob, json, os, subprocess, sys, numpy as np
from PIL import Image
from scipy import ndimage as N
Image.MAX_IMAGE_PIXELS = None
VOX = 8.139e-4   # cm
def load(d, a, b):
    out = []
    for p in sorted(glob.glob(d + "/s[0-9]*/")):
        X, Y, Z = (np.asarray(Image.open(p + c + ".tif"), np.float32) for c in "xyz"); f = np.asarray(Image.open(p + "filled.png")) if os.path.exists(p + "filled.png") else np.full(X.shape, 90, np.uint8)
        v = (X > 0) & (Z >= a) & (Z < b)
        if v.sum() > 100: out.append((os.path.basename(p.rstrip("/\\")), X, Y, Z, v, f))
    return out
def quads(X, Y, Z, v):
    P = np.stack([X, Y, Z], -1); a, b, c = P[:-1, :-1], P[:-1, 1:], P[1:, :-1]; q = v[:-1, :-1] & v[:-1, 1:] & v[1:, :-1] & v[1:, 1:]
    return np.where(q, np.linalg.norm(np.cross(b - a, c - a), axis=-1), 0) * VOX ** 2
def disc(r): y, x = np.mgrid[-r:r + 1, -r:r + 1]; return y * y + x * x <= r * r
def opened(m, r):   # by distances: fast at any radius
    p = np.pad(m, r + 2); e = N.distance_transform_edt(p) > r; return (N.distance_transform_edt(~e) <= r)[r + 2:-r - 2, r + 2:-r - 2] & m
def shape(S, real):
    A, O, B = [], 0., 0.
    for _, X, Y, Z, v, f in S:
        m = v & (f == 90) if real else v; q = quads(X, Y, Z, m); a = q.sum(); A.append(a); o = opened(m, 37)[:-1, :-1]; O += (q * o).sum()   # 37 points of 5 voxels: 1.5 mm
        p = np.pad(m, 1); B += ((p[1:] != p[:-1]).sum() + (p[:, 1:] != p[:, :-1]).sum()) * np.pi / 4 * 5 * VOX
    A = np.sort(np.array(A))[::-1]; T = A.sum(); return dict(sheets=len(A), area=round(T, 1), top10=round(A[:10].sum(), 1), A50=round(float(A[np.searchsorted(np.cumsum(A), T / 2)]), 2), open3=round(O / T, 3), border_per_cm=round(B / T, 2))
def columns(S):
    C = [np.concatenate(k) for k in zip(*[(np.full(v.sum(), i, np.int32), Z[v], Y[v], X[v], *[g.astype(np.int32) for g in np.nonzero(v)]) for i, (_, X, Y, Z, v, f) in enumerate(S)])]
    return C
def twice(C):
    s, z, y, x, gi, gj = C; c = np.rint(z / 4).astype(np.int64) * 65536 + np.rint(x / 4).astype(np.int64); o = np.lexsort((y, c)); bad = np.zeros(len(s), bool)
    for k in (1, 2, 3, 4):
        a, b = o[:-k], o[k:]; h = (c[a] == c[b]) & (y[b] - y[a] < 6) & ((s[a] != s[b]) | (np.abs(gi[a] - gi[b]) + np.abs(gj[a] - gj[b]) > 12)); bad[a[h]] = True; bad[b[h]] = True
    return float(bad.mean()), np.bincount(s[bad], minlength=s.max() + 1)
def order(C, n):
    s, z, y, x, *_ = C; iz = (z / 8).astype(int); ix = (x / 8).astype(int); H = np.full((n, (iz.max() + 1) * (ix.max() + 1)), np.nan, np.float32); H[s, iz * (ix.max() + 1) + ix] = y; H = H[:, ~np.isnan(H).all(0)]
    tot = bad = 0; W = []
    for i in range(n):
        ci = ~np.isnan(H[i]); d = H[i + 1:, ci] - H[i, ci]; p, m = (d > 0).sum(1), (d < 0).sum(1); tot += (p + m).sum(); k = np.minimum(p, m); bad += k.sum(); W += [(int(k[j]), i, i + 1 + j) for j in np.flatnonzero(k > 200)]
    return float(bad / max(tot, 1)), sorted(W, reverse=True)[:8]
def ctnormal(d):
    """a function: points (z y x) -> unit normals with n_y > 0, and how sure (planeness), from uw norms' files"""
    import io; Zs = {}
    def rd(f):
        b = subprocess.run(["zstd", "-dqc", f], capture_output=True, check=True).stdout; h, r = b.split(b"\n", 1); _, za, nz, dz, ny, nx, ys = h.split(); return int(za), np.frombuffer(r, np.uint8).reshape(int(nz), 4, int(ny), int(nx)), int(ys)
    F = sorted(glob.glob(d + "/z*.uwn.zst")); starts = np.array([int(os.path.basename(f)[1:6]) for f in F])
    def g(P):
        n = np.zeros((len(P), 3), np.float32); w = np.zeros(len(P), np.float32); zi = np.rint(P[:, 0] / 8).astype(int) * 8; fi = np.searchsorted(starts, zi, "right") - 1
        for i in np.unique(fi):
            if i not in Zs: za, a, ys = rd(F[i]); Zs[i] = za, a[:, :, ::2, ::2].copy(), 2 * ys   # (every 8 voxels, kept)
            za, a, ys = Zs[i]; m = fi == i; k = np.clip((zi[m] - za) // 8, 0, a.shape[0] - 1); y = np.clip(np.rint(P[m, 1] / ys).astype(int), 0, a.shape[2] - 1); x = np.clip(np.rint(P[m, 2] / ys).astype(int), 0, a.shape[3] - 1)
            q = a[k, :, y, x]; n[m] = dec(q[:, 0], q[:, 1]); w[m] = np.where(q[:, 3] > 0, q[:, 2] / 255, 0)
        s = np.where(n[:, 1:2] < 0, -1, 1); return n * s, w
    return g
def dec(a, b):   # uw norms' octahedral bytes
    p, m = (a.astype(np.float32) - 1) / 127 - 1, (b.astype(np.float32) - 1) / 127 - 1; y, x = (p + m) / 2, (p - m) / 2; n = np.stack([1 - np.abs(y) - np.abs(x), y, x], -1); return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
def step(S, nrm):
    """places per cm2 where a sheet leaves the CT's direction by over 8 voxels within 40"""
    n = 0; A = 0.; per = []
    for name, X, Y, Z, v, f in S:
        P = np.stack([Z, Y, X], -1); no = np.zeros(P.shape, np.float32); w = np.zeros(v.shape, np.float32); no[v], w[v] = nrm(P[v]); bad = np.zeros(v.shape, bool)
        for ax in (0, 1):
            Q, V, M, Wt = (np.moveaxis(a, ax, 0) for a in (P, v, no, w)); m = M[1:] + M[:-1]; m /= np.maximum(np.linalg.norm(m, axis=-1, keepdims=True), 1e-6); r = ((Q[1:] - Q[:-1]) * m).sum(-1); ok = V[1:] & V[:-1] & (Wt[1:] > .2) & (Wt[:-1] > .2); r = np.where(ok, r, 0)
            c = np.concatenate([np.zeros((1, r.shape[1])), np.cumsum(r, 0)]); k = np.concatenate([np.zeros((1, r.shape[1]), int), np.cumsum(ok, 0)]); j = (np.abs(c[8:] - c[:-8]) > 8) & (k[8:] - k[:-8] == 8); b = np.zeros(V.shape, bool); b[4:-4] = j; bad |= np.moveaxis(b, 0, ax)
        l, c = N.label(N.binary_dilation(bad, iterations=2)); a = quads(X, Y, Z, v).sum(); n += c; A += a; per.append((name, c, round(float(a), 2), float(bad[v].mean())))
    return n / A, per
def grey(u):   # the packing's: the commonest value, and the deviation close about it (papyrus is wide: a wider window measures papyrus)
    g = int(np.bincount(u.astype(int)).argmax()); return g, max(1.4826 * float(np.median(np.abs(u[np.abs(u - g) < 8] - g))), 1.5)
def covered(S, uw, z, mask, a, b, tmp):
    """papyrus voxels with a sheet within 8 voxels in y; every 8th plane in z, every 8th voxel in x"""
    C = columns(S); h = open(mask, "rb"); mf, mz, my, mx = map(int, h.readline().split()[1:]); M = np.frombuffer(h.read(), np.uint8).reshape(mz, my, mx); nz, ny, nx = json.load(open(z + "/zarr.json"))["shape"]; tot = hit = 0; g = None
    zi = np.rint(C[1] / 8).astype(int) * 8; xi = np.rint(C[3] / 8).astype(int); o = np.argsort(zi); zi, xi, yy = zi[o], xi[o], C[2][o]
    for Z0 in range((max(a, 0) + 1023) // 1024 * 1024 if a else 0, min(b, nz), 128):
        subprocess.run([uw, "box", z, str(Z0), "0", "0", "1", str(ny), str(nx), tmp], check=True, stdout=subprocess.DEVNULL); v = np.fromfile(tmp, np.uint8).reshape(ny, nx)[:, ::8].astype(np.float32)
        m = np.repeat(np.repeat(M[min(Z0 // mf, mz - 1)], mf, 0), mf // 8, 1)[:ny, :v.shape[1]] > 0; m = np.pad(m, ((0, ny - m.shape[0]), (0, v.shape[1] - m.shape[1])))
        if g is None: u = v[(v > 70) & (v < 105)]; g, sd = grey(u); print("packing's grey", g, "+-", sd)
        p = m & (v > g + 3 * sd); c = np.zeros(p.shape, bool); i, j = np.searchsorted(zi, [Z0, Z0 + 1]); y = np.rint(yy[i:j]).astype(int); x = xi[i:j]; ok = (x < p.shape[1]) & (y < ny); c[y[ok], x[ok]] = True
        c = N.binary_closing(np.pad(c, 2), np.ones((3, 3)))[2:-2, 2:-2] | c; c = N.maximum_filter1d(c.astype(np.uint8), 17, axis=0) > 0; tot += p.sum(); hit += (p & c).sum()
    os.remove(tmp); return float(hit / max(tot, 1))
def main():
    q = argparse.ArgumentParser(); q.add_argument("dir"); q.add_argument("--zmin", type=float, default=0); q.add_argument("--zmax", type=float, default=1e9); q.add_argument("--ctdir"); q.add_argument("--ct", nargs=3); q.add_argument("--json"); a = q.parse_args()
    S = load(a.dir, a.zmin, a.zmax); C = columns(S); R = dict(all=shape(S, 0), without_filled=shape(S, 1)); R["twice"], t = twice(C); R["order"], w = order(C, len(S)); R["order_pairs"] = [(k, S[i][0], S[j][0]) for k, i, j in w]; R["twice_sheets"] = [(S[i][0], int(t[i])) for i in np.argsort(-t)[:6] if t[i]]
    if a.ctdir: R["step_per_cm2"], p = step(S, ctnormal(a.ctdir)); R["step_sheets"] = sorted(p, key=lambda r: -r[1])[:6]
    if a.ct: R["covered"] = covered(S, *a.ct, int(a.zmin), int(min(a.zmax, 1e8)), (a.json or "m") + ".u8")
    for k, v in R.items(): print(k, v)
    if a.json: json.dump(R, open(a.json, "w"), default=float)
if __name__ == "__main__": main()
