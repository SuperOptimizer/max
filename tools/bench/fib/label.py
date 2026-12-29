"""label.py FIB.npz V2POLAR.npz UMB.txt FIELD OUT.npz: every point of the traced fibres of PHerc0332 on version 2's surfaces and in the published field (docs/fibre.md, step 2)
ph: version 2's number, between two turns by its place on the ray (NaN: no sheet near), sp their distance in voxels, tr: the nearer turn's trust there (2 trusted, 1 doubtful, 0 none), w: turns gone round along the line, pf, pd: the published number and its doubt
FIELD: folder of field.zarr (turns, doubt; blosc chunks 64 x 256 x 601)"""
import sys, os, numpy as np
from numcodecs import Blosc
FB, VP, UM, FD, OUT = sys.argv[1:6]; F = np.load(FB); P = F["pts"]; off = F["off"]; U = np.loadtxt(UM); D = np.load(VP); R, T = D["R"], D["T"]; TAU = 2 * np.pi; n = len(P); nt = len(R)
cy, cx = (np.interp(P[:, 0], U[:, 0], U[:, c]) for c in (1, 2)); y, x = P[:, 1] - cy, P[:, 2] - cx; th = np.arctan2(y, x); r = np.hypot(y, x).astype("f4"); s = np.diff(th, prepend=th[:1]); s -= TAU * np.rint(s / TAU); s[off[:-1]] = 0; w = np.cumsum(s); w -= np.repeat(w[off[:-1]], np.diff(off)); j = (th % TAU) / TAU * 1024
# w in turns, and the jump of the numbers at angle 0: number + (angle gone round) / 1 is the same along one sheet, with the angle counted from the line's first point's own branch
w = ((th[off[:-1]] % TAU)[np.repeat(np.arange(len(off) - 1), np.diff(off))] + w) / TAU; br = np.rint(w - (th % TAU) / TAU).astype("i2")   # br: branches of angle 0 passed; number + br is the same along one sheet
ph = np.full(n, np.nan, "f4"); sp = np.full(n, np.nan, "f4"); tr = np.zeros(n, "u1"); q = (P[:, 0] - float(D["z0"])) / 5; i0 = np.floor(q).astype(int); a = (q - i0).astype("f4"); j0 = np.floor(j).astype(int); b = (j - j0).astype("f4"); j0 %= 1024; j1 = (j0 + 1) % 1024; ok = (i0 >= 0) & (i0 < R.shape[1] - 1)
wr = j1 == 0   # the last cell runs over angle 0: turn t there goes on as turn t - 1
for c in range(0, n, 200000):
    e = np.arange(c, min(c + 200000, n)); e = e[ok[e]]; I, J, K, A, B = i0[e], j0[e], j1[e], a[e], b[e]; C = np.stack([R[:, I, J], R[:, I, K], R[:, I + 1, J], R[:, I + 1, K]])
    if wr[e].any(): m = np.nonzero(wr[e])[0]; S = C[:, :, m]; S[1, 1:], S[3, 1:] = S[1, :-1].copy(), S[3, :-1].copy(); S[1, 0] = S[3, 0] = np.nan; C[:, :, m] = S
    W = np.stack([(1 - A) * (1 - B), (1 - A) * B, A * (1 - B), A * B])[:, None]; g = np.isfinite(C); ws = (W * g).sum(0); v = np.where(ws > .4, (W * np.where(g, C, 0)).sum(0) / np.maximum(ws, 1e-6), np.nan) - r[e]
    lo = np.where(v <= 0, v, -1e9); hi = np.where(v > 0, v, 1e9); lt, ht = lo.argmax(0), hi.argmin(0); q_ = np.arange(len(e)); l, h = lo[lt, q_], hi[ht, q_]; d = h - l; both = (l > -1e8) & (h < 1e8) & (ht == lt + 1) & (d < 45); f = np.where(both, lt + (-l) / np.maximum(d, 1e-3), np.nan)
    near = np.where(-l < h, lt, ht); dist = np.minimum(-l, h); one = ~both & (dist < 6); f = np.where(one, near + np.where(-l < h, -l, -h) / 15, f); ph[e] = f; sp[e] = np.where(both, d, np.nan); t = np.clip(np.rint(np.nan_to_num(f)), 0, nt - 1).astype(int); tr[e] = np.where(np.isfinite(f), np.maximum(T[t, I, J], T[t, I + 1, J]), 0)
Bl = Blosc()
def zar(k, dt):   # turns are stored as differences (delta filter), doubt as it is
    V = np.zeros((973, 1024, 601), dt)
    for x0 in range(16):
        for y0 in range(4):
            p = f"{FD}/{k}/{x0}.{y0}.0"
            if not os.path.exists(p): V[x0 * 64:(x0 + 1) * 64, y0 * 256:(y0 + 1) * 256] = -32768 if dt == "i2" else 255; continue
            V[x0 * 64:(x0 + 1) * 64, y0 * 256:(y0 + 1) * 256] = (lambda v: np.cumsum(v, dtype=dt) if dt == "i2" else v)(np.frombuffer(Bl.decode(open(p, "rb").read()), dt)).reshape(64, 256, 601)[:973 - x0 * 64]
    return V
i = np.rint((P[:, 0] - 616) / 8).astype(int); k = np.rint(r / 3).astype(int); jj = np.rint(j).astype(int); g = (i >= 0) & (i < 973) & (k < 601); i, k = i.clip(0, 972), k.clip(0, 600); V = zar("turns", "i2"); pf = V[i, jj % 1024, k].astype("f4") / 256; pf[~g | (V[i, jj % 1024, k] == -32768)] = np.nan; pf += jj == 1024
del V; V = zar("doubt", "u1"); pd = np.where(g, V[i, jj % 1024, k], 255).astype("u1")
np.savez(OUT, ph=ph, sp=sp, tr=tr, br=br, pf=pf, pd=pd); fam = np.repeat(F["fam"], np.diff(off))
print(f"{n} points: on version 2 {np.isfinite(ph).mean():.3f}, trusted {(tr == 2).mean():.3f}; in the published field {np.isfinite(pf).mean():.3f}, doubt 5 and less {(pd <= 5).mean():.3f}")
for f in "HV":
    for nm, v in (("version 2", ph), ("published", pf)): m = (fam == f) & np.isfinite(v) & ((tr == 2) if nm == "version 2" else (pd <= 5)); u = v[m] % 1; H = np.histogram(u, 20, (0, 1))[0] / m.sum() * 20; z = np.exp(2j * np.pi * u).mean(); print(f"{f} {nm}: depth between two turns, peak {np.angle(z) / TAU % 1:.3f}, sharpness {abs(z):.2f}:", " ".join(f"{q:.1f}" for q in H))
