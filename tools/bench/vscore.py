"""vscore.py BOX [NAME=]FIELD.npz|S.npy...: fields of a box of PHerc0332 (vbox0332.py) against the published one and the traced fibres (docs/wsm.md, "Eight passes and a vote"). S.npy: a field on the polar grid (wsmfull.py), read in the box.
Windows: 45 voxels along the CT's normal: the field's turns over the published field's: lost under 3/4, added over 5/4, no field: lost. Fibres: points 200 voxels apart on one, over half a turn apart. The first field is the one the others are set against (paired errors, blocks of 128 voxels).
--each VOTES.npz (vvote.py's): how often single tiles over a whole window are right, and the ceiling"""
import sys, os, numpy as np
from scipy.ndimage import map_coordinates
D = sys.argv[1]; it = [a for a in sys.argv[2:] if not a.startswith("--")]; B = np.array(open(D + "/box.txt").read().split(), float); o = B[[0, 2, 4]]; n = (B[[1, 3, 5]] - o).astype(int); U = np.loadtxt("data/umb/ref.txt"); rng = np.random.default_rng(11)
N = np.load(D + "/norm.npy"); a, b = ((N[:, c].astype("f4") - 1) / 127 - 1 for c in (0, 1)); nv = np.stack([1 - abs((a + b) / 2) - abs((a - b) / 2), (a + b) / 2, (a - b) / 2]); nv /= np.linalg.norm(nv, axis=0); z, y, x = np.nonzero((N[:, 0] > 0) & (N[:, 2] > 127)); C = np.stack([z * 8 + 4., y * 4 + 2., x * 4 + 2.]); m = ((C > 26) & (C < n[:, None] - 26)).all(0); m = np.nonzero(m)[0]; m = rng.choice(m, min(len(m), 120000), replace=False); C = C[:, m]; V = nv[:, z[m], y[m], x[m]].astype("f8")
def polar(f, P):   # S.npy at box points, as a number that stays along a sheet
    G = P + o[:, None]; cy, cx = (np.interp(G[0], U[:, 0], U[:, c]) for c in (1, 2)); dy, dx = G[1] - cy, G[2] - cx; th = np.arctan2(dy, dx) % (2 * np.pi); zi = (G[0] - 616) / 8; i0 = max(int(zi.min()) - 1, 0); M = np.load(f, mmap_mode="r")[i0:int(zi.max()) + 3]; M = np.array(M); M = np.concatenate([M, M[:, :1] + 0], 1)
    t = th / (2 * np.pi) * 1024; r = np.hypot(dy, dx) / 3; q = [zi - i0, t, r]; k = [np.floor(v).astype(int) for v in q]; k[2] = np.minimum(k[2], 599); s = 0; W = 0; S0 = None
    for e in np.ndindex(2, 2, 2):
        j = [np.minimum(k[c] + e[c], M.shape[c] - 1) for c in range(3)]; v = M[tuple(j)].astype("f8") - (th * 0); w = np.prod([np.where(e[c], q[c] - k[c], 1 - q[c] + k[c]) for c in range(3)], 0); g = np.isfinite(v); s = s + np.where(g, v, 0) * w; W = W + g * w
    S = np.where(W > .99, s / np.maximum(W, 1e-9), np.nan); return S + (th if (B[2] + B[3]) / 2 > np.mean(B[[6, 8]]) else (th + np.pi) % (2 * np.pi) - np.pi) / (2 * np.pi) - (0 if (B[2] + B[3]) / 2 > np.mean(B[[6, 8]]) else 0)
class F:
    def __init__(s, f):
        s.p = f if f.endswith(".npy") else None
        if not s.p: Z = np.load(f); s.S = np.where(Z["num"] > -32768, Z["num"] + Z["phi"].astype("f4") / 254, np.nan)
    def at(s, P):
        if s.p: return polar(s.p, P)
        i = np.clip(np.rint((P - 1) / 2).astype(int), 0, (n // 2 - 1)[:, None]); return s.S[tuple(i)]
R = F("data/full/S1222.npy"); L = 45; e0, e1 = C - V * L / 2, C + V * L / 2; r = R.at(e1) - R.at(e0); g = np.isfinite(r) & (abs(r) > .5); C, V, e0, e1, r = C[:, g], V[:, g], e0[:, g], e1[:, g], r[g]; blk = (C // 128).astype(int); blk = blk[0] * 100 + blk[1] * 10 + blk[2]
_g = lambda k: np.memmap(f"{D}/fit-{k}.u8", np.uint8, "r", shape=tuple(n // 2))[2::4, 1::2, 1::2].astype("f4"); _t = [_g(f"t{k}") / 255 for k in range(1, 6)]; _sp = _g("sp"); _q = nv[0] ** 2 * (1 - _t[0] - _t[1]).clip(0, 1) + nv[1] ** 2 * _t[0] + nv[2] ** 2 * _t[1] + 2 * (nv[0] * nv[1] * (_t[2] - .5) + nv[0] * nv[2] * (_t[3] - .5) + nv[1] * nv[2] * (_t[4] - .5)); _d = np.where(_sp > 0, 4 / np.maximum(_sp, 1) * np.sqrt(_q.clip(0, 1)), 0)   # ufsm's sheets a voxel along the normal
_c = lambda P: tuple(np.clip((P[i] // s_).astype(int), 0, _d.shape[i] - 1) for i, s_ in enumerate((8, 4, 4))); uf = np.stack([_d[_c(C + V * s_)] for s_ in range(-20, 21, 8)]).mean(0) * L; conf = abs(uf / abs(r) - 1) <= .25   # confirmed: the published field and ufsm agree
fz = np.load("data/fib/all.npz"); pts, fo, fam = fz["pts"], fz["off"], fz["fam"]; cid = np.repeat(np.arange(len(fo) - 1), np.diff(fo)); q = pts - o; inn = ((q > 4) & (q < n - 4)).all(1); st = int(round(200 / 6)); J = {}
for f in "HV": k = np.arange(len(q) - st); k = k[inn[k] & inn[k + st] & (cid[k] == cid[k + st]) & (fam[cid[k]] == f)]; J[f] = rng.choice(k, min(len(k), 40000), replace=False) if len(k) else k
def se(v, b): u = np.unique(b, return_inverse=True)[1]; c = np.bincount(u); s = np.bincount(u, v); m = v.mean(); return ((s - m * c) ** 2).sum() ** .5 / c.sum()
print(f"{len(r)} windows ({conf.mean():.3f} confirmed by ufsm), pairs on fibres H {len(J['H'])} V {len(J['V'])}"); print("field            lost    added   sum      against the first     | confirmed: lost added sum, against the first | fibres 200 voxels, wrong: H, V, against the first"); base = None
for a in it:
    nm, _, f = a.rpartition("="); X = F(f); d = X.at(e1) - X.at(e0); s = np.sign(np.nansum(d * np.sign(r))) or 1; t = np.where(np.isfinite(d), s * d / r, 0); lo, ad = (t < .75) * 1., (t > 1.25) * 1.; w = lo + ad; fb = {}
    for h, k in J.items(): u, v = X.at(q[k].T), X.at(q[k + st].T); g = abs(u - v); fb[h] = np.where(np.isfinite(g), g, 9) > .5
    if base is None: base = (w, fb)
    print(f"{nm or os.path.basename(f):16s} {lo.mean():.4f}  {ad.mean():.4f}  {w.mean():.4f}  {(w - base[0]).mean():+.4f}+-{se(w - base[0], blk):.4f}   | {lo[conf].mean():.4f} {ad[conf].mean():.4f} {w[conf].mean():.4f} {(w - base[0])[conf].mean():+.4f}+-{se((w - base[0])[conf], blk[conf]):.4f} | " + "   ".join(f"{h} {v.mean():.4f} {(v * 1. - base[1][h]).mean():+.4f}+-{se(v * 1. - base[1][h], cid[J[h]]):.4f}" for h, v in fb.items() if len(v)), flush=True)
    if "--ceil" in sys.argv: np.savez(f"{D}/win-{nm}.npz", t=t, r=r, e0=e0, e1=e1, C=C, V=V)
