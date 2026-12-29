"""climb.py PUBDIR SHEET MAP LAY.npz OUT Z [Z ..]: does a published sheet cut through the turns, or our strip? (docs/wsm.md, "Who climbs?"; geometry from the CT alone, 9.36 um; its control did not pass: look at the pictures, do not quote the figures)
Along the sheet at height Z (cells of 18.7 um): the CT along its normal, 1.3 mm to both sides, averaged over .6 mm of height: a picture with the sheet's surface as a level line, the papyrus round it as bands. A tracer starts on the surface and follows the bands (the next profile laid over the mean of the last eight, half a voxel a step at a time, never more than 4 voxels a node): where it stands is how far the papyrus has moved off the surface. A surface that keeps to its sheet has it within half a sheet's spacing (3.5 cells) all along; one that cuts through n turns ends n spacings off. The same for our strip from the same place on, along the row at that height. Traced from both ends; OUT-Z-mesh.png, OUT-Z-ours.png, OUT.txt"""
import sys, os, numpy as np
AV = list(sys.argv); sys.argv = ["flat.py", "none"]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import flat as F
from PIL import Image
from scipy.ndimage import map_coordinates, uniform_filter1d, gaussian_filter1d
from scipy.spatial import cKDTree
PUB, SH, MP, LAY, OUT = AV[1:6]; HT = [float(v) for v in AV[6:]]; DM = 70; BAND = 16
def section(P):   # P: band x along x 3 (cells), step about 47 um along; -> the picture along x depth (voxels of level 2)
    g = np.gradient(uniform_filter1d(uniform_filter1d(P, 9, 1), 9, 0), axis=1); h = np.gradient(uniform_filter1d(uniform_filter1d(P, 9, 1), 9, 0), axis=0); n = np.cross(g, h); n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-9); n = uniform_filter1d(n, 9, 1); n /= np.linalg.norm(n, axis=2, keepdims=True); d = np.arange(-DM, DM + 1); out = np.zeros((P.shape[1], len(d)), "f4")
    for a in range(0, P.shape[1], 40):
        p, m = P[:, a:a + 40], n[:, a:a + 40]; X = (p[:, :, None] + .5) * 2 - .5 + m[:, :, None] * d[None, None, :, None]; lo = np.floor(X.min((0, 1, 2))).astype(int) - 2; hi = np.ceil(X.max((0, 1, 2))).astype(int) + 3; V = F.ct(lo, hi, X / 2); lo = np.maximum(lo, 0); out[a:a + 40] = map_coordinates(V.astype("f4"), (X - lo).reshape(-1, 3).T, order=1, mode="nearest").reshape(X.shape[:3]).mean(0)
    return out
def trace(S, W=11):   # picture along x depth -> depth of the followed papyrus at each place (from depth 0 at the start), and how well it holds
    S = gaussian_filter1d(S, 1.5, axis=0); q = np.arange(-4, 4.1, .5); w = np.arange(-W, W + 1); d = 0.; T = None; r = [0.]; c = [1.]
    look = lambda i, z: np.interp(z + w + DM, np.arange(2 * DM + 1), S[i]); nrm = lambda v: (v - v.mean()) / max(np.linalg.norm(v - v.mean()), 1e-6); M = [nrm(look(0, 0.))]
    for i in range(1, len(S)):
        t = nrm(np.mean(M[-8:], 0)); s = np.array([nrm(look(i, d + a)) @ t for a in q]) - .01 * abs(q); j = int(s.argmax()); d = float(np.clip(d + q[j], -DM + W + 1, DM - W - 1)); M.append(nrm(look(i, d))); r.append(d); c.append(s[j])
    return np.array(r), np.array(c)
P = np.stack([np.asarray(Image.open(f"{PUB}/{SH}.{a}.tif"), "f8") for a in "zyx"], 2); ok = (P > 0).all(2); P = (P + .5) / 8 - .5; P[~ok] = np.nan
h, w, u0, v0, Q = [f(v) for f, v in zip((int, int, float, float, float), open(MP + ".txt").read().split())]; X = np.memmap(MP + ".xyz.f4", "f4", "r", shape=(h, w, 3)); K = np.memmap(MP + ".kind.u8", "u1", "r", shape=(h, w)) if os.path.exists(MP + ".kind.u8") else None; log = open(OUT + ".txt", "w")
def say(*a): print(*a, flush=True); print(*a, file=log, flush=True)
lo, hi = np.nanmin(P.reshape(-1, 3), 0) - 20, np.nanmax(P.reshape(-1, 3), 0) + 20; G = np.asarray(X[::2, ::2]); jj = np.argwhere(((G > lo) & (G < hi)).all(2)); TR = cKDTree(G[jj[:, 0], jj[:, 1]]); jj = jj * 2
def picture(S, r, b, f):
    im = np.repeat(np.repeat(np.clip(S.T[::-1], 0, 255).astype("u1")[..., None], 3, 2), 2, 0); x = np.arange(len(r))
    for t, c in ((np.zeros(len(r)), (255, 220, 0)), (r, (255, 60, 60)), (b, (60, 160, 255))): y = np.clip(((DM - t) * 2).astype(int), 0, im.shape[0] - 1); im[y, x] = c
    Image.fromarray(im).save(f)
for z0 in HT:
    e = np.abs(P[..., 0] - z0); e[~ok] = 1e9; row = e.argmin(0); good = e.min(0) < 3; c = np.nonzero(good)[0]
    if not len(c): continue
    cut = np.nonzero(np.diff(c) > 1)[0]; a = np.r_[0, cut + 1]; b = np.r_[cut, len(c) - 1]; j = (b - a).argmax(); c = c[a[j]:b[j] + 1]; rr = uniform_filter1d(row[c].astype("f8"), 15); B = np.arange(-BAND, BAND + 1, 2) / np.nanmedian(np.linalg.norm(np.diff(P, axis=0), axis=2))   # the longest unbroken run at this height
    fill = P.copy()   # holes in the band: linear along the row
    for k in range(max(int(rr.min() + B[0]) - 2, 0), min(int(rr.max() + B[-1]) + 3, len(P))):
        g = np.isfinite(fill[k, c, 0])
        if g.sum() > 10:
            for t in range(3): fill[k, c, t] = np.interp(c, c[g], fill[k, c, t][g])
    f = np.stack([map_coordinates(np.nan_to_num(fill[..., t], nan=-1e4), np.stack([rr[None] + B[:, None], np.broadcast_to(c[None], (len(B), len(c)))]), order=1, mode="nearest") for t in range(3)], 2); f = f[(f > 0).all((1, 2))]
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(f[len(f) // 2], axis=0), axis=1))]; s = np.arange(0, L[-1], 2.5); m = np.stack([np.stack([np.interp(s, L, q[:, t]) for t in range(3)], 1) for q in f]); S = section(m); r, _ = trace(S); b_ = trace(S[::-1])[0][::-1]; mid = m[len(m) // 2]
    d, i = TR.query(mid, distance_upper_bound=3.5); hit = np.isfinite(d); cc = np.where(hit, jj[np.minimum(i, len(jj) - 1), 1], -1); t0 = np.nonzero(hit)[0]; u = cc[t0]; st = np.nonzero(abs(np.diff(u)) > 1000)[0]; stp = [(round(float(s[t0[k]]) * .018724, 1), int(np.sign(u[k + 1] - u[k]))) for k in st]
    say(f"{SH} z {z0:.0f}: {len(s) * 2.5 * .018724:.1f} mm; papyrus against the published surface, cells at each 5 mm (a spacing is 7), from the left {np.round(r[::107] / 2, 1)}, from the right {np.round(b_[::107] / 2, 1)}; at the surface itself CT {S[:, DM].mean():.0f}, half a spacing off {S[:, [DM - 7, DM + 7]].mean():.0f}"); say(f"   our strip lies on it (within 3.5 cells) on {hit.mean():.2f}; it changes turn at mm {stp}"); picture(S, r, b_, f"{OUT}-{z0:.0f}-mesh.png")
    k0 = t0[0]; q = np.diff(u) / np.maximum(np.diff(t0), 1); q = q[(abs(q) < 8) & (q != 0)]; sg = np.sign(np.sum(np.sign(q))) or 1; n = int(len(s) * 2.5 / Q); v = np.arange(n) * sg + u[0]; v = v[(v > 3) & (v < w - 3)].astype(int); lo_, hi_ = v.min(), v.max() + 1; Y = np.asarray(X[:, lo_:hi_]).astype("f8"); e = np.abs(Y[..., 0] - z0); e[~np.isfinite(e)] = 1e9; ro = e.argmin(0); fine = e.min(0) < 6; ro = uniform_filter1d(np.interp(np.arange(len(ro)), np.nonzero(fine)[0], ro[fine]), 15); BB = np.arange(-BAND, BAND + 1, 2) / Q; y = np.stack([map_coordinates(np.nan_to_num(Y[..., t], nan=-1e4), np.stack([ro[None] + BB[:, None], np.broadcast_to(np.arange(len(ro))[None], (len(BB), len(ro)))]), order=1, mode="nearest") for t in range(3)], 2)
    bad = (y < 0).any(2).any(0); y = y[:, ~bad]; vv = np.arange(lo_, hi_)[~bad]
    if sg < 0: y = y[:, ::-1]; vv = vv[::-1]
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(y[len(y) // 2], axis=0), axis=1))]; s2 = np.arange(0, L[-1], 2.5); m2 = np.stack([np.stack([np.interp(s2, L, q[:, t]) for t in range(3)], 1) for q in y]); S2 = section(m2); r2, _ = trace(S2); b2 = trace(S2[::-1])[0][::-1]; kd = "" if K is None else f"; known ground under it {np.isin(K[np.interp(s2, L, ro[~bad][::int(sg)]).astype(int), np.interp(s2, L, vv).astype(int)], (0, 1)).mean():.2f}"
    d2, i2 = cKDTree(np.nan_to_num(P[ok])).query(m2[len(m2) // 2]); say(f"   our strip from there on, one turn number, {len(s2) * 2.5 * .018724:.1f} mm: papyrus against our surface from the left {np.round(r2[::107] / 2, 1)}, from the right {np.round(b2[::107] / 2, 1)}; at the surface CT {S2[:, DM].mean():.0f}, half a spacing off {S2[:, [DM - 7, DM + 7]].mean():.0f}; from the published surface, cells {np.round(d2[::107], 1)}{kd}"); picture(S2, r2, b2, f"{OUT}-{z0:.0f}-ours.png"); np.savez_compressed(f"{OUT}-{z0:.0f}.npz", S=S, S2=S2, r=r, b=b_, r2=r2, b2=b2, mesh=mid, ours=m2[len(m2) // 2], col=np.interp(s2, L, vv))
