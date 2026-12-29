"""rowlen.py STRIP UM [CENTRE.txt]: how much longer the way along the rows is at one height of a laid strip than at another. NOT whether the heights belong side by side, which it was written for: the columns of writing stand upright where it says they lean by 3 cm (docs/wsm.md, 29 December); most likely it shows how rough the surface lies. What it was to be: A sheet of papyrus is as long at every height. So the way along the rows, measured in the scroll, must grow alike at all heights: where one height has more papyrus than another between the same two columns, the two have drifted apart, and what stands above one another in the picture does not on the sheet. Needs no fibres and no net.
STRIP: OUT of a laying (OUT.txt, OUT.xyz.f4, OUT.g.u8: column 0 at the core) or of readmap.py (OUT.xyz.npy, OUT.g.npy). CENTRE.txt: z y x of the centre line, for the length of a turn.
Bands of 800 voxels of z; lengths over steps of 16 cells (1.2 mm: less feels wrinkles, more cuts the bends of the innermost turns), medians over 5 cm of known ground, a band counts where two fifths of its steps are known at both ends. The drift is summed from the outer end inwards, against the middle of all bands: within each metre, and over the whole strip. It assumes that the sheet is not stretched or torn there, and a patch of rough ground makes a band seem longer: a hint, not a proof"""
import sys, os, json, numpy as np
O, UM = sys.argv[1], float(sys.argv[2])
if os.path.exists(O + ".xyz.npy"): X = np.load(O + ".xyz.npy", mmap_mode="r"); g = np.load(O + ".g.npy", mmap_mode="r"); h, w = g.shape
else: h, w = map(int, open(O + ".txt").read().split()[:2]); X = np.memmap(O + ".xyz.f4", "f4", "r", shape=(h, w, 3)); g = np.memmap(O + ".g.u8", "u1", "r", shape=(h, w))
C = np.loadtxt(sys.argv[3]) if len(sys.argv) > 3 else None; C = C[:, -3:] if C is not None else None; cm = 8 * UM * 1e-4; L = 16; S = 5; n = int(w * cm / S); rows = np.arange(0, h, 4); W = int(S / cm)
zz = np.full((len(rows), n), np.nan); q = np.full((len(rows), n), np.nan); f = np.zeros((len(rows), n)); rr = np.full((len(rows), n), np.nan)
for i in range(n):
    a = int(i * S / cm); P = np.asarray(X[:, a:a + W + L])[rows] * 2.; G = np.asarray(g[:, a:a + W + L])[rows] >= 2; G &= np.isfinite(P[..., 0]); P = np.where(np.isfinite(P), P, 0); ok = G[:, L:] & G[:, :-L]; d = np.linalg.norm(P[:, L:] - P[:, :-L], axis=2) / (8 * L); m = ok.sum(1)
    for r in np.where(m > ok.shape[1] * .1)[0]: q[r, i] = np.median(d[r][ok[r]])
    z = np.where(G, P[..., 0], np.nan); k = G.sum(1) > 20; zz[k, i] = np.nanmedian(z[k], 1); f[:, i] = m / ok.shape[1]
    if C is not None and k.any(): R = np.hypot(P[..., 1] - np.interp(P[..., 0], C[:, 0], C[:, 1]), P[..., 2] - np.interp(P[..., 0], C[:, 0], C[:, 2])); rr[k, i] = np.nanmedian(np.where(G, R, np.nan)[k], 1)
z0, z1 = np.nanpercentile(zz, (1, 99)); B = np.arange(z0, z1 - 400, 800); T = np.full((len(B), n), np.nan)
for b, lo in enumerate(B):
    m = (zz >= lo) & (zz < lo + 800)
    for i in range(n):
        v = m[:, i]
        if v.any() and np.nanmean(f[v, i]) >= .4 and np.isfinite(q[v, i]).any(): T[b, i] = np.nanmedian(q[v, i])
out = []
for a in range(0, n, 20):   # by metre
    t = T[:, a:a + 20]; k = np.isfinite(t).mean(1) >= .75
    if k.sum() < 2 or t.shape[1] < 10: continue
    e = np.where(np.isfinite(t), t, np.nanmedian(t[k], 0)) - np.nanmedian(t[k], 0); D = np.cumsum(np.nan_to_num(e[:, ::-1]), 1)[:, ::-1] * S; D = np.where(k[:, None], D, np.nan); s = np.nanmax(D, 0) - np.nanmin(D, 0); i = int(np.argmax(s)); hi, lo = int(np.nanargmax(D[:, i])), int(np.nanargmin(D[:, i])); turn = 2 * np.pi * np.nanmedian(rr[:, a + i]) * UM * 1e-4 if C is not None else 0
    out.append(dict(m=a / 20, drift_cm=round(float(s[i]), 1), at_cm=(a + i) * S, longer_z=int(B[hi] + 400), shorter_z=int(B[lo] + 400), turn_cm=round(float(turn), 1), bands=int(k.sum()), of=len(B)))
    print("metre %d: heights drift apart by up to %.1f cm (at %d cm from the core; the sheet is longest at z %d, shortest at z %d; a turn is some %.1f cm there), %d of %d bands followed" % (a / 20, s[i], (a + i) * S, B[hi] + 400, B[lo] + 400, turn, k.sum(), len(B)))
k = np.isfinite(T).mean(1) >= .5; last = np.where(np.isfinite(T[k]).sum(0) >= 3)[0].max() + 1; med = np.nanmedian(T[k][:, :last], 0); e = np.nan_to_num(np.where(np.isfinite(T[:, :last]), T[:, :last], med) - med); D = np.cumsum(e[:, ::-1], 1)[:, ::-1] * S; here = np.isfinite(T[:, :last]); C2 = []   # the same summed over the whole strip, from its outer end inwards
for cm_ in [50] + list(range(100, last * S - 40, 100)):
    i = cm_ // S; m = np.where(k & here[:, i:i + 4].any(1))[0]
    if len(m) < 3: continue
    d = D[m, i]; nb = [(abs(D[q, i] - D[p, i]), p) for p, q in zip(m[:-1], m[1:]) if q == p + 1]; n_ = max(nb) if nb else (0, 0); turn = 2 * np.pi * np.nanmedian(rr[:, i]) * UM * 1e-4 if C is not None else 0
    C2.append(dict(cm=cm_, apart_cm=round(float(np.ptp(d)), 1), longer_z=int(B[m[d.argmax()]] + 400), shorter_z=int(B[m[d.argmin()]] + 400), neighbours_cm=round(float(n_[0]), 1), between_z=int(B[n_[1]] + 800), turn_cm=round(float(turn), 1)))
    print("whole, at %d cm: apart by up to %.1f cm (z %d ahead of z %d), neighbouring heights by up to %.1f (at z %d); a turn is some %.1f cm" % tuple(C2[-1][x] for x in ("cm", "apart_cm", "longer_z", "shorter_z", "neighbours_cm", "between_z", "turn_cm")))
json.dump(dict(metres=out, whole=C2), open(O + ".rowlen.json", "w"))
np.savez_compressed(O + ".rowlen.npz", ahead_cm=D.astype("f4"), known=here & k[:, None], z=B + 400, step_cm=S)   # ahead_cm[band, place]: how much more papyrus this height has, from the outer end to here, than the middle of all heights
