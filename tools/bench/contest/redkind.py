"""redkind.py OUT LAY.npz [N 30000]: what the red ground of a laid strip is (surfmap.py's OUT.two.u8: two places of the scroll over .15 mm apart want one pixel). At N red pixels drawn at random: the two claims that lie furthest apart, their distance along the sheet's normal against the distance of the next turn there (the sheets on either side of the first claim whose count is about one turn off), and the angle of the two bits of sheet:
 crease: the two bits stand over 45 degrees to one another; leaf: under half the turns' distance apart: one sheet, torn open or badly followed; turn: over .6 of it and no more than 3: the other claim is another sheet, a turn counted wrong; far: more than that; unsure: between, or no next turn near to measure by"""
import sys, os, numpy as np
from scipy.spatial import cKDTree
O, L = sys.argv[1:3]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 30000; h, w, u0, v0, Q = [f(v) for f, v in zip((int, int, float, float, float), open(O + ".txt").read().split())]; mm = Q * 2e-3 * float(os.environ.get("UM", 9.362))
t = np.fromfile(O + ".two.u8", "u1"); G = np.fromfile(O + ".g.u8", "u1"); k = np.nonzero(t)[0]; area = len(k) * mm * mm / 100; seen = (G >= 2).sum() * mm * mm / 100; k = np.sort(np.random.default_rng(5).choice(k, min(N, len(k)), replace=False)); r, c = np.divmod(k, w); p = np.stack([(c + .5) * Q + u0, (r + .5) * Q + v0], 1)
Z = np.load(L); U, T, x, n, E = (Z[a].astype("f4") for a in ("U", "T", "x", "n", "E")); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6); ut, xt = cKDTree(U), cKDTree(x); I = ut.query_ball_point(p, 12., workers=16); kind = np.full(len(p), 5); D = np.full((len(p), 5), np.nan)
for i, c in enumerate(I):
    if len(c) < 2: continue
    c = np.array(c); d = p[i] - U[c]; Y = x[c] + E[c, 0] * d[:, :1] + E[c, 1] * d[:, 1:]; a = np.argmin((d * d).sum(1)); g = np.linalg.norm(Y - Y[a], axis=1); b = np.argmax(g)
    if g[b] < 6: a, b = 0, 0; kind[i] = 6; continue   # the two claims are not found again: at the rim of the red
    v = Y[b] - Y[a]; na, nb = n[c[a]], n[c[b]]; nb = nb if na @ nb > 0 else -nb; cs = abs(float(na @ nb)); m = na + nb if cs > .7 else na; m = m / np.linalg.norm(m); dn = abs(float(v @ m)); dt = float(np.sqrt(max(v @ v - dn * dn, 0)))
    q = np.array(xt.query_ball_point(Y[a], 26.)); e = x[q] - Y[a]; f = e @ na; s = np.linalg.norm(e - f[:, None] * na, axis=1); dT = abs(T[q] - T[c[a]]); y = abs(f[(s < 11) & (dT > .6) & (dT < 1.4) & (abs(f) > 1)]); sp = np.median(y) if len(y) > 2 else np.nan
    D[i] = dn, dt, cs, sp, abs(T[c[a]] - T[c[b]])
    if cs < .7: kind[i] = 1
    elif np.isfinite(sp): q_ = dn / sp; kind[i] = 2 if q_ < .5 else 5 if q_ < .6 else 3 if q_ <= 3 else 4
names = {1: "crease", 2: "leaf of the same sheet", 3: "another turn", 4: "farther off", 5: "unsure", 6: "not found again"}; u = kind != 6; print(f"{area:.0f} cm2 red, {area / seen:.3f} of what is seen; {len(p)} pixels drawn, {u.sum()} read")
for a in range(1, 6): m = kind == a; print(f"  {names[a]}: {m.sum() / u.sum():.3f}, about {m.sum() / u.sum() * area:.0f} cm2" + (f"; apart along the normal {np.nanmedian(D[m, 0]) * 18.7e-3:.2f} mm, along the sheet {np.nanmedian(D[m, 1]) * 18.7e-3:.2f} mm, turns' distance {np.nanmedian(D[m, 3]) * 18.7e-3:.2f} mm, counts apart {np.nanmedian(D[m, 4]):.2f}" if m.sum() else ""))
s = (w - p[:, 0] / Q + u0 / Q) * mm / 10; print("by the length from the outer end, cm: red pixels drawn, then crease, leaf, another turn, farther, unsure as shares")
for a in np.arange(0, w * mm / 10, 100): m = u & (s >= a) & (s < a + 100); print(f"  {a:5.0f}: {m.sum():6d} ", " ".join(f"{(kind[m] == q).mean():.2f}" for q in range(1, 6)) if m.sum() > 30 else "")
np.save(O + "-red.npy", np.column_stack([r, np.asarray(k % w), kind, D]))
