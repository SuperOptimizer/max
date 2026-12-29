"""slip.py THIN CENTRE.json LINES.. [--json=OUT]: how often a traced line leaves its sheet, by a laid strip: two points of one line .5, 1, 2.5, 5 mm apart on known ground lie on one sheet or not (UM, COLS as in strip.py). LINES: .npz of place.py / join.py (pts, off, fam H or V)
A point's number: between the strip's two sheets on either side of it, by its place on the normal; two points differ if their numbers do by over half, less the angle gone round. So V lines, which run on the sheet's other face, are judged by the same rule. Said for all known ground and for ground both of whose points are trusted (grade 3). Errors: files drawn anew, or with fewer than three, groups of 40 lines. A joined line's joins count as part of it. --json: the counts of every file (pairs known, of them on another sheet, pairs on trusted ground, of them on another sheet, all pairs)"""
import json, sys, numpy as np
import strip; from strip import wrap, MM, VX
a = [x for x in sys.argv[1:] if not x.startswith("--")]; strip.load(a[0], json.load(open(a[1]))["centre_line_z_y_x"]); X, T, th, NO, GR, tree = strip.X, strip.T, strip.th, strip.NO, strip.GR, strip.tree
def number(Q):   # turn + angle at points Q (less whole turns of the angle), and the grade there; nan: no two sheets near enough
    k = 48; d, i = tree.query(Q, k=k, distance_upper_bound=40, workers=2); bad = i >= len(X); i = np.where(bad, 0, i); D = Q[:, None] - X[i]; n = NO[i]; c = np.stack([np.zeros(len(Q)), Q[:, 1] - np.interp(Q[:, 0], strip.U[:, 0], strip.U[:, 1]), Q[:, 2] - np.interp(Q[:, 0], strip.U[:, 0], strip.U[:, 2])], 1)
    s = np.sign((n * c[:, None]).sum(2)); h = (D * n).sum(2) * s; lat = np.sqrt(np.maximum((D ** 2).sum(2) - h ** 2, 0)); bad |= ~np.isfinite(h) | (lat > 14); a0 = strip.ang(Q); v = T[i] + wrap(th[i] - a0[:, None])   # the node's own number carried to the point's angle: whole and the same all over a sheet but for the angle, which `turned` takes off
    h = np.where(bad, np.inf, h); up = np.where(h >= 0, h, np.inf); dn = np.where(h < 0, -h, np.inf); r = np.arange(len(Q)); u, w = up.argmin(1), dn.argmin(1); hu, hw = up[r, u], dn[r, w]; vu, vw = v[r, u], v[r, w]; one = np.isfinite(hu) & np.isfinite(hw) & (abs(abs(vu - vw) - 1) < .3) & (hu + hw < 40)   # hu: the sheet inside (the point lies outward of it)
    f = np.where(one, vu + (vw - vu) * hu / np.maximum(hu + hw, 1e-6), np.nan); near = np.where(np.isfinite(hu) & ((hu < 5) | ~np.isfinite(hw)), vu, vw); hn = np.minimum(hu, hw); f = np.where(~one & (hn < 4), near, f); return f, a0, np.where(hu < hw, GR[i][r, u], GR[i][r, w])
L = (.5, 1, 2.5, 5); R = {}
for f in a[2:]:
    Z = np.load(f); P, off = Z["pts"].astype("f8"), Z["off"]; fam = Z["fam"] if "fam" in Z else np.array(["H"] * (len(off) - 1)); num, an, g = number(P) if len(P) else (np.zeros(0),) * 3
    for i in range(len(off) - 1):
        s, e = off[i], off[i + 1]; F = "V" if str(fam[i]) in ("V", "1", "b'V'") else "H"; t = np.unwrap(an[s:e], period=1.)
        for l in L:
            k = int(round(l * MM / 6))
            if e - s <= k: continue
            x = num[s:e]; y = (x[k:] + wrap(0)) - x[:-k] + 0 * t[k:]; dn = y + (t[k:] - t[:-k]) - np.rint(0); ok = np.isfinite(dn); w = abs(dn) > .5; tr = ok & (g[s:e][k:] == 3) & (g[s:e][:-k] == 3); q = R.setdefault((F, l), {}).setdefault((f, i // 40 if len(a) < 5 else 0), np.zeros(5)); q += [ok.sum(), (w & ok).sum(), tr.sum(), (w & tr).sum(), len(ok)]
for x in sys.argv: x.startswith("--json=") and json.dump({f"{F} {l}": {k[0].replace("\\", "/").split("/")[-1] + (f" {k[1]}" if len(a) < 5 else ""): v.tolist() for k, v in q.items()} for (F, l), q in R.items()}, open(x[7:], "w"))
rng = np.random.default_rng(1)
for (F, l), q in sorted(R.items()):
    q = np.array(list(q.values())); s = q.sum(0); B = np.array([q[rng.integers(0, len(q), len(q))].sum(0) for _ in range(500)]); print(f"{F} {l:>4} mm: {s[4] * 6 * VX / 1000:7.1f} m of line, known at both ends {s[0] / max(s[4], 1):.2f}; on another sheet {s[1] / max(s[0], 1):.3f} +- {np.std(B[:, 1] / np.maximum(B[:, 0], 1)):.3f}; on trusted ground {s[3] / max(s[2], 1):.3f} +- {np.std(B[:, 3] / np.maximum(B[:, 2], 1)):.3f} ({s[2] / max(s[4], 1):.2f})")
