"""NOISE, SLOW (parts of a turn), MISS sheets in every EVERYth tile, WRONG (share of the tiles) set each fault alone. HARD=1: noise .12, slow error .1, two sheets missing in every second tile, 6 % of the tiles plainly wrong.
vsyn.py make BOX [SEED]: tiles over known sheets for vsheet.py: upright ones a pitch of 32 voxels apart (U = distance to the axis), z 220 - 420 a flat band (lean 70 degrees, sheets 11 voxels apart), two S folds past the vertical (a twist about a line across the cut); the tiles are 192 voxels, 154 apart, each with its own sign, offset,
noise (.06 of a turn, 6 voxels wide) and, every third one, a sheet missing over 30 - 60 voxels between two dislocations. The truth, box coordinates to the sheet's own: warp()
vsyn.py score BOX: pairs along the true sheet, 200 and 400 voxels apart: share numbered apart, by zone; share of the true sheets' area that has a number"""
import sys, os, numpy as np
from scipy.ndimage import gaussian_filter
D = sys.argv[2]; NZ, NY, NX = 640, 960, 320; PIT = 32.; R0 = 1500.; H = 96; TAU = 2 * np.pi; F = [(110., 300., 95.), (530., 650., 95.)]   # folds: z, y, radius
def warp(z, y):   # box voxels -> (v along the sheet at rest, distance u at rest)
    for zc, yc, rad in F:
        dz, dy = z - zc, y - yc; q = np.hypot(dz, dy) / rad; a = np.where(q < 1, 2.0 * (1 - np.minimum(q, 1) ** 2) ** 2, 0); c, s = np.cos(a), np.sin(a); z, y = zc + c * dz - s * dy, yc + s * dz + c * dy
    t = np.clip((z - 220) / 200, 0, 1); return z, y + 2.75 * 200 * (t ** 3 * (10 - 15 * t + 6 * t * t) * .55 + t * .45) - 270
def inv(v, u):   # back again
    t = np.clip((v - 220) / 200, 0, 1); z, y = v, u - (2.75 * 200 * (t ** 3 * (10 - 15 * t + 6 * t * t) * .55 + t * .45) - 270)
    for zc, yc, rad in F[::-1]:
        dz, dy = z - zc, y - yc; q = np.hypot(dz, dy) / rad; a = -np.where(q < 1, 2.0 * (1 - np.minimum(q, 1) ** 2) ** 2, 0); c, s = np.cos(a), np.sin(a); z, y = zc + c * dz - s * dy, yc + s * dz + c * dy
    return z, y
def U(z, y, x): v, u = warp(z, y); return (R0 + u + .05 * (x - 160) + 6 * np.sin(x / 60.)) / PIT
if sys.argv[1] == "make":
    rng = np.random.default_rng(int(sys.argv[3]) if len(sys.argv) > 3 else 1); HARD = os.environ.get("HARD") == "1"; ev = lambda k, d: float(os.environ.get(k, d)); NS = ev("NOISE", .12 if HARD else .06); SLOW = ev("SLOW", .1 if HARD else 0); WRONG = ev("WRONG", .06 if HARD else 0); MISS = int(ev("MISS", 2 if HARD else 1)); EV = int(ev("EVERY", 2 if HARD else 3)); os.makedirs(D + "/t", exist_ok=True); L = ["# idx gz gy gx oz oy ox\n"]; k = 0; org = lambda n: [p for p in range(-60, n, 154) if p + 192 > 0]
    for z0 in org(NZ):
        for y0 in org(NY):
            for x0 in org(NX):
                g = np.meshgrid(z0 + 2 * np.arange(H) + .5, y0 + 2 * np.arange(H) + .5, x0 + 2 * np.arange(H) + .5, indexing="ij"); u = U(*g); band = np.exp(-(abs(u - np.rint(u)) / .15) ** 2); e = gaussian_filter(rng.normal(size=(H,) * 3), 3); f = u + NS * e / e.std()
                for _ in range(MISS * (k % EV == 0)):
                    c = rng.uniform(50, 142, 2); d = rng.uniform(15, 30); a = rng.uniform(0, TAU); dz, dy = d * np.cos(a), d * np.sin(a); zz, yy = g[0] - z0 - c[0], g[1] - y0 - c[1]; f = f + (np.arctan2(yy - dy, zz - dz) - np.arctan2(yy + dy, zz + dz)) / TAU
                if WRONG and rng.random() < WRONG: f = rng.uniform(.6, 1.5) * f + gaussian_filter(rng.normal(size=(H,) * 3), 12) * 60   # a tile that saw nothing right
                if SLOW: j = gaussian_filter(rng.normal(size=(H,) * 3), 16); f = f + SLOW * j / j.std()   # and slow error, .1 of a turn over 32 voxels
                s = rng.choice([-1, 1]); off = rng.uniform(-3, 3); p = s * f + off; p = p - np.rint(p.mean())
                with open(f"{D}/t/t{k:07d}.bin", "wb") as w: w.write(np.rint(p * 2048).clip(-32767, 32767).astype("i2").tobytes()); w.write((255 * band).astype("u1").tobytes()); w.write(np.ones(H ** 3, "u1").tobytes())
                L.append(f"{k}\t0\t0\t0\t{z0}\t{y0}\t{x0}\n"); k += 1
    open(D + "/t/tiles.tsv", "w").writelines(L); open(D + "/box.txt", "w").write(f"0 {NZ} 0 {NY} 0 {NX}\n{-R0} 160 {-R0} 160\n"); print(k, "tiles")
else:
    Z = np.load(D + "/v3.npz"); num, phi = Z["num"], Z["phi"] / 254.; rng = np.random.default_rng(5); n = 400000; z, y, x = rng.uniform(4, NZ - 4, n), rng.uniform(4, NY - 4, n), rng.uniform(4, NX - 4, n); u = U(z, y, x)
    v, w = warp(z, y); w -= (u - np.rint(u)) * PIT; z, y = inv(v, w); q = (z > 3) & (z < NZ - 3) & (y > 3) & (y < NY - 3); z, y, x, v, w = (a[q] for a in (z, y, x, v, w))   # points on the true sheets
    e = .5; a, b = inv(v + e, w), inv(v - e, w); ln = np.hypot(a[0] - b[0], a[1] - b[1]); lean = np.degrees(np.arccos(np.clip(abs(a[0] - b[0]) / ln, 0, 1))); fold = np.any([np.hypot(z - c[0], y - c[1]) < c[2] for c in F], 0); at = lambda z, y, x: (np.rint((z - .5) / 2).astype(int).clip(0, NZ // 2 - 1), np.rint((y - .5) / 2).astype(int).clip(0, NY // 2 - 1), np.rint((x - .5) / 2).astype(int).clip(0, NX // 2 - 1)); S = num[at(z, y, x)]; Ph = phi[at(z, y, x)]
    has = (S > -32768) & (abs(Ph) < .25); zone = {"all": np.ones(len(z), bool), "upright (under 30)": (lean < 30) & ~fold, "band (over 60)": (lean > 60) & ~fold, "folds": fold}
    for nm, m in zone.items():
        o = f"{nm}: {m.mean():.2f} of the points, with a surface {np.average(has[m], weights=ln[m]):.3f}"
        for dist in (200, 400):   # along the sheet: steps of v by the local length
            vv, zz, yy = v[m].copy(), z[m], y[m]; got = np.zeros(m.sum()); cur = (zz, yy); sg = rng.choice([-1, 1], m.sum())
            for _ in range(dist): d = inv(vv + .5 * sg, w[m]); c = inv(vv - .5 * sg, w[m]); l = np.hypot(d[0] - c[0], d[1] - c[1]); vv += sg / np.maximum(l, .2)
            cur = inv(vv, w[m]); inn = (cur[0] > 3) & (cur[0] < NZ - 3) & (cur[1] > 3) & (cur[1] < NY - 3) & has[m]; j = at(cur[0], cur[1], x[m]); S2 = num[j]; h2 = inn & (S2 > -32768) & (abs(phi[j]) < .25); o += f"; {dist}: wrong {(S2[h2] != S[m][h2]).mean():.4f} of {h2.sum()}"
        print(o)
