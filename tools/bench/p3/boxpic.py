"""boxpic.py CT.u8 BOXES ARM SEED OUT: the slab's judging boxes in pictures, version 1 beside an arm, places drawn, none chosen (docs/wsm.md, "Paris 3 again").
OUT-cut.png: three of the eight boxes, a square of 512 voxels of cross-section at a drawn height: plain CT | version 1's sheets | the arm's. OUT-flat.png: in the same boxes, a drawn place on papyrus where both have a surface within 4 voxels: that sheet laid flat (400 along the scroll, 560 across, voxels) by version 1's number and by the arm's number, one above the other; the CT's mean over 5 voxels across; purple: no surface there; red: a seam (two neighbours of one number over 5 voxels apart in depth and another number between them); blue-green: the surface runs through air (the mean over about 7 voxels under 80)"""
import sys, numpy as np; from PIL import Image; from scipy.ndimage import map_coordinates, gaussian_filter
CT, BB, ARM, seed, OUT = sys.argv[1:6]; S, O = (640, 6208, 9152), np.array((11944, 2688, 704)); ct = np.memmap(CT, "u1", "r", shape=S); rng = np.random.default_rng(int(seed)); BX = [f"{BB}{i}" for i in sorted(rng.choice(8, int(sys.argv[6]) if len(sys.argv) > 6 else 3, replace=False))]; cuts, flats, AREA, SEAM = [], [], {}, {}
def field(D, a): q = np.load(f"{D}/f-{a}.npz"); n = q["num"].astype("f4"); return np.where(n > -32768, n + q["phi"] / 254., np.nan)
def at(F, P):   # the count at box points, by the nearest cell and its slope left out (cells of 2)
    i = np.floor(np.asarray(P) / 2).astype(int); g = np.all([(q >= 0) & (q < s) for q, s in zip(i, F.shape)], 0); i = [np.clip(q, 0, s - 1) for q, s in zip(i, F.shape)]; return np.where(g, F[tuple(i)], np.nan)
g = np.arange(-60, 60.5, 1.)
def cross(F, P, V, lvl=None):   # heights along V where the count passes lvl (None: any whole number)
    v = at(F, P[:, None] + V[:, None] * g); L = np.round(v[len(g) // 2]) if lvl is None else lvl; w = v - L; k = (w[:-1] * w[1:] <= 0) & (abs(w[:-1] - w[1:]) < .9); return g[:-1][k], L
for D in BX:
    b = np.array([int(v) for v in open(D + "/box.txt").read().split()[:6]]); lo = b[::2] - O; C = np.asarray(ct[lo[0]:lo[0] + b[1] - b[0], lo[1]:lo[1] + b[3] - b[2], lo[2]:lo[2] + b[5] - b[4]]); F = {a: field(D, a) for a in ("old", ARM)}
    z = int(rng.integers(100, C.shape[0] - 100)); y, x = (C.shape[1] - 512) // 2, (C.shape[2] - 512) // 2; im = np.repeat(np.clip(C[z, y:y + 512, x:x + 512] * 1.3, 0, 255).astype("u1")[..., None], 3, 2); row = [im]
    G = np.meshgrid([z + .5], np.arange(512) + y + .5, np.arange(512) + x + .5, indexing="ij")
    for a, c in (("old", (255, 170, 0)), (ARM, (60, 220, 255))):
        v = np.floor(at(F[a], [q[0] for q in G])); e = np.zeros(v.shape, bool); e[:-1] |= abs(np.diff(v, axis=0)) == 1; e[:, :-1] |= abs(np.diff(v, axis=1)) == 1; q = im.copy(); q[e] = c; row.append(q)
    cuts.append(np.concatenate([np.pad(q, ((4, 4), (4, 4), (0, 0)), constant_values=128) for q in row], 1)); sm = gaussian_filter(C.astype("f4"), 1.5); T = 0
    while T < 4000:
        T += 1; P = np.array([rng.uniform(210, C.shape[0] - 210), rng.uniform(200, C.shape[1] - 200), rng.uniform(200, C.shape[2] - 200)])
        if sm[tuple(P.astype(int))] < 95: continue
        Q = P[:, None] + np.stack(np.meshgrid(*[np.arange(-12, 13, 4.)] * 3, indexing="ij")).reshape(3, -1); v = at(F[ARM], Q); k = np.isfinite(v)
        if k.sum() < 200: continue
        A = np.c_[(Q - P[:, None]).T[k], np.ones(k.sum())]; N = np.linalg.lstsq(A, v[k], rcond=None)[0][:3]; L = np.linalg.norm(N)
        if L < .02 or L > .2: continue
        N /= L; h, l1 = cross(F[ARM], P, N); h0, l0 = cross(F["old"], P, N)
        if not (len(h) and len(h0)): continue
        i, j = np.unravel_index(abs(h[:, None] - h0[None]).argmin(), (len(h), len(h0)))
        if abs(h[i] - h0[j]) > 4 or abs(h[i]) > 8: continue
        break
    else: print(D, "no place"); continue
    U = np.array([1., 0, 0]) - N[0] * N; U /= np.linalg.norm(U); W = np.cross(U, N); W /= np.linalg.norm(W); uu, ww = np.arange(-200, 200, 4), np.arange(-280, 280, 4); tilt = np.degrees(np.arcsin(abs(N[0]))); two = []
    for a, L, st in (("old", l0, h0[j]), (ARM, l1, h[i])):
        H = np.full((len(uu), len(ww)), np.nan); tried = {}; c0 = (len(uu) // 2, len(ww) // 2); q = [(c0, st)]; why = np.zeros(H.shape, int)
        while q:   # outward from the place, each step the crossing of the same number nearest to its neighbour's height; a cell is tried again from every neighbour that has one
            nq = []
            for (r, s), hh in q:
                if np.isfinite(H[r, s]): continue
                Pt = P + U * uu[r] + W * ww[s] + N * hh; c, _ = cross(F[a], Pt, N, L); k = c[abs(c) < 14] if len(c) else c
                if not len(k): v = at(F[a], Pt[:, None] + N[:, None] * np.arange(-8, 9.)); v = v[np.isfinite(v)]; why[r, s] = 1 if len(v) < 9 else 2; continue   # 1: no number there; 2: another sheet's
                hh = hh + k[abs(k).argmin()]; H[r, s] = hh
                for dr, ds in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                    rr, ss = r + dr, s + ds
                    if 0 <= rr < len(uu) and 0 <= ss < len(ww) and not np.isfinite(H[rr, ss]) and tried.get((rr, ss), 0) < 8: tried[rr, ss] = tried.get((rr, ss), 0) + 1; nq.append(((rr, ss), hh))
            q = nq
        sm_ = np.zeros(H.shape, bool); kinds = [0, 0]   # seams: two neighbours of the one number over 5 voxels apart in depth, another number between them; is the number at both depths (the sheet's number twice), or does the count step there?
        for (i0, j0) in ((1, 0), (0, 1)):
            d_ = abs(H[i0:, j0:] - H[:H.shape[0] - i0, :H.shape[1] - j0]) > 5
            for r, s in np.argwhere(d_):
                X0, X1 = (P + U * uu[r + i] + W * ww[s + j] + N * H[r + i, s + j] for i, j in ((0, 0), (i0, j0))); v = at(F[a], X0[:, None] + (X1 - X0)[:, None] * np.linspace(.15, .85, 9)); far = np.nanmax(abs(v - L)) if np.isfinite(v).any() else 9
                if far < .4: continue   # steep, but unbroken: the count stays the sheet's on the way
                c, _ = cross(F[a], P + U * uu[r + i0] + W * ww[s + j0] + N * H[r, s], N, L); kinds[0 if len(c) and abs(c).min() < 3 else 1] += 1; sm_[r, s] = sm_[r + i0, s + j0] = True
        AREA[a] = AREA.get(a, 0) + np.isfinite(H).sum() * 16 * 9.362e-4 ** 2; SEAM[a] = SEAM.get(a, 0) + np.array(kinds); print("   ", "version 1" if a == "old" else a, "seams, mm: the number at both depths %.2f, a step of the count %.2f" % tuple(k * 4 * 9.362e-3 for k in kinds))
        ms = ~np.isfinite(H); print("   ", "version 1" if a == "old" else a, "missing: no number %.3f, another sheet's %.3f, not reached %.3f" % tuple((ms & (why == i)).mean() for i in (1, 2, 0)))
        K = np.meshgrid(np.arange(400) / 4, np.arange(560) / 4, indexing="ij"); bad = map_coordinates((~np.isfinite(H)).astype("f4"), K, order=1, mode="nearest") > .01; hh = map_coordinates(np.nan_to_num(H), K, order=1, mode="nearest"); X = P[:, None, None] + U[:, None, None] * (K[0] * 4 - 200) + W[:, None, None] * (K[1] * 4 - 280); I = 0
        for e in range(-2, 3): I = I + map_coordinates(C.astype("f4"), X + N[:, None, None] * (hh + e), order=1, cval=0) / 5
        air = gaussian_filter(I, 3) < 80; out = np.any([(X[d] < 0) | (X[d] >= C.shape[d]) for d in range(3)], 0); J = np.repeat(np.clip(I * 1.5, 0, 255).astype("u1")[..., None], 3, 2); J[air] = (0, 60, 70); J[bad] = (60, 0, 90); J[map_coordinates(sm_.astype("f4"), K, order=0, mode="nearest") > .5] = (230, 40, 40); J[out] = 0; k = ~bad & ~out & ~air; print(D, "tilt %.0f" % tilt, "version 1" if a == "old" else a, "surface on papyrus %.3f, in air (cut away) %.3f" % (k.sum() / (~out).sum(), (air & ~bad & ~out).sum() / (~out).sum())); two.append(np.pad(J, ((4, 4), (4, 4), (0, 0)), constant_values=128))
    flats.append(np.concatenate(two))
Image.fromarray(np.concatenate(cuts)).save(OUT + "-cut.png"); Image.fromarray(np.concatenate(flats, 1)).save(OUT + "-flat.png"); print("boxes", BX)
[print("all", len(BX), "boxes,", a, "%.2f cm2 followed, seams %.1f mm (%.1f with the number at both depths), %.2f mm a cm2" % (AREA[a], SEAM[a].sum() * .037448, SEAM[a][0] * .037448, SEAM[a].sum() * .037448 / AREA[a])) for a in AREA]
