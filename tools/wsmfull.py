"""wsmfull.py ref1222 DIR OUT.npy UMB.txt                     the published field (turns, zarr v2) as S, and its centre line
wsmfull.py polar FIELD.i16|.f32 NZ NY NX UMB.txt SENSE OUT.npy [Z0]   a phase in half-resolution cells (uw sync's; Z0 its first cell) read on the polar grid: S = phase + SENSE x angle / 2 pi
wsmfull.py boxpolar BOX.f32 NZ NY NX UMB.txt SENSE OUT.npy         a box's phase (uw sync --umb none, or uw field --fine: no step at angle 0) on the grid; the box's z 0 at the grid's 616, UMB in box voxels
wsmfull.py polarbox S.npy NZ NY NX UMB.txt SENSE OUT.f32           back again: the phase in the box's half-resolution cells, for tools/wsmscore.py
wsmfull.py fibres ALL.afv OUT.npz                                 traced fibres of 1 mm and more, level-2 voxels, a point every 6 voxels
wsmfull.py score FIBRES.npz UMB.txt REF.npy ZA ZB [NAME=]S.npy...  the scores, level-2 z ZA <= z < ZB
The grid is the published field's: z 616 + 8 i (973), angle 2 pi j / 1024, radius 3 k (601), in level-2 voxels about the centre line. S has one value at a place (nan: none), grows outwards by one a
turn. Along a sheet S - SENSE x angle / 2 pi stays the same.
THE SCORES, fixed 2026-12-23 before any solve of ours was scored (as tools/unroll/geodrift.py and turncount.py define them):
  drift: pairs L voxels apart on one traced fibre (H, V). From one end the field's sheet is followed to the other end's ray; its distance from the fibre in voxels (120: none within that).
    `off`: over a quarter of the local wrap spacing, the spacing always read from REF. THE SCORE is the mean of H and V `off` at 480 voxels; lower is better.
  slip: the share of the same pairs over half a turn apart in the field's own turns (V200, H200 at 200 voxels).
  turns: along rays, the turns the field gains against REF's, p50 of 45-voxel windows, and the share of windows under .75 (lost) and over 1.25 (added). The score counts only while p50 is within .97 - 1.03
    and neither share grows by over 2 points against the baseline: a field that flattens does not drift.
  RADII=R0,R1 in the environment: points between these radii only (100,1675: without the core; 20,100: the core alone); the default 60,1675 is the score as first fixed.
  Errors: blocks of 256 voxels in z by a quarter of the circle, resampled.
"""
import sys, os, numpy as np
from scipy.ndimage import map_coordinates
Z0, DZ, NZ, NT, DR, NR = 616, 8, 973, 1024, 3., 601; TAU = 2 * np.pi
def polar(U):
    z = Z0 + DZ * np.arange(NZ); uy, ux = (np.interp(z, U[:, 0], U[:, k]) for k in (1, 2)); return z, uy, ux
def ref1222(d, out, u):
    import json, numcodecs
    J = json.load(open(d + "/field.json")); np.savetxt(u, np.array(J["umbilicus"]["zyx"]), fmt="%.2f"); N = np.full((NZ, NT, NR), -32768, np.int16); B, D = numcodecs.Blosc(), numcodecs.Delta(dtype="<i2")
    for i in range(16):
        for j in range(4):
            p = f"{d}/field.zarr/turns/{i}.{j}.0"
            if os.path.exists(p): N[i * 64:(i + 1) * 64, j * 256:(j + 1) * 256] = D.decode(np.frombuffer(B.decode(open(p, "rb").read()), "<i2")).reshape(64, 256, 601)[:NZ - i * 64]
    # the number stays along a sheet and steps by SENSE (-1 or 1) on passing angle 0: with SENSE x angle / 2 pi added it has one value at a place
    m = (N[:, 0] != -32768) & (N[:, -1] != -32768); st = np.median((N[:, 0].astype(int) - N[:, -1])[m]) / 256
    F = np.where(N == -32768, np.nan, N / np.float32(256)).astype(np.float32); F += np.float32(np.rint(st)) * (np.arange(NT, dtype=np.float32) / NT)[None, :, None]; np.save(out, F)
    print(f"the step on passing angle 0 is {st:+.2f} turns: SENSE {np.rint(st):+.0f}; valid {np.isfinite(F).mean():.3f}; S {np.nanmin(F):.1f} .. {np.nanmax(F):.1f}")
def to_polar(f, nz, ny, nx, u, sense, out, z0=0):
    nz, ny, nx, sense, z0 = int(nz), int(ny), int(nx), float(sense), int(z0); i16 = f.endswith(".i16"); P = np.memmap(f, np.int16 if i16 else np.float32, "r", shape=(nz, ny, nx)); z, uy, ux = polar(np.loadtxt(u))
    th = np.arange(NT) * TAU / NT; rho = DR * np.arange(NR); S = np.full((NZ, NT, NR), np.nan, np.float32)
    for i in range(NZ):
        k = int(round(z[i] / 2 - .25)) - z0
        if not 0 <= k < nz: continue
        y = np.rint((uy[i] + np.outer(np.sin(th), rho)) / 2 - .25).astype(int); x = np.rint((ux[i] + np.outer(np.cos(th), rho)) / 2 - .25).astype(int); ok = (y >= 0) & (y < ny) & (x >= 0) & (x < nx)
        v = np.array(P[k])[np.clip(y, 0, ny - 1), np.clip(x, 0, nx - 1)]; ok &= v != -32768 if i16 else np.isfinite(v); S[i] = np.where(ok, v / np.float32(128) if i16 else v, np.nan)
    d = np.diff(S[:, :, 20:], axis=2); g = np.nanmedian(d[::16, ::16])   # uw sync's common sign is free: S grows outwards
    if g < 0: S = -S
    print("median step outwards %+.4f turns a ring%s" % (g, ": sign turned" if g < 0 else ""))
    S += np.float32(sense) * (np.arange(NT, dtype=np.float32) / NT)[None, :, None]; np.save(out, S); print(f"{out}: valid {np.isfinite(S).mean():.3f}")
def half(j): return j - np.rint(j)   # turns of angle in -.5 .. .5
def boxpolar(f, nz, ny, nx, u, sense, out):
    n = [int(v) for v in (nz, ny, nx)]; P = np.fromfile(f, np.float32).reshape(n); U = np.loadtxt(u); z = DZ * np.arange(NZ); uy, ux = (np.interp(z, U[:, 0], U[:, k]) for k in (1, 2)); th = np.arange(NT) * TAU / NT; rho = DR * np.arange(NR); S = np.full((NZ, NT, NR), np.nan, np.float32)
    for i in range(min(NZ, (2 * n[0] - 1) // DZ + 1)):
        c = [np.full((NT, NR), z[i] / 2 - .25), (uy[i] + np.outer(np.sin(th), rho)) / 2 - .25, (ux[i] + np.outer(np.cos(th), rho)) / 2 - .25]; q = [np.clip(np.rint(v).astype(int), 0, m - 1) for v, m in zip(c, n)]; ok = np.all([(v > -.5) & (v < m - .5) for v, m in zip(c, n)], 0); S[i] = np.where(ok, P[tuple(q)], np.nan)
    if np.nanmedian(np.diff(S, axis=2)) < 0: S = -S; print("sign turned")
    S += np.float32(sense) * half(np.arange(NT, dtype=np.float32) / NT)[None, :, None]; np.save(out, S); print(f"{out}: valid {np.isfinite(S).mean():.4f}")
def polarbox(f, nz, ny, nx, u, sense, out):
    n = [int(v) for v in (nz, ny, nx)]; S = np.load(f, mmap_mode="r"); m = min(NZ, (2 * n[0] - 1) // DZ + 1); S = np.array(S[:m]); U = np.loadtxt(u); O = np.zeros(n, np.float32); Y, X = np.meshgrid(2 * np.arange(n[1]) + .5, 2 * np.arange(n[2]) + .5, indexing="ij")
    for k in range(n[0]):
        z = 2 * k + .5; uy, ux = (np.interp(z, U[:, 0], U[:, j]) for j in (1, 2)); r = np.hypot(Y - uy, X - ux) / DR; t = np.arctan2(Y - uy, X - ux) / TAU; q = [np.full(r.shape, min(int(round(z / DZ)), m - 1)), np.rint(t * NT).astype(int) % NT, np.minimum(r.astype(int), NR - 2)]   # (between rings only: a step from ray to ray is not smoothed)
        a, b, w = S[tuple(q)], S[q[0], q[1], q[2] + 1], r - q[2]; O[k] = np.where(np.isfinite(b), a + w * (b - a), a) - np.float32(sense) * half(np.where(q[1] == NT // 2, np.sign(t) * .4999, q[1] / NT))
    O.tofile(out); print(f"{out}: valid {np.isfinite(O).mean():.4f}")
def fibres(f, out):
    import sqlite3
    db = sqlite3.connect(f"file:{f}?mode=ro", uri=True); fam = dict(db.execute("select id, family from fibers")); P, off, fm = [], [0], []; cur = None; L = []
    def put():
        if not L: return
        q = (np.concatenate(L)[:, ::-1] - 1.5) / 4; t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        if t[-1] < 120: return
        s = np.arange(0, t[-1], 6.); P.append(np.stack([np.interp(s, t, q[:, i]) for i in range(3)], 1).astype(np.float32)); off.append(off[-1] + len(s)); fm.append(fam[cur])
    for k, s, b in db.execute("select fiber_id, first_segment, points from blocks order by fiber_id, first_segment"):
        if k != cur: put(); cur, L = k, []
        L.append(np.frombuffer(b, "<f8").reshape(-1, 3))
    put(); P = np.concatenate(P); np.savez(out, pts=P, off=np.array(off), fam=np.array(fm)); print(len(fm), "fibres,", len(P), "points, H", fm.count("H"), "V", fm.count("V"), "z", P[:, 0].min(), P[:, 0].max())
def at(V, z, th, r):   # V [nz][NT + 1][NR]: linear, the last angle the first again
    return map_coordinates(V, [z, np.mod(th, TAU) / TAU * NT, np.clip(r / DR, 0, NR - 1.001)], order=1, mode="nearest")
def slab(f, i0, i1, sense): S = np.array(np.load(f, mmap_mode="r")[i0:i1]); return np.concatenate([S, S[:, :1] ], 1)   # (single valued: the seam is no step)
def score(fz, u, ref, za, zb, items, M=30000, SENSE=-1):
    za, zb = int(za), int(zb); i0, i1 = max(0, (za - Z0) // DZ), min(NZ, -(-(zb - Z0) // DZ) + 1); U = np.loadtxt(u); F = np.load(fz); rng = np.random.default_rng(1); P = F["pts"]; cid = np.repeat(np.arange(len(F["off"]) - 1), np.diff(F["off"])); fam = F["fam"][cid]
    lo, hi = max(za, Z0), min(zb, Z0 + DZ * (i1 - 1)); R = slab(ref, i0, i1, SENSE); g = np.gradient(np.nan_to_num(R), DR, axis=2); zi = lambda z: (z - Z0) / DZ - i0
    uy, ux = (np.interp(P[:, 0], U[:, 0], U[:, k]) for k in (1, 2)); th = np.arctan2(P[:, 1] - uy, P[:, 2] - ux); r = np.hypot(P[:, 1] - uy, P[:, 2] - ux); st = np.diff(th); st -= TAU * np.rint(st / TAU); TH = np.r_[0, np.cumsum(st)] + th[0]   # (unwrapped along each fibre)
    R0, R1 = map(float, os.environ.get("RADII", "60,%g" % (DR * (NR - 1) - 125)).split(",")); ok = (P[:, 0] >= lo) & (P[:, 0] < hi) & (r > R0) & (r < R1); gs = np.zeros(len(P)); gs[ok] = at(g, zi(P[ok, 0]), th[ok], r[ok]); cs = np.r_[0, np.cumsum(gs)]; J = []; OFF = np.arange(-120, 121, 3.)
    for f in "HV":
        for L in (20, 33, 80):
            i = np.arange(len(P) - L); i = i[(cid[i] == cid[i + L]) & (fam[i] == f) & ok[i] & ok[i + L]]
            if len(i) < 200: continue
            i = rng.choice(i, min(M, len(i)), replace=False); J.append((f, L, i, 1 / np.maximum((cs[i + L + 1] - cs[i]) / (L + 1), 1e-3)))
    def bs(o, i):   # blocks resampled
        b = (P[i, 0] // 256).astype(int) * 4 + (np.mod(th[i], TAU) / TAU * 4).astype(int); q, k = np.unique(b, return_inverse=True); s, n = np.bincount(k, o), np.bincount(k); w = rng.integers(0, len(q), (300, len(q))); return (s[w].sum(1) / n[w].sum(1))
    print(f"z {lo:.0f} .. {hi:.0f}; pairs " + ", ".join(f"{f}{6 * L} {len(i)}" for f, L, i, _ in J)); dr = np.diff(R, axis=2); W = 15; k0 = 20
    def win(D): n = (D.shape[2] - k0) // W; D = D[:, :, k0:k0 + n * W].reshape(*D.shape[:2], n, W); return D.sum(3)
    T0 = win(dr); rc = DR * (k0 + W * (np.arange(T0.shape[2]) + .5)); T0[:, :, (rc < R0) | (rc > R1)] = np.nan; pair = []; ed = os.environ.get("EDGE", "data/umb/edge.npy")
    if os.path.exists(ed): E = np.load(ed)[i0:i1]; E = np.concatenate([E, E[:, :1]], 1)[:, :, None]; out_ = rc[None, None] + DR * W / 2 > E; print(f"windows beyond the scroll's edge (EDGE: from the CT), left out: {(out_ & (T0 > .5)).sum() / (T0 > .5).sum():.3f}"); T0 = np.where(out_, np.nan, T0)   # out there both fields are only extended and agree by construction
    else: print("EDGE: no file; windows beyond the scroll's edge are COUNTED: shares too low")
    zb_ = ((np.arange(T0.shape[0]) * DZ) // 256)[:, None] * 4 + np.arange(T0.shape[1])[None] * 4 // T0.shape[1]; nq = int(zb_.max()) + 1; prng = np.random.default_rng(7); WT = prng.integers(0, nq, (300, nq))
    for it in items:
        nm, _, f = it.rpartition("="); S = slab(f, i0, i1, SENSE); T = win(np.diff(S, axis=2)); m = np.isfinite(T) & np.isfinite(T0) & (T0 > .5) ; q = (T[m] / T0[m]); q = q[np.isfinite(q)]; o_ = {}; txt = []
        qq = np.where(m, T / np.where(m, T0, 1), 1); cnt = lambda x: np.bincount(zb_.ravel(), x.sum(2).ravel().astype(float), nq); rec = [cnt(m), cnt(m & (qq < .75)), cnt(m & (qq > 1.25))]; mr = m & ~((rc > 285) & (rc < 375)); rin = [cnt(mr), cnt(mr & (qq < .75)), cnt(mr & (qq > 1.25))]; pr = lambda i: ((P[i, 0] - lo) // 256).astype(int) * 4 + (np.mod(th[i], TAU) / TAU * 4).astype(int).clip(0, 3)
        for fa, L, i, sp in J:
            j = i + L; a_ = at(S, zi(P[i, 0]), th[i], r[i]); lv = a_ + SENSE * (TH[j] - TH[i]) / TAU; v0 = at(S, zi(P[j, 0]), th[j], r[j]); d = np.abs(v0 - lv); slip = np.where(np.isfinite(d), d, 9) > .5
            v = at(S, np.repeat(zi(P[j, 0]), len(OFF)), np.repeat(th[j], len(OFF)), (r[j][:, None] + OFF).ravel()).reshape(len(j), -1) - lv[:, None]
            with np.errstate(all="ignore"): x = (v[:, 1:] * v[:, :-1] <= 0) & (np.abs(v[:, 1:] - v[:, :-1]) < .9); t = np.where(x, OFF[:-1] + 3 * v[:, :-1] / np.where(v[:, :-1] == v[:, 1:], 1, v[:, :-1] - v[:, 1:]), 120.)
            e = np.nanmin(np.abs(np.nan_to_num(t, nan=120.)), 1); off = e > sp / 4; o_[fa, L] = (off.mean(), slip.mean(), bs(off, i), np.median(e)); rec += [np.bincount(pr(i), minlength=nq)[:nq].astype(float), np.bincount(pr(i), off, nq)[:nq]] if L == 80 else []; txt.append(f"{fa}{6 * L} off {off.mean():.3f} p50 {np.median(e):4.1f} slip {slip.mean():.3f}")
        s = np.mean([o_[k, 80][0] for k in "HV" if (k, 80) in o_]); e = np.std(np.mean([o_[k, 80][2] for k in "HV" if (k, 80) in o_], 0))
        print(f"{nm or os.path.basename(f):12s} SCORE {s:.4f} +- {e:.4f} | " + "; ".join(txt) + f" | turns p50 {np.median(q):.3f} lost {(q < .75).mean():.3f} added {(q > 1.25).mean():.3f} | valid {np.isfinite(S).mean():.3f}", flush=True)
        def tot(w): a = [x[w].sum(-1) for x in rec]; return a[1] / a[0], a[2] / a[0], np.mean([a[k + 1] / np.maximum(a[k], 1) for k in range(3, len(a), 2)], 0)
        def tr(w): a = [x[w].sum(-1) for x in rin]; return (a[1] + a[2]) / a[0]
        pair.append((nm, tot(np.arange(nq)) + (tr(np.arange(nq)),), tot(WT) + (tr(WT),)))
    for nm, a, b in pair:   # paired: the same blocks (256 voxels of z by a quarter turn) drawn for all, 300 times
        a0, b0 = pair[0][1:]; f = lambda x: (x[0], x[1], x[0] + x[1], x[3], x[2]); print(f"  {nm:10s} " + "  ".join(f"{l} {u:.4f} +- {v.std():.4f}" + ("" if nm == pair[0][0] else f" (diff {u - u0:+.4f} +- {(v - v0).std():.4f})") for l, u, v, u0, v0 in zip(("lost", "added", "lost+added", "without r 285-375", "SCORE"), f(a), f(b), f(a0), f(b0))), flush=True)
def main():
    c, a = sys.argv[1], sys.argv[2:]
    if c == "score": score(a[0], a[1], a[2], a[3], a[4], a[5:])
    else: {"ref1222": ref1222, "polar": to_polar, "boxpolar": boxpolar, "polarbox": polarbox, "fibres": fibres}[c](*a)
main()
