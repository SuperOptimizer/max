"""slabjudge.py DIR CT.u8 N.uwn NZ,NY,NX OZ,OY,OX UMB.txt cut Z0,Z1 SEED PASS... | field NAME PREFIX | old J.x...: PHercParis3's hard slab (docs/wsm.md, "Paris 3 again", step 2) in eight boxes of 480 x 640 x 640 drawn over its papyrus.
cut: the CT, the sheet directions, and spacing planes made from v3's own tiles of the PASSes (named fit-*, since faults.py reads them so; not ufsm's). field: `uw vote`'s whole-slab field in the boxes. old: version 1's sheet crossings (uw join's files), as a list (old.npy) and as a field f-old.npz: along a ray the number runs evenly between neighbouring crossings one turn and under 60 voxels apart, else none"""
import sys, os, glob, numpy as np
from multiprocessing import Pool
J, CT, NF = sys.argv[1:4]; S, O = (tuple(int(v) for v in a.split(",")) for a in sys.argv[4:6]); U = np.loadtxt(sys.argv[6]); w = sys.argv[7]; A = sys.argv[8:]; B = (480, 640, 640); h = tuple(v // 2 for v in S)
def org(): return [np.array([int(v) for v in open(f"{J}/k{i}/box.txt").read().split()[:6]])[::2] - O for i in range(8)]   # in the slab's frame
def tile(a):
    p, q = a; b = np.fromfile(p, "u1"); m = 64 if len(b) == 4 * 64 ** 3 else 96; ph = b[:2 * m ** 3].view("i2").reshape(m, m, m).astype("f4") / 2048; g = np.sqrt(sum(np.gradient(ph, axis=k) ** 2 for k in range(3))) / 2; pp = b[3 * m ** 3:].reshape(m, m, m) > 0; u = pp * (g < .3); r = lambda v: v[:m // 8 * 8, :m // 8 * 8, :m // 8 * 8].reshape(m // 8, 8, m // 8, 8, m // 8, 8).sum((1, 3, 5)); return np.array([int(v) // 16 for v in q]), r(u * g), r(u * 1.)
if w == "cut":
    z0, z1 = (int(v) for v in A[0].split(",")); rng = np.random.default_rng(int(A[1])); f = open(NF, "rb"); H = f.readline().split(); V = np.frombuffer(f.read(), "u1").reshape(int(H[2]), 4, int(H[4]), int(H[5])); ct = np.memmap(CT, "u1", "r", shape=S); pap = (V[:, 0] > 0) & (V[:, 2] > 127); got = []; av = [np.array([int(v) for v in open(f).read().split()[:6]])[::2] - O for f in os.environ.get("AVOID", "").split()]; z = (z0 + z1 - B[0]) // 2 // 8 * 8 - O[0]   # AVOID: box.txt files of boxes not to be drawn over
    for t in range(200000):
        y, x = 8 * rng.integers(0, (S[1] - B[1]) // 8 + 1), 8 * rng.integers(0, (S[2] - B[2]) // 8 + 1); c = pap[(z + 240) // 8, y // 4:(y + 640) // 4, x // 4:(x + 640) // 4].mean()
        if c < .3 or rng.random() > c or any(abs(y - q[1]) < 640 and abs(x - q[2]) < 640 for q in [*got, *av]): continue
        got.append((z, y, x))
        if len(got) == 8: break
    print("boxes, scan voxels", [tuple(int(a + b) for a, b in zip(q, O)) for q in got], flush=True); n = tuple(v // 16 + 9 for v in S); den, wt = np.zeros(n, "f4"), np.zeros(n, "f4")
    L = [(f"{J}/{p}/t{int(q[0]):07d}.bin", q[4:7]) for p in A[2:] for l in open(glob.glob(f"{J}/{p}/tiles*.tsv")[0]) if l[0].isdigit() for q in [l.split()]]; L = [(p, [int(v) for v in q]) for p, q in L if os.path.exists(p)]
    with Pool(32) as P:
        for o, a, b in P.imap_unordered(tile, L, 16): e = tuple(slice(v, v + b.shape[0]) for v in o); den[e] += a; wt[e] += b
    from scipy.ndimage import uniform_filter
    den = uniform_filter(den, 3) / np.maximum(uniform_filter(wt, 3), 1e-3); sp = np.where(den > 1e-3, np.clip(4 * 3 ** -.5 / np.maximum(den, 1e-3), 0, 255), 0).astype("u1"); print("tiles", len(L), "spacing 10 50 90 %, voxels", (np.percentile(sp[sp > 0], [10, 50, 90]) / (4 * 3 ** -.5)).round(1), flush=True)
    for i, (z, y, x) in enumerate(got):
        d = f"{J}/k{i}"; os.makedirs(d, exist_ok=True); ct[z:z + B[0], y:y + B[1], x:x + B[2]].tofile(d + "/ct.u8"); np.save(d + "/norm.npy", V[z // 8:(z + B[0]) // 8, :, y // 4:(y + B[1]) // 4, x // 4:(x + B[2]) // 4]); g = np.meshgrid(*[(np.arange(m // 2) * 2 + a) // 16 for a, m in zip((z, y, x), B)], indexing="ij"); sp[tuple(g)].tofile(d + "/fit-sp.u8")
        c = [np.interp(v, U[:, 0], U[:, j]) for v in (z + O[0], z + O[0] + B[0]) for j in (1, 2)]; open(d + "/box.txt", "w").write(" ".join(f"{a + b} {a + b + m}" for a, b, m in zip((z, y, x), O, B)) + "\n" + " ".join(f"{v:.2f}" for v in c) + "\n")
        for t, v in (("t1", 85), ("t2", 85), ("t3", 128), ("t4", 128), ("t5", 128)): np.full(tuple(m // 2 for m in B), v, "u1").tofile(f"{d}/fit-{t}.u8")
elif w == "field":
    nm, p = A; R = {k: np.memmap(f"{p}.{e}", t, "r", shape=h) for k, e, t in (("num", "num.i16", "i2"), ("phi", "phi.i8", "i1"), ("coh", "coh.u8", "u1"))}
    for i, (z, y, x) in enumerate(org()):
        D = {k: np.array(v[z // 2:z // 2 + B[0] // 2, y // 2:y // 2 + 320, x // 2:x // 2 + 320]) for k, v in R.items()}; zz = z + O[0] + 2 * np.arange(B[0] // 2) + 1.; cy, cx = (np.interp(zz, U[:, 0], U[:, j]) for j in (1, 2)); X = x + O[2]; Y = y + O[1]; F = D["num"] > -32768
        if X < cx.max() and ((cy > Y - 2) & (cy < Y + 642)).any():   # the count's cut behind the centre line runs through the box: closed again
            T = np.where(F, D["num"] + D["phi"] / 254., np.nan); q = np.clip(((cy - Y) / 2).astype(int), 1, 318); a = np.arange(B[0] // 2); lf = (X + 2 * np.arange(320) + 1.)[None] < cx[:, None]; d = np.rint(np.nanmedian(np.where(lf, T[a, q + 1] - T[a, q - 1], np.nan))); up = ((Y + 2 * np.arange(320) + 1.)[None] < cy[:, None])[:, :, None] & lf[:, None, :]; D["num"] = np.where(F & up, D["num"] + int(d), D["num"]).astype("i2"); print(nm, "box", i, "cut closed by", d)
        np.savez(f"{J}/k{i}/f-{nm}.npz", **D)
else:
    Q = org(); L = [[] for _ in Q]
    for fn in A:
        f = open(fn, "rb"); H = f.readline().split(); z0, nz, nt = map(int, H[1:4]); Rr = np.fromfile(f, "i8", nz * nt + 1); m = int(Rr[-1]); r = np.fromfile(f, "f4", m); no = np.fromfile(f, "i4", m); print(fn, z0, nz, nt, m, flush=True)
        for q in range(nz):
            z = z0 + 8 * q
            if q < 4 and fn != A[0]: continue
            I = [i for i, o in enumerate(Q) if o[0] + O[0] <= z < o[0] + O[0] + B[0]]
            if not I: continue
            a, b = Rr[q * nt], Rr[(q + 1) * nt]; t = np.repeat(np.arange(nt), np.diff(Rr[q * nt:(q + 1) * nt + 1])); th = 2 * np.pi * t / nt; cy, cx = (np.interp(z, U[:, 0], U[:, c]) for c in (1, 2)); y, x = cy + r[a:b] * np.sin(th), cx + r[a:b] * np.cos(th)
            for i in I: o = Q[i] + O; g = (y >= o[1] - 70) & (y < o[1] + B[1] + 70) & (x >= o[2] - 70) & (x < o[2] + B[2] + 70); L[i].append(np.column_stack([np.full(g.sum(), z), y[g], x[g], no[a:b][g], t[g], r[a:b][g]]))
    for i, o in enumerate(Q):
        P = np.concatenate(L[i]).astype("f4"); lo = o + O; g = ((P[:, 1:3] >= lo[1:]) & (P[:, 1:3] < lo[1:] + 640)).all(1); np.save(f"{J}/k{i}/old.npy", P[g, :5]); F = np.full((B[0] // 2, 320, 320), np.nan, "f4"); Pz = {z: P[P[:, 0] == z] for z in np.unique(P[:, 0])}; zs = np.array(sorted(Pz)); PL = {}
        for a in range(B[0] // 2):
            zc = lo[0] + 2 * a + 1.; z = zs[abs(zs - zc).argmin()]
            if abs(z - zc) > 5: continue
            if z not in PL:   # the number on rays (3072 a turn) and radii of 2 voxels
                q = Pz[z]; q = q[np.lexsort((q[:, 5], q[:, 4]))]; u, v = q[:-1], q[1:]; k = (u[:, 4] == v[:, 4]) & (abs(u[:, 3] - v[:, 3]) == 1) & (v[:, 5] - u[:, 5] < 60); u, v = u[k], v[k]; r0 = q[:, 5].min() // 2; M = np.full((3073, int(q[:, 5].max() // 2 - r0) + 3), np.nan, "f4"); ra = np.ceil(u[:, 5] / 2).astype(int)
                for e in range(31): rr = ra + e; k = rr * 2 <= v[:, 5]; w_ = (rr * 2 - u[:, 5]) / np.maximum(v[:, 5] - u[:, 5], 1e-6); M[u[k, 4].astype(int), (rr - int(r0))[k]] = (u[:, 3] * (1 - w_) + v[:, 3] * w_)[k]
                M[3072] = M[0]; PL = {z: (M, r0)}
            M, r0 = PL[z]; cy, cx = (np.interp(zc, U[:, 0], U[:, c]) for c in (1, 2)); yy, xx = np.meshgrid(lo[1] + 2 * np.arange(320) + 1. - cy, lo[2] + 2 * np.arange(320) + 1. - cx, indexing="ij"); tt = (np.arctan2(yy, xx) / (2 * np.pi) % 1) * 3072; rr = np.hypot(yy, xx) / 2 - r0; t_ = tt.astype(int); ft = tt - t_; ir = np.clip(np.rint(rr).astype(int), 0, M.shape[1] - 1); g = (rr > 0) & (rr < M.shape[1] - 1); a_, b_ = M[t_, ir], M[t_ + 1, ir]
            c_ = np.where(abs(a_ - b_) < .6, a_ * (1 - ft) + b_ * ft, np.where(ft < .5, a_, b_)); c_ = np.where(np.isfinite(c_), c_, np.where(np.isfinite(a_) & (ft < .5), a_, np.where(np.isfinite(b_) & (ft >= .5), b_, np.nan))); F[a] = np.where(g, c_, np.nan)
        n = np.where(np.isfinite(F), np.rint(np.nan_to_num(F)), -32768).astype("i2"); np.savez(f"{J}/k{i}/f-old.npz", num=n, phi=np.where(np.isfinite(F), np.rint((np.nan_to_num(F) - n) * 254), 0).astype("i1"), coh=np.where(np.isfinite(F), 255, 0).astype("u1")); print("box", i, len(P), "crossings; cells with a number", np.isfinite(F).mean().round(3), flush=True)
