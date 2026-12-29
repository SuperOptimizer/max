"""slab.py FIELD.npy ZA NORM.f32|- UMB FITZARR SHEETDIR OUT [NAME=OTHER.npy ...]
the one-slab gate of docs/unroll.md for PHercParis3 (rule fixed there first). FIELD: S on the polar grid (UW_GRID of the solve: NT, NR from its shape; z ZA + 8 i, r 3 k). S = phase + SENSE angle / 2 pi, SENSE -1.
Needs only numpy and `uw box` (env UW). R0, R1: the radii counted."""
import sys, os, glob, struct, zlib, subprocess, numpy as np
f, za, norm, umb, fit, shd, out = sys.argv[1:8]; za = int(za); UW = os.environ.get("UW", "./uw"); R0, R1 = 100, 5400; TAU = 2 * np.pi; SENSE = -1
items = [("sheets", f)] + [tuple(a.split("=")) for a in sys.argv[8:]]; FS = {k: np.load(v, mmap_mode="r") for k, v in items}; NZ, NT, NR = FS["sheets"].shape; U = np.loadtxt(umb); rng = np.random.default_rng(1)
cen = lambda z: (np.interp(z, U[:, 0], U[:, 1]), np.interp(z, U[:, 0], U[:, 2])); r = 3. * np.arange(NR); th = TAU * np.arange(NT) / NT
# turns along rays against the winding density of the fit field
rows = list(range(2, NZ - 2, 8)); tmp = out + ".box"; REF = np.full((len(rows), NT, NR), np.nan, np.float32); MAT = np.zeros((len(rows), NT, NR), bool)
for i, q in enumerate(rows):
    z = za + 8 * q; P = {}
    for k in ("sp", "t1", "t2", "t5"):
        subprocess.run([UW, "box", f"{fit}/{k}", str(z // 2), "0", "0", "1", "5301", "5301", tmp], check=True, stdout=subprocess.DEVNULL); P[k] = np.fromfile(tmp, np.uint8).reshape(5301, 5301)
    cy, cx = cen(z); y = np.rint((cy + r * np.sin(th)[:, None]) / 2).astype(int); x = np.rint((cx + r * np.cos(th)[:, None]) / 2).astype(int); ok = (y >= 0) & (x >= 0) & (y < 5301) & (x < 5301); y, x = y.clip(0, 5300), x.clip(0, 5300)
    s = P["sp"][y, x].astype(np.float32); c, d = np.cos(th)[:, None], np.sin(th)[:, None]; g = lambda k: P[k][y, x] / np.float32(255)
    nr = np.sqrt(np.clip(d * d * g("t1") + c * c * g("t2") + 2 * c * d * (g("t5") - .5), 0, 1))   # |normal x ray| in three dimensions: the planes are zz yy xx zy zx yx (tens.py), not as their README says
    m = ok & (s > 0); REF[i] = np.where(m, 4 / np.maximum(s, 1) * nr, np.nan); MAT[i] = m
os.remove(tmp)
def win(D, W, how): n = (D.shape[2] - 34) // W; return how(D[:, :, 34:34 + n * W].reshape(*D.shape[:2], n, W), 3)
rc = lambda n, W: 3. * (34 + W * (np.arange(n) + .5)); lost = {}
for nm, F in FS.items():
    D = np.diff(np.stack([F[q] for q in rows]), axis=2); txt = []
    for W in (15, 30):
        T0 = 3 * win(REF[:, :, :-1], W, np.sum); T = win(D, W, np.sum); rr = rc(T.shape[2], W); m = np.isfinite(T0) & (T0 > .5) & (rr > R0) & (rr < R1); q = np.where(np.isfinite(T), T, 0)[m] / T0[m]; med = np.median(q)
        txt.append(f"{3 * W} voxels: {m.sum()} windows, p50 {med:.3f} lost {(q < .75).mean():.3f} added {(q > 1.25).mean():.3f} (over the median: {(q < .75 * med).mean():.3f} / {(q > 1.25 * med).mean():.3f}), none {np.mean(~np.isfinite(T)[m]):.3f}")
        if W == 15:
            lost[nm] = (np.where(m, np.where(np.isfinite(T), T, 0) / np.where(m, T0, 1), np.nan)); R = np.broadcast_to(rr, m.shape)[m]
            txt.append("by radius " + " ".join(f"{a}-{b}: {(q[(R >= a) & (R < b)] < .75).mean():.2f}/{(q[(R >= a) & (R < b)] > 1.25).mean():.2f}" for a, b in ((100, 500), (500, 1000), (1000, 2000), (2000, 3000), (3000, 4000), (4000, 5400)) if ((R >= a) & (R < b)).sum() > 50))
    a = [np.nanmean(x) for x in (D[..., 34:300], REF[..., 34:300] * 3)]; print(f"{nm}: " + " | ".join(txt) + f" | mean turns to r 900: {a[0] * 266:.1f} against {a[1] * 266:.1f}", flush=True)
np.savez_compressed(out + ".npz", **{"q_" + k: v.astype(np.float16) for k, v in lost.items()}, rows=np.array(rows), ref=REF[:, ::4, ::2].astype(np.float16))
# pairs on one published sheet
def load(p):   # one-channel float32, plain or deflate
    b = open(p, "rb").read(); u = lambda f, o: struct.unpack_from("<" + f, b, o); o = u("I", 4)[0]; e = {}
    for i in range(u("H", o)[0]): t, ty, n, _ = u("HHII", o + 2 + 12 * i); q = o + 10 + 12 * i; k = {3: "H", 4: "I"}.get(ty); e[t] = u(f"{n}{k}", q if n * struct.calcsize(k) <= 4 else u("I", q)[0]) if k else None
    assert e.get(317, (1,))[0] == 1 and e.get(259, (1,))[0] in (1, 8, 32946); return np.frombuffer(b"".join((zlib.decompress if e.get(259, (1,))[0] > 1 else bytes)(b[a:a + n]) for a, n in zip(e[273], e[279])), "<f4").reshape(e[257][0], e[256][0])
def at(F, z, t, r_):
    a = np.clip(z, 0, NZ - 1.001), np.mod(t, TAU) / TAU * NT, np.clip(r_ / 3, 0, NR - 1.001); i = [np.floor(k).astype(int) for k in a]; w = [k - j for k, j in zip(a, i)]; s = 0
    for c in range(8): o = [(c >> k) & 1 for k in range(3)]; s = s + np.prod([w[k] if o[k] else 1 - w[k] for k in range(3)], 0) * F[i[0] + o[0], (i[1] + o[1]) % NT, i[2] + o[2]]
    return s
PA = {(k, L): [] for k in "VH" for L in (120, 198, 400)}; ns = 0
for d in sorted(glob.glob(shd + "/*/")):
    X, Y, Z = (load(d + k + ".tif") / 4 for k in "xyz"); ok = (X > 0) & (Z >= za) & (Z < za + 8 * (NZ - 1))
    if ok.sum() < 500: continue
    ns += 1; cy, cx = cen(Z); r_ = np.hypot(Y - cy, X - cx); t = np.arctan2(Y - cy, X - cx); ax = int(np.nanmedian(np.abs(np.diff(Z, axis=1))[ok[:, 1:] & ok[:, :-1]]) > np.nanmedian(np.abs(np.diff(Z, axis=0))[ok[1:] & ok[:-1]]))   # which grid axis is the height
    if ax: X, Y, Z, r_, t, ok = (a.T for a in (X, Y, Z, r_, t, ok))
    good = ok & (r_ > R0) & (r_ < R1)
    for fa in "VH":
        G = [a if fa == "H" else a.T for a in (Z, t, r_, good)]; dt = np.diff(G[1], axis=1); dt -= TAU * np.rint(dt / TAU); TH = np.c_[G[1][:, :1], G[1][:, :1] + np.cumsum(np.where(np.isfinite(dt), dt, 0), 1)]; bad = np.c_[np.zeros(len(G[3])), np.cumsum(~G[3], 1)]
        for L in (120, 198, 400):
            k = L // 5
            if G[0].shape[1] <= k: continue
            i, j = np.nonzero(bad[:, k + 1:] == bad[:, :-k - 1] if bad.shape[1] > k + 1 else np.zeros((1, 1), bool))
            if not len(i): continue
            s = rng.choice(len(i), min(len(i), 400), replace=False); i, j = i[s], j[s]; PA[fa, L].append(np.stack([G[0][i, j], TH[i, j], G[2][i, j], G[0][i, j + k], TH[i, j + k], G[2][i, j + k]], 1))
print("published sheets crossing the slab:", ns)
for nm, F in FS.items():
    F = np.array(F); txt = []
    for (fa, L), v in PA.items():
        if not v: continue
        p = np.concatenate(v); a = at(F, (p[:, 0] - za) / 8, p[:, 1], p[:, 2]); b = at(F, (p[:, 3] - za) / 8, p[:, 4], p[:, 5]); d = np.abs(b - a - SENSE * (p[:, 4] - p[:, 1]) / TAU); m = np.isfinite(d); d = np.where(m, d, 9); txt.append(f"{fa}{L} ({len(d)}): over 1/4 {(d > .25).mean():.3f}, over 1/2 {(d > .5).mean():.3f}, p50 {np.median(d):.3f}")
    print(f"{nm}: " + "; ".join(txt), flush=True)
    if norm != "-" and nm == "sheets":   # our sheets' step from ray to ray against the CT's
        N = np.memmap(norm, np.float32, "r").reshape(3, NZ, NT, NR); g = np.array([np.nan]); q = rows[len(rows) // 2]; S = F[q].astype(np.float64); Sr = np.gradient(S, axis=1) / 3; St = np.roll(S, -1, 0) - np.roll(S, 1, 0); St[0] = St[-1] = np.nan; St = St / 2
        Sz = (F[q + 1].astype(np.float64) - F[q - 1]) / 2; w = np.array(N[2, q]); m = np.isfinite(Sr + St + Sz) & (Sr > .01) & (w > .5) & (r > R0) & (r < R1)
        with np.errstate(all="ignore"):
            for nn, G, K in (("angle", St, 0), ("z", Sz, 1)): e = -G[m] / Sr[m] - np.array(N[K, q])[m]; c = np.corrcoef(np.clip(-G[m] / Sr[m], -40, 40), np.array(N[K, q])[m])[0, 1]; print(f"  CT directions, step in {nn}: {m.sum()} nodes, median |difference| {np.median(np.abs(e)):.2f} voxels, over 5 voxels {(np.abs(e) > 5).mean():.3f}, correlation {c:.3f}")
