"""wsmscore.py cut SYNDIR OUT Z Y X NZ NY NX [N]            a box of a synthetic scroll (tools/synscroll; N x N slices, 2048): OUT/ct.u8, OUT/truth.npz (W, sound papyrus)
wsmscore.py syn TRUTH.npz [NAME=]PHASE...               a phase field of the box (uw sync's f32, half resolution) against the exact turns
wsmscore.py fibre FIBRES.npz Z Y X NZ NY NX [NAME=]PHASE...   the same against traced fibres (fibcut's file), box in level-2 voxels
wsmscore.py fibcut FILE.afv OUT.npz Z Y X NZ NY NX       the fibres' polylines in a box, level-2 voxels, 2 voxels apart, 50 voxels and longer

The measures, fixed before any setting was compared:
  pairs D: two sound papyrus voxels D mm apart that lie on different sheets; right when the phase's difference is the true turn difference to within half a turn (one sign for the box, no
    gauge). A slip costs only the pairs across it. THE SCORE is pairs 1 mm; .5, 2 and 4 mm are shown beside it.
  frac: how far the phase is from a whole turn (after one gauge a 64^3 block) at voxels in the middle of a sheet: the median, in turns. It sees sheets put in the wrong place.
  turns: the phase's own change along short radial steps over the truth's (1: none lost). A field flattened by averaging loses turns.
  fibre L: two points L voxels apart along one traced fibre: the share whose phases differ by over half a turn (a fibre stays on its sheet), and the median difference in turns;
    beside it the field's mean step across the sheets (turns a voxel), which a flattened field loses. The fibres are another model's traces, not hand labels: a few are wrong for every field alike.
"""
import sys, os, numpy as np
UM = 9.596
def field(p, n):
    return np.fromfile(p, np.float32).reshape([(v + 1) // 2 for v in n])
def boot(ok, blk, rng, k=200):   # the error of a share, resampling blocks of space
    u, i = np.unique(blk, return_inverse=True); s = np.bincount(i, ok); c = np.bincount(i); r = rng.integers(0, len(u), (k, len(u))); return (s[r].sum(1) / c[r].sum(1)).std()
def syn(truth, items):
    T = np.load(truth); W, m = T["W"], T["m"]; n = W.shape; m = m & np.isfinite(W)
    P = np.argwhere(m).astype(np.int32); rng = np.random.default_rng(1); S = []
    for mm in (.5, 1, 2, 4):
        d = mm * 1000 / UM / 2; a = P[rng.integers(0, len(P), 1500000)]; v = rng.normal(size=a.shape); v *= d / np.linalg.norm(v, axis=1, keepdims=True); b = np.rint(a + v).astype(int)
        k = ((b >= 0) & (b < n)).all(1); a, b = a[k], b[k]; k = m[tuple(b.T)]; a, b = a[k], b[k]; k = np.abs(W[tuple(a.T)] - W[tuple(b.T)]) >= .5; S.append((mm, a[k][:200000], b[k][:200000]))
    C = P[np.abs(W[tuple(P.T)] - np.rint(W[tuple(P.T)])) < .08]; C = C[rng.integers(0, len(C), 200000)]
    print(f"{'':28s} pairs right at .5, 1, 2, 4 mm (one sign)                 frac    turns  covered")
    for it in items:
        nm, _, p = it.rpartition("="); F = field(p, [2 * v for v in n]); f = lambda q: F[tuple(q.T)]; out = []; s = 0
        for mm, a, b in sorted(S, key=lambda e: e[0]):
            du, dw = f(a) - f(b), W[tuple(a.T)] - W[tuple(b.T)]; k = np.isfinite(du)
            if not s: s = 1 if (np.abs(du - dw)[k] < .5).mean() >= (np.abs(du + dw)[k] < .5).mean() else -1
            ok = k & (np.abs(np.where(k, s * du - dw, 9)) < .5); out.append((ok.mean(), boot(ok, (a // 48 @ np.array([10000, 100, 1])), rng)))
            if mm == .5: tr = np.sum((s * du * np.sign(dw))[k]) / np.sum(np.abs(dw)[k])
        e = s * f(C); k = np.isfinite(e); c, e = C[k], e[k]; g = c // 32 @ np.array([10000, 100, 1]); u, i = np.unique(g, return_inverse=True); z = np.exp(2j * np.pi * e)
        z = np.bincount(i, z.real) + 1j * np.bincount(i, z.imag); r = e - np.angle(z)[i] / 2 / np.pi; r = np.abs(r - np.rint(r))
        print(f"{nm or os.path.basename(p):28s} " + "  ".join(f"{q:.4f}+-{w:.4f}" for q, w in out) + f"  {np.median(r):.4f}  {tr:.4f}  {np.isfinite(F[m]).mean():.4f}")
def fibre(fz, box, items):
    Z = np.load(fz); pts, off, fam = Z["pts"], Z["off"], Z["fam"]; o, n = np.array(box[:3]), box[3:]; q = (pts - o) / 2 - .25; cid = np.repeat(np.arange(len(off) - 1), np.diff(off))
    inn = ((q >= 0) & (q < np.array([(v + 1) // 2 for v in n]) - 1)).all(1); i = np.rint(q).astype(int); rng = np.random.default_rng(1); J = []
    for L in (50, 100, 200, 400):
        for f in "HV":
            k = np.arange(len(q) - L // 2); k = k[(cid[k] == cid[k + L // 2]) & inn[k] & inn[k + L // 2] & (fam[cid[k]] == f)]
            if len(k) > 500: J.append((L, f, rng.choice(k, min(len(k), 60000), replace=False)))
    print(f"{'':28s} " + "  ".join(f"{f}{L} (n {len(k)})" for L, f, k in J) + "   | off by over half a turn / median turns; mean |step| a voxel")
    base = None
    for it in items:
        nm, _, p = it.rpartition("="); F = field(p, n); v = np.full(len(q), np.nan); v[inn] = F[tuple(i[inn].T)]; o_ = []
        for L, f, k in J:
            d = np.abs(v[k] - v[k + L // 2]); g = np.isfinite(d); bad = np.where(g, d, 9) > .5; o_.append(f"{bad.mean():.4f}+-{boot(bad, cid[k], rng):.4f}/{np.median(d[g]):.3f}")
        c = i[inn][::7]; c = c[((c > 0) & (c < np.array(F.shape) - 1)).all(1)]; G = np.sqrt(sum((np.nan_to_num(F[tuple((c + e).T)] - F[tuple((c - e).T)], nan=0) / 4) ** 2 for e in np.eye(3, dtype=int)))
        print(f"{nm or os.path.basename(p):28s} " + "  ".join(o_) + f"   {np.mean(np.minimum(G, 1)):.5f}")
def main():
    c, a = sys.argv[1], sys.argv[2:]
    if c == "cut":
        d, out = a[:2]; z, y, x, nz, ny, nx = map(int, a[2:8]); N = int(a[8]) if len(a) > 8 else 2048; os.makedirs(out, exist_ok=True); K = os.path.getsize(d + "/ct.u8") // N // N
        np.array(np.memmap(d + "/ct.u8", np.uint8, "r", shape=(K, N, N))[z:z + nz, y:y + ny, x:x + nx]).tofile(out + "/ct.u8"); h = (K // 2, N // 2, N // 2)
        s = np.s_[z // 2:(z + nz) // 2, y // 2:(y + ny) // 2, x // 2:(x + nx) // 2]; g = lambda f, t: np.array(np.memmap(f"{d}/{f}", t, "r", shape=h)[s])
        fl, dm = g("flags.u8", np.uint8), g("dmg.u8", np.uint8); W = g("W.f32", np.float32); m = (fl & 1 > 0) & (fl & 2 == 0) & (dm & (8 | 32) == 0)
        if W[m].min() < -.51 or np.abs(W[m] - g("turn.i32", np.int32)[m]).max() > .51: sys.exit("W.f32 is not the turn: written over by w.f32?")
        np.savez(out + "/truth.npz", W=W, m=m); print(out, "papyrus", m.mean(), "turns", np.nanmin(W[m]), np.nanmax(W[m]))
    elif c == "syn": syn(a[0], a[1:])
    elif c == "fibre": fibre(a[0], list(map(int, a[1:7])), a[7:])
    elif c == "fibcut":
        import sqlite3
        db = sqlite3.connect(f"file:{a[0]}?mode=ro", uri=True); o = np.array(list(map(int, a[2:5]))); n = np.array(list(map(int, a[5:8]))); fam = dict(db.execute("select id, family from fibers")); S = {}
        for f, s, b in db.execute("select fiber_id, first_segment, points from blocks order by fiber_id, first_segment"): S.setdefault(f, []).append(np.frombuffer(b, "<f8").reshape(-1, 3))
        P, off, fm = [], [0], []
        for f, l in S.items():
            q = (np.concatenate(l)[:, ::-1] - 1.5) / 4   # (level-0 xyz -> level-2 zyx, voxel centres)
            if not ((q >= o) & (q < o + n)).all(1).any(): continue
            t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
            if t[-1] < 50: continue
            s = np.arange(0, t[-1], 2.); P.append(np.stack([np.interp(s, t, q[:, i]) for i in range(3)], 1).astype(np.float32)); off.append(off[-1] + len(s)); fm.append(fam[f])
        np.savez(a[1], pts=np.concatenate(P), off=np.array(off), fam=np.array(fm)); print(len(fm), "fibres,", off[-1], "points; H", fm.count("H"), "V", fm.count("V"))
main()
