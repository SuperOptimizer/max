"""fibjudge.py UW VOLUME LINES.afv UMB [--z A,B] [--shift Z,Y,X] [--find R] [--sense -1] [--n FIBRES]: a dense winding volume (uw pack) judged by traced fibres, which had no part in it.
A fibre lies on one sheet: along it the winding, the angle taken off, stays the same. Two points of one fibre further apart than half a turn are on two sheets: the volume's fault or the line's own. By family (H along the wraps, V up the roll), length of way, and by how the volume knew the two places.
--find R: the lines' scan may lie some voxels off: the shift within R at which level fibres keep their winding best."""
import os, sqlite3, subprocess, sys, tempfile
import numpy as np
A = [a for a in sys.argv[1:]]; opt = {}
while any(a.startswith("--") for a in A): i = next(i for i, a in enumerate(A) if a.startswith("--")); opt[A[i][2:]] = A[i + 1]; del A[i:i + 2]
U, V, F, C = A; SN = int(opt.get("sense", -1)); u = np.loadtxt(C); z0, z1 = (float(v) for v in opt.get("z", "0,1e9").split(",")); VX = 9.362; ST = 6.; T = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(V)))
d = sqlite3.connect(f"file:{F}?mode=ro", uri=True); print("columns", [r[1] for r in d.execute("pragma table_info(fibers)")], flush=True)
ids = d.execute("select id, family from fibers where max_z >= ? and min_z <= ?", (z0, z1)).fetchall(); rng = np.random.default_rng(0); N = int(opt.get("n", 60000))
if len(ids) > N: ids = [ids[i] for i in np.sort(rng.choice(len(ids), N, replace=False))]
pts, off, fam = [], [0], []
for i, fa in ids:
    b = [np.frombuffer(x, "<f8").reshape(-1, 3)[:, ::-1] for x, in d.execute("select points from blocks where fiber_id=? order by first_segment", (i,))]; p = np.concatenate([b[0]] + [r[1:] if np.allclose(r[0], a[-1]) else r for a, r in zip(b, b[1:])]); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if l[-1] < 100: continue
    t = np.arange(0, l[-1], ST); pts.append(np.stack([np.interp(t, l, p[:, k]) for k in range(3)], 1).astype("f4")); off.append(off[-1] + len(t)); fam.append(str(fa)[0])
P = np.concatenate(pts); off = np.array(off); fam = np.array(fam); L = np.repeat(np.arange(len(fam)), np.diff(off)); print(f"{len(fam)} fibres, {len(P) * ST * VX / 1e6:.1f} m", flush=True)
def look(P):
    P.astype("f4").tofile(T + "/p"); subprocess.run([U, "at", V, T + "/p", T + "/o"], check=True, stdout=subprocess.DEVNULL); r = np.fromfile(T + "/o", np.dtype([("w", "f4"), ("k", "u1"), ("e", "3u1")])); a = SN * np.arctan2(P[:, 1] - np.interp(P[:, 0], u[:, 0], u[:, 1]), P[:, 2] - np.interp(P[:, 0], u[:, 0], u[:, 2])) / (2 * np.pi); return r["w"] - a, r["k"] & 15
sh = np.array([float(v) for v in opt.get("shift", "0,0,0").split(",")])
def turns(t, k, m):   # difference along a line less the whole turn that the angle's cut makes: that jump is exactly one between neighbours 6 voxels apart
    s = np.diff(t); same = L[1:] == L[:-1]; j = np.where(same & (abs(abs(s) - 1) < .3) & cut, np.sign(s), 0); return t - np.r_[0, np.cumsum(np.nan_to_num(j))]
def cuts(P): y = P[:, 1] - np.interp(P[:, 0], u[:, 0], u[:, 1]); x = P[:, 2] - np.interp(P[:, 0], u[:, 0], u[:, 2]); return (x[1:] < 0) & (x[:-1] < 0) & (np.sign(y[1:]) != np.sign(y[:-1]))
if "find" in opt:
    R = int(opt["find"]); q = np.isin(L, np.flatnonzero(fam == "H")[:4000]); Q = P[q]; LL = L[q]
    def bad(s): t, k = look(Q + s); n = 17; e = abs(t[n:] - t[:-n])[LL[n:] == LL[:-n]]; e = np.minimum(e, abs(e - 1)); return np.nanmean(np.minimum(e, .5))
    st = R
    while st >= 1:
        while True:
            c = [(bad(sh + np.array(v) * st), v) for v in ((0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]; m = min(c); sh = sh + np.array(m[1]) * st
            if m[1] == (0, 0, 0): break
        print("step", st, "shift", sh, "spread", round(float(m[0]), 4), flush=True); st //= 2
P = P + sh.astype("f4"); cut = cuts(P); t, k = look(P); t = turns(t, k, None); K = {1: "read", 4: "phase", 2: "filled", 3: "filled"}; kk = np.vectorize(lambda x: K.get(int(x), "none"))(k)
print("family, way: metres known; on another sheet: all, both ends read / phase / filled (metres)")
for f in "HV":
    for mm in (.5, 1, 2.5, 5, 10, 20):
        n = int(round(mm * 1000 / VX / ST)); ok = (L[n:] == L[:-n]) & (fam[L[n:]] == f) & np.isfinite(t[n:]) & np.isfinite(t[:-n]); e = abs(t[n:] - t[:-n])[ok]; w = e > .5; a, b = kk[n:][ok], kk[:-n][ok]; m = ST * VX / 1e6
        if ok.sum() < 100: continue
        s = [f"{x} {w[(a == x) & (b == x)].mean():.4f} ({m * ((a == x) & (b == x)).sum():.1f})" for x in ("read", "phase", "filled") if ((a == x) & (b == x)).sum() > 50]; print(f"{f} {mm:>4} mm: {ok.sum() * m:6.1f} m; {w.mean():.4f}; more than one turn {np.mean(e > 1.5):.4f}; " + ", ".join(s))
# a line has gone over for good, not only strayed: the middles of its winding over 1 mm on either side of a place lie over .75 turn apart, both sides steady to .25
n = int(round(1000 / VX / ST)); from numpy.lib.stride_tricks import sliding_window_view as win
for f in "HV":
    idx = np.arange(n, len(t) - n, 3); idx = idx[(L[idx - n] == L[idx + n - 1]) & (fam[L[idx]] == f)]; w = win(t, n); a, b = w[idx - n], w[idx]; g = np.isfinite(a).all(1) & np.isfinite(b).all(1); a, b, i2 = a[g], b[g], idx[g]
    qa, qb = np.percentile(a, [25, 50, 75], axis=1), np.percentile(b, [25, 50, 75], axis=1); firm = (qa[2] - qa[0] < .25) & (qb[2] - qb[0] < .25); step = firm & (abs(qb[1] - qa[1]) > .75); at = i2[step]; new = np.r_[True, (np.diff(at) > n) | (L[at[1:]] != L[at[:-1]])] if len(at) else np.zeros(0, bool); at = at[new]; m = firm.sum() * 3 * ST * VX / 1e4
    k3 = np.array([max(kk[max(0, i - n // 2):i + n // 2], key=lambda x: ("none", "read", "phase", "filled").index(x)) for i in at]) if len(at) else np.zeros(0, str); print(f"{f}: steps to another sheet for good: {len(at)} in {m / 100:.1f} m that are steady on both sides, {len(at) / max(m, 1e-9):.3f} a cm; of them where all about was read {(k3 == 'read').mean() if len(at) else 0:.2f}")
h = (fam[L] == "H") & np.isfinite(t); f = t[h] - np.rint(t[h]); print("a level fibre lies off its sheet's middle by, turns: median", round(float(np.median(f)), 3), "; within .1", round(float((abs(f - np.median(f)) < .1).mean()), 3), ".25", round(float((abs(f - np.median(f)) < .25).mean()), 3))
import shutil; shutil.rmtree(T)
