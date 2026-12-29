"""fitcheck.py DATA [PATCHES 10000]: the July fit of Paris 4 (source p4) against what people have checked in the same data set: points on one winding (same_windings), points a known number of windings apart (relative_windings, abs_winding), and patches followed by hand (verified_patches).
Two such points are right if the fit gives them the same difference in turns (the winding's own angle taken off). Prints shares by kind and by turn, how far the fit lies from the checked patches, and writes p4/bad.npy: places (z y x, radius, voxels of level 0) where the fit is wrong, which the stream leaves unknown."""
import io, json, os, sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np
import surfs_path  # noqa: F401 (finds synth's surfs.py)
import surfs; from prep import axisf, rd, ls, T; from sources import P4, SRC
D = sys.argv[1]; NP = int(sys.argv[2]) if len(sys.argv) > 2 else 10000; d = D + "/p4"; M = json.load(open(d + "/meta.json")); t = np.load(d + "/tiles.npy"); U = M["surfaces"]; ax = axisf(M["axis"]); PS = [np.load(f"{d}/p{u['n']}.npy", mmap_mode="r") for u in U]; GS = [np.load(f"{d}/g{u['n']}.npy", mmap_mode="r") for u in U]; SP = M["spacing"]
def near(q):
    """points z y x (level 0) -> for each: the turn of the nearest sheet, how far that sheet is (along its normal, + outwards), how far the next one is"""
    out = np.full((len(q), 3), np.nan)
    for i, p in enumerate(q):
        w = np.flatnonzero((t[:, 4:7] - 200 < p).all(1) & (t[:, 7:10] + 200 > p).all(1)); C = []
        for r in t[w]:
            u = int(r[0]); s = slice(int(r[1]), int(r[1]) + T + 1), slice(int(r[2]), int(r[2]) + T + 1); P = np.asarray(PS[u][s], "f8"); e = np.linalg.norm(P - p, axis=-1)
            if not np.isfinite(e).any(): continue
            y, x = np.unravel_index(np.nanargmin(e), e.shape)
            if e[y, x] > 200: continue
            N = surfs.normals(P)[y, x] * U[u]["sg"]; C.append((abs((p - P[y, x]) @ N) if np.isfinite(N).all() else e[y, x], (p - P[y, x]) @ N if np.isfinite(N).all() else e[y, x], M["sense"] * GS[u][int(r[1]) + y, int(r[2]) + x] + U[u]["c"]))
        if not C: continue
        C.sort(); g = C[0]; o = [c[0] for c in C if abs(c[2] - g[2]) > .5]; out[i] = g[2], g[1], min(o) if o else np.nan
    return out
RG = SRC["p4"].get("turns", (-1e9, 1e9)); inr = lambda R: (R[:, 0] >= RG[0]) & (R[:, 0] < RG[1])   # the turns that are used
def many(e, q): q = np.asarray(q, float); return np.concatenate(list(e.map(near, np.array_split(q, max(1, len(q) // 200))))) if len(q) else np.zeros((0, 3))
def th(q): r = q[:, 1:] - ax(q[:, 0]); return M["sense"] * np.arctan2(r[:, 0], r[:, 1]) / (2 * np.pi)
def lv0(p): return (np.array(p, float)[..., ::-1] + .5) * 4 - .5
def patch(k):
    import tifffile
    try: v = [tifffile.imread(io.BytesIO(rd(f"{k}{a}.tif"))) for a in "zyx"]
    except Exception: return np.zeros((0, 4))
    P = np.stack(v, -1).astype(float); P[(P <= 0).any(-1)] = np.nan; F, L = surfs.follow(surfs.angles((P + .5) * 4 - .5, ax), True); ok = L >= 0
    if not ok.any(): return np.zeros((0, 4))
    q = np.argwhere(L == np.bincount(L[ok]).argmax()); q = tuple(q[np.random.default_rng(len(q)).permutation(len(q))[:12]].T); return np.column_stack([P[q], F[q] / (2 * np.pi)])   # places of its largest piece, and the angle followed along it: a patch may run round more than once
CLEAR = .2   # a point counts for right and wrong if it lies nearer to its sheet than this part of the way to the next: half way between two sheets it is on either by chance (relative_windings: .5 wrong there, .013 under .2). All that are wrong are left unknown all the same
def main():
    bad = []; fig = {}; un = lambda dg, da: dg - (da - np.round(da))   # turns less the angle's own difference, which is taken the short way
    with ProcessPoolExecutor() as e:
        for name in ("same_windings", "relative_windings", "abs_winding"):
            c = json.loads(rd(P4 + name + ".json"))["collections"]; Q, W, I = [], [], []
            for k, v in c.items():
                p = sorted(v["points"].items(), key=lambda x: int(x[0])); Q += [lv0(x[1]["p"]) for x in p]; W += [0. if name[0] == "s" else x[1]["wind_a"] if x[1]["wind_a"] is not None else np.nan for x in p]; I += [int(k)] * len(p)
            Q, W, I = np.array(Q), np.array(W, float), np.array(I); R = many(e, Q); a = th(Q); j = np.flatnonzero((np.diff(I) == 0) & np.isfinite(np.diff(W)) & np.isfinite(R[1:, 0] - R[:-1, 0]) & inr(R)[1:] & inr(R)[:-1] & (np.linalg.norm(np.diff(Q, axis=0), axis=1) < 8000))
            dg = un(R[j + 1, 0] - R[j, 0], a[j + 1] - a[j]); dw = W[j + 1] - W[j]; f = [np.round(dg - s * dw) for s in (1, -1)]; s = int(np.mean(f[1] == 0) > np.mean(f[0] == 0)); w = f[s] != 0; ok = np.isfinite(R[:, 0]); am = np.abs(R[:, 1]) / (np.abs(R[:, 1]) + R[:, 2]); cl = np.maximum(am[j], am[j + 1]) < CLEAR; G = np.unique(I); wg = np.mean([w[I[j] == g].any() for g in np.unique(I[j])])
            fig[name] = float(w[cl].mean()) if cl.any() else None; fig[name + "_all"] = float(w.mean()) if len(w) else None; fig[name + "_clear"] = float(cl.mean())
            print(f"{name}: {len(Q)} points in {len(G)} groups, a sheet of the fit within 200 voxels of {ok.mean():.3f}; {len(j)} neighbours, on wrong turns {w.mean():.4f}; where both points lie clearly on a sheet ({cl.mean():.3f} of them) {w[cl].mean():.4f}; groups with a fault {wg:.3f}; off the sheet, voxels: median {np.nanmedian(R[:, 1]):+.1f}, 10 and 90 % {np.nanpercentile(R[:, 1], 10):+.1f} {np.nanpercentile(R[:, 1], 90):+.1f}; next sheet at {np.nanmedian(R[:, 2]):.0f}", flush=True)
            z = R[j, 0]; [print(f"   turns {b[0]:.0f} to {b[-1]:.0f}: {w[(z >= b[0]) & (z <= b[-1])].mean():.4f} of {((z >= b[0]) & (z <= b[-1])).sum()}") for b in np.array_split(np.sort(z), 5) if len(b)]; bad += [[*Q[i + q], 300] for i in j[w] for q in (0, 1)]
        with ThreadPoolExecutor(8) as x: K = [k for v in x.map(lambda h: ls(P4 + "verified_patches/", True) if h == 0 else [], range(1)) for k in v]
        K = [K[i] for i in np.random.default_rng(6).permutation(len(K))[::-1][:NP]]   # (from the far end of the row whose first 8,000 were looked at when the range of turns was chosen)
        with ThreadPoolExecutor(48) as x: V = [p for p in x.map(patch, K)]
        I = np.repeat(np.arange(len(V)), [len(p) for p in V]); V = np.concatenate(V); Q = (V[:, :3] + .5) * 4 - .5; R = many(e, Q); g = R[:, 0] - M["sense"] * V[:, 3]; am = np.abs(R[:, 1]) / (np.abs(R[:, 1]) + R[:, 2]); ok = np.isfinite(g) & inr(R); m = np.array([np.median(np.round(g[(I == i) & ok] - g[(I == i) & ok][0])) + g[(I == i) & ok][0] if ((I == i) & ok).any() else np.nan for i in range(I[-1] + 1)]); dv = g - m[I]; w = ok & (np.abs(dv) > .5); cl = am < CLEAR
        print(f"verified_patches: {I[-1] + 1} patches, {len(Q)} points, sheet found for {ok.mean():.3f}; points on another turn than most of their patch {w[ok].mean():.4f}; of those clearly on a sheet ({cl[ok].mean():.3f}) {w[ok & cl].mean():.4f}; patches with one {np.mean([w[I == i].any() for i in np.unique(I[ok])]):.3f}; from the patch to the fit, voxels: median {np.nanmedian(R[:, 1]):+.1f}, 10 and 90 % {np.nanpercentile(R[:, 1], 10):+.1f} {np.nanpercentile(R[:, 1], 90):+.1f}; next sheet at {np.nanmedian(R[:, 2]):.0f}")
        bad += [[*q, 300] for q in Q[w]]
    lo_, hi_ = np.nanpercentile(R[:, 1], [10, 90]); fig |= dict(patch_wrong=float(w[ok & cl].mean()), patch_wrong_all=float(w[ok].mean()), patch_clear=float(cl[ok].mean()), patch_found=float(np.isfinite(g).mean()), patch_off=float(np.nanmedian(R[:, 1]) * 2.4), patch_wide=float(max(abs(lo_), abs(hi_)) * 2.4)); json.dump(fig, open(d + "/fitcheck.json", "w"))
    np.save(d + "/bad.npy", np.array(bad).reshape(-1, 4)); print(len(bad), "places left unknown from now on")
if __name__ == "__main__": main()
