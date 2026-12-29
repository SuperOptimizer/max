"""flatatlas.py DIR DEPTH LINES.npz PATCHES.pkl UMB MAP.json: do the flat net's lines on our own picture agree with ATLAS-30K's lines there (docs/fibre.md, 13, the check of the picture)? PATCHES: tools/wind/atlas.py's read(), pickled by ourselves; carried to our scan and onto the strip"""
import pickle; from flatjudge import *; import atlas as AT
if __name__ == "__main__":
    D, E, F2, PK, UMB, MP = sys.argv[1:7]; G = Ground(D, UMB); M = np.array(json.load(open(MP))["PHerc0139"]["20250728140407"]["20261223220525"]); mv = lambda x: x @ M[:, :3].T + M[:, 3]; rc, _, _ = flat(G, F2); R = np.concatenate(rc); W = np.zeros((G.h, G.w), "f4"); S = np.zeros(4); LA, LF = [], []
    for p in pickle.load(open(PK, "rb")):
        X = mv(p["X"][np.isfinite(p["X"][..., 0])].astype("f8")); r, c, n = G.lay(X); k = (r >= 0) & (abs(n) < 7)
        if k.mean() < .8: print(p["id"], "lies on our strip by", round(k.mean(), 2)); continue
        cc = np.median(c[k]); k &= abs(c - cc) < 60; m = np.zeros((G.h, G.w), bool); m[r[k], c[k]] = 1; from scipy.ndimage import binary_closing; m = binary_closing(m, iterations=2)
        if m[:, :].any() and c[k].max() >= (np.nanmax(R[:, 1]) - 1): continue   # not drawn yet
        A = [G.lay(mv(x))[:2] for sc, x in AT.trace3(p)]; A = [np.stack(a, 1)[(a[0] >= 0)] for a in A]; A = [a for a in A if len(a) > 3]; q = R[m[np.clip(np.rint(R[:, 0]).astype(int), 0, G.h - 1), R[:, 1].astype(int)]]
        if not A or not len(q): print(p["id"], "nothing to compare", len(A), len(q)); continue
        a = np.concatenate(A); t = lambda x, y: (cKDTree(y[:, :2]).query(x[:, :2])[0] * 8 * MM < .06); pr, re_ = t(q, a), t(a, q); S += [pr.sum(), len(pr), re_.sum(), len(re_)]; LA += [np.linalg.norm(x[-1] - x[0]) * 8 * MM for x in A]; print(p["id"], f"height {np.median(n[k]):+.1f}, lines {len(A)}; of F2 on a line of ATLAS {pr.mean():.2f}, of ATLAS on one of F2 {re_.mean():.2f}")
    print(f"all: precision {S[0] / S[1]:.3f}, recall {S[2] / S[3]:.3f} within .06 mm; ATLAS' lines here, middle {np.median(LA):.2f} mm, longest {np.max(LA):.2f}")
