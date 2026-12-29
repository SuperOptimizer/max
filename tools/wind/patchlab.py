"""patchlab.py D ATLAS SOURCE..: do a source's labels keep to one sheet? ATLAS-30K's patches (each a piece of one sheet, laid without our unwraps; ATLAS: a folder with t.pkl, their small columns, and tools/atlas/xyz.py's grids) are laid over the source's surfaces, every vertex takes the whole turn of the surface nearest to it, if that is within NEAR um (50), and two vertices of a patch must bear the same turn.
A row a source: patches it covers, the share of vertex pairs .1, .3 and 1 mm apart that bear different turns (over patches; the error: patches drawn anew), and the patches where a fifth of the vertices or more bear another turn than most. Pairs .1 mm apart say what the nearest-surface rule itself gets wrong. Only asks: no patch enters a list or a label (some lie on scrolls that others judge by)."""
import collections, json, os, pickle, sys, zlib
import numpy as np
from multiprocessing import Pool
from scipy.spatial import cKDTree
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, H + "/../atlas"]
import stream as S
D, AT = sys.argv[1:3]; NEAR = float(os.environ.get("NEAR", "50"))
def inv(M): A = np.linalg.inv(M[:, :3]); return np.column_stack([A, -A @ M[:, 3]])
def work(a):
    dec = lambda b, h, w: np.cumsum(np.frombuffer(zlib.decompress(b), "u1").reshape(4, -1).T.copy().view("<i4").reshape(3, h, w), axis=2, dtype="i4")   # (xyz.py packs them so)
    name, R = a; s = SR[name]; v = s.S["scans"][0]; out = []; f0 = None
    for r in R:
        i, off, h, w, n = r["ix"]
        with open(f"{AT}/xyz/{r['file']}.bin", "rb") as f: f.seek(off); g = dec(f.read(n), h, w)
        st = max(1, round(40 / (r["voxel_um"] * np.median(np.linalg.norm(np.diff(g / 64., axis=2), axis=0)) + 1e-6))); g = g[:, ::st, ::st].reshape(3, -1).T; g = g[(g >= 0).all(1)][:, ::-1] / 64.
        if len(g) < 30: continue
        q = 2 ** r["scan_level"]; P = g * q + (q - 1) / 2; old, new = r["scan"].split("/volumes/")[1].split("-")[0], v["scan"].split("-")[0]
        if old != new:
            if new not in s.maps.get(old, {}): return [("no way between the scans", old, new)]
            M = np.array(s.maps[old][new]); P = P @ M[:, :3].T + M[:, 3]
        um = v["um"] / 2 ** v["level"]; lo = P.min(0) - 20; n = int(np.ceil((P.max(0) - lo).max() + 20)); L, _ = s.surfaces(lo, 1., s.map(v), n, 0)
        if not L: continue
        p = np.concatenate([l[0].reshape(-1, 5) for l in L]); p = p[np.isfinite(p[:, :4]).all(1) & (p[:, 4] > 0) & (p[:, 3] < 1e8)]
        if len(p) < 30: continue
        d, j = cKDTree(p[:, :3]).query(P - lo, distance_upper_bound=NEAR / um); k = np.isfinite(d)
        if k.sum() < 30 or k.mean() < .3: continue   # (the source leaves the patch, or lies on the other face of the sheet: then NEAR=110)
        T = p[j[k], 3].round(); X = (P[k] - lo) * um / 1000; c = np.bincount((T - T.min()).astype(int).clip(0, 999)); rg = np.random.default_rng(r["row"]); row = [1 - c.max() / len(T), np.median(d[k]) * um]
        t = cKDTree(X)
        for e, tol in ((.1, .03), (.3, .05), (1., .1)):
            m = rg.integers(len(X), size=600); o = [(x, rg.choice(y)) for x, y in zip(m, [np.setdiff1d(b, z) for b, z in zip(t.query_ball_point(X[m], e + tol), t.query_ball_point(X[m], e - tol))]) if len(y)]; o = np.array(o); row += [np.mean(T[o[:, 0]] != T[o[:, 1]]) if len(o) > 30 else np.nan]
        out.append((r["id"], *row))
    return out
if __name__ == "__main__":
    if os.path.exists(D + "/maps.json"): S.joinmaps(S.MAPS, json.load(open(D + "/maps.json")))
    A = pickle.load(open(AT + "/t.pkl", "rb")); IX = {}
    for f in {r["file"] for r in A}:
        if os.path.exists(q := f"{AT}/xyz/{f}.idx.npy"): IX |= {(f, int(l[0])): tuple(map(int, l)) for l in np.load(q)}
    SR = {n: S.Src(D, n) for n in sys.argv[3:]}; n0 = collections.OrderedDict()
    for n in SR: R = [r | {"ix": IX[r["file"], r["row"]]} for r in A if r["scroll"] == SR[n].S["scroll"] and (r["file"], r["row"]) in IX]; R = [R[i] for i in np.random.default_rng(1).permutation(len(R))[:int(os.environ.get("MOST", "1200"))]]; n0[n] = R
    with Pool(int(os.environ.get("NP", "10"))) as p:
        J = [(n, R[i:i + 10]) for n, R in n0.items() for i in range(0, len(R), 10)]; O = collections.defaultdict(list)
        for (n, _), o in zip(J, p.imap(work, J)): O[n] += o
    for n in n0:
        o = [x for x in O[n] if len(x) > 3]; odd = {x for x in O[n] if len(x) == 3}
        if not o: print(n, len(n0[n]), "patches asked, none covered", *odd); continue
        v = np.array([x[1:] for x in o], float); rg = np.random.default_rng(0); b = lambda c: np.nanstd([np.nanmean(rg.choice(c, len(c))) for _ in range(300)])
        print(f"{n:8s} {len(v):4d} of {len(n0[n])} patches covered, {np.median(v[:, 1]):.0f} um off in the middle | different turns, %, .1 mm apart {100 * np.nanmean(v[:, 2]):.1f}, .3 mm {100 * np.nanmean(v[:, 3]):.1f} +- {100 * b(v[:, 3]):.1f}, 1 mm {100 * np.nanmean(v[:, 4]):.1f} +- {100 * b(v[:, 4]):.1f} | patches with a fifth on other turns {100 * np.mean(v[:, 0] > .2):.1f} %", flush=True); np.save(f"{AT}/pl-{n}.npy", v)
