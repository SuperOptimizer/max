"""meshcheck.py get DIR Z0 Z1 | read DIR LAY.npz OUT K0 K1 J UMB OWN.n [OTHER.n ..]: our turn numbers along the published sheets of Paris 3 (docs/wsm.md, "A step that all our solves share"). get: the sheets whose middle lies in Z0 .. Z1 (cells of 18.7 um), over https. OTHER.n: other numbers of the same patches. OUT.tsv: a line a sheet; OUT.n: the numbers the sheets ask for, -2^31 elsewhere (for wallvote.py); OUT-off.tsv: pieces off by a turn in all numbers; env NODES=SHEET,..: OUT-SHEET.tsv, node by node; OUT-nodes.npz: every fifth node each way of all sheets (sheet, row, col, patch, off, z), for fibtrust.py"""
import sys, os, io, numpy as np, urllib.request
AV = sys.argv; B = "https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHercParis3/segments/paris3-all-sheets-20261222/"
def url(q): return urllib.request.urlopen(urllib.request.Request(B + q, headers={"User-Agent": "sheet-check"}), timeout=60).read()
if AV[1] == "get":
    from concurrent.futures import ThreadPoolExecutor
    D, z0, z1 = AV[2], float(AV[3]), float(AV[4]); os.makedirs(D, exist_ok=True); t = url("sheets.tsv").decode(); open(D + "/sheets.tsv", "w").write(t); L = [r.split("\t") for r in t.splitlines()]; H = L[0]; N = [r[H.index("sheet")] for r in L[1:] if len(r) == len(H) and z0 * 8 <= float(r[H.index("centre_z")]) < z1 * 8]
    def one(q):
        n, a = q; f = f"{D}/{n}.{a}.tif"
        if not os.path.exists(f):
            for i in range(4):
                try: b = url(f"sheets/{n}/{a}.tif"); break
                except Exception as e: b = None
            if b is None: return n
            open(f + ".part", "wb").write(b); os.rename(f + ".part", f)
    with ThreadPoolExecutor(6) as e: bad = [r for r in e.map(one, [(n, a) for n in N for a in "xyz"]) if r]
    print(len(N), "sheets,", sum(os.path.getsize(f"{D}/{q}") for q in os.listdir(D)) / 1e6, "MB; not got", bad); sys.exit()
from PIL import Image
from scipy.spatial import cKDTree
from scipy.ndimage import label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components
Image.MAX_IMAGE_PIXELS = None; D, LAY, OUT, K0, K1, J_, UMB, OWN = AV[2:5] + [int(AV[5]), int(AV[6])] + AV[7:10]; OTH = AV[10:]; U = np.loadtxt(UMB); Z = np.load(LAY); lf = np.nonzero(Z["leaf"] == 0)[0]; X, Nn, T = Z["x"][lf], Z["n"][lf], Z["T"][lf].astype("f8"); la = Z["at"]; nd = Z["node"][lf]
n = {k: os.path.getsize(f"{J_}/{k}.n") // 4 for k in range(K0, K1 + 1)}; o_ = dict(zip(range(K0, K1 + 1), np.cumsum([0] + [n[k] for k in range(K0, K1)]))); sl = [int(k) for k in Z["slabs"]]; w = np.searchsorted(la, nd, side="right") - 1; full = nd - la[w] + np.array([o_[k] for k in sl])[w]; own = np.fromfile(OWN, "i4"); DN = [np.zeros(len(nd), "i4")] + [(np.fromfile(f, "i4") - own)[full] for f in OTH]; NM = [OWN] + OTH
ang = lambda P: np.arctan2(P[:, 1] * 2 - np.interp(P[:, 0] * 2, U[:, 0], U[:, 1]), P[:, 2] * 2 - np.interp(P[:, 0] * 2, U[:, 0], U[:, 2])) / (2 * np.pi)
SG = np.sign(sum(np.cos(2 * np.pi * (T[::999] + s * ang(X[::999]))).mean() * s for s in (1, -1))); r = (T + SG * ang(X)) % 1; r = np.minimum(r, 1 - r); print(f"turn and angle whole within .05 at {np.mean(r < .05):.4f} of the patches (sense {SG:+.0f})", flush=True); TR = cKDTree(X); rows = []; pieces = []; nod = []; THIN = 5; WK = int(os.environ.get("WK", 2)); PN = np.full(len(own), -2 ** 31, 'i4'); zl = (11944 + 616 * K0) / 2 + 8, (11944 + 616 * K1 + 744) / 2 - 8
def sheet(q):   # one published sheet: its row, pieces off in all numbers, what it asks of our patches, its nodes, a line to print
    pieces = []
    P = np.stack([np.asarray(Image.open(f"{D}/{q}.{a}.tif"), "f8") for a in "zyx"], 2); ok = (P > 0).all(2); P = (P + .5) / 8 - .5; ok &= (P[..., 0] > zl[0]) & (P[..., 0] < zl[1])
    if ok.sum() < 43400: return None   # 1 cm2
    h, wd = ok.shape; id_ = np.full(ok.shape, -1); id_[ok] = np.arange(ok.sum()); e = [(id_[:, :-1], id_[:, 1:]), (id_[:-1], id_[1:])]; a = np.concatenate([x[(x >= 0) & (y >= 0)] for x, y in e]); b = np.concatenate([y[(x >= 0) & (y >= 0)] for x, y in e]); p = P[ok]; f = SG * ang(p); m = len(p); G = coo_matrix((np.ones(2 * len(a), "i1"), (np.r_[a, b], np.r_[b, a])), (m, m)).tocsr(); nc, cl = connected_components(G, False); big = np.bincount(cl).argmax(); od, pr = breadth_first_order(G, np.nonzero(cl == big)[0][0], directed=False); d = np.zeros(m); s = f[od[1:]] - f[pr[od[1:]]]; s -= np.rint(s); d[od[0]] = f[od[0]]
    for i, st in zip(od[1:], s): d[i] = d[pr[i]] + st
    g = np.zeros(P.shape); g[1:-1, 1:-1] = np.cross(P[1:-1, 2:] - P[1:-1, :-2], P[2:, 1:-1] - P[:-2, 1:-1]); g = g[ok]; ln = np.linalg.norm(g, axis=1); inner = np.zeros_like(ok); inner[1:-1, 1:-1] = ok[1:-1, 2:] & ok[1:-1, :-2] & ok[2:, 1:-1] & ok[:-2, 1:-1]; use = inner[ok] & (cl == big) & (ln > 1e-6); g = g / np.maximum(ln, 1e-6)[:, None]
    dd, ii = TR.query(p, k=6, distance_upper_bound=12, workers=WK); best = np.full(m, 9.); bi = np.full(m, -1)
    for c in range(6): v = np.isfinite(dd[:, c]); i = np.where(v, ii[:, c], 0); dn = np.where(v, abs(((p - X[i]) * Nn[i]).sum(1)), 9); dn = np.where(abs((g * Nn[i]).sum(1)) > .85, dn, 9); y = dn < best; best[y], bi[y] = dn[y], i[y]
    use &= best < 2
    if use.sum() < 43400: return None
    off = []
    for dn in DN: v = np.rint(T[bi] + dn[bi] + d); u, c = np.unique(v[use], return_counts=True); off.append(np.where(use, v - u[c.argmax()], 0).astype(int))
    if q in os.environ.get("NODES", "").split(","): t = bi >= 0; np.savetxt(f"{OUT}-{q}.tsv", np.c_[np.argwhere(ok)[t], p[t], T[bi[t]], off[0][t], best[t], use[t]], fmt=["%d", "%d", "%.2f", "%.2f", "%.2f", "%.3f", "%d", "%.2f", "%d"], delimiter="\t", header="row and column of the mesh, z y x in cells of 18.7 um, our turn there, turns off the sheet's own commonest number, distance of our surface along its normal (cells), 1: read (inner node, within 2 cells)", comments="")
    y = np.argwhere(ok); t = use & (y % THIN == 0).all(1); nod = (y[t, 0].astype("i4"), y[t, 1].astype("i4"), full[bi[t]].astype("i4"), np.clip(off[0][t], -99, 99).astype("i1"), p[t, 0].astype("f4"))
    row = [q, int(use.sum())] + [int((o != 0).sum()) for o in off]; al = np.all([o != 0 for o in off], 0); M = np.zeros(ok.shape, bool); M[ok] = al; L, k = label(M); z = np.bincount(L.ravel())
    for i in np.nonzero(z >= 4340)[0]:
        if i: y = L[ok] == i; pieces.append((z[i] * 2.304e-5, q, np.median(p[y], 0).round().astype(int).tolist(), int(np.median(off[0][y]))))
    return row, pieces, full[bi[use]], own[full[bi[use]]] - off[0][use], nod, f"{q} {use.sum() * 2.304e-5:.1f} cm2; off " + " ".join(f"{(o != 0).sum() * 2.304e-5:.2f}" for o in off)
from multiprocessing import get_context
with get_context("fork").Pool(int(os.environ.get("NP", 4))) as p_:   # the sheet under the letter row is never judged
    for r in p_.imap(sheet, sorted(f[:-6] for f in os.listdir(D) if f.endswith(".x.tif") and "g137-s137" not in f), 1):
        if r is None: continue
        nod.append((np.full(len(r[4][0]), len(rows), "i2"),) + r[4]); rows.append(r[0]); pieces += r[1]; PN[r[2]] = r[3]; print(r[5], flush=True)
A = np.array([r[1:] for r in rows], "f8") * 2.304e-5; rng = np.random.default_rng(0); print(f"{len(rows)} sheets, {A[:, 0].sum():.0f} cm2 on our patches")
for i, nm in enumerate(NM): b = [A[j, i + 1].sum() / A[j, 0].sum() for j in rng.integers(0, len(A), (2000, len(A)))]; df = [(A[j, i + 1] - A[j, 1]).sum() for j in rng.integers(0, len(A), (2000, len(A)))]; print(f"{nm}: off {A[:, i + 1].sum():.1f} cm2 ({A[:, i + 1].sum() / A[:, 0].sum():.4f} +- {np.std(b):.4f}); against the first {(A[:, i + 1] - A[:, 1]).sum():+.1f} +- {np.std(df):.1f} cm2")
np.savez(OUT + "-nodes.npz", names=np.array([r[0] for r in rows]), thin=THIN, **{q: np.concatenate(v) for q, v in zip(("sheet", "row", "col", "patch", "off", "z"), zip(*nod))}); PN.tofile(OUT + ".n"); G_ = {}; [G_.setdefault(r[0].split("-")[1], []).append(j) for j, r in enumerate(rows)]; [print(f"{g}: {len(j)} sheets, {A[j, 0].sum():.0f} cm2, off " + " ".join(f"{A[j, i + 1].sum() / A[j, 0].sum():.3f}" for i in range(len(NM)))) for g, j in G_.items()]
print(f"off in all: pieces of .1 cm2 and over {len(pieces)}, {sum(q[0] for q in pieces):.1f} cm2 ({sum(q[0] for q in pieces) / A[:, 0].sum():.4f})")
open(OUT + ".tsv", "w").write("sheet\tcm2\t" + "\t".join(NM) + "\n" + "\n".join("\t".join([r[0]] + [f"{v * 2.304e-5:.2f}" for v in r[1:]]) for r in rows) + "\n"); open(OUT + "-off.tsv", "w").write("cm2\tsheet\tz y x (cells)\tturns off\n" + "\n".join(f"{a:.2f}\t{b}\t{c}\t{d:+d}" for a, b, c, d in sorted(pieces, reverse=True)) + "\n")
