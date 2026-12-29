"""passcut.py PASS HEAD XYZ PARTS GOAL OUT [COARSE N]: from windows.py's whole pass (PASS, its first HEAD lines kept as they are) the shortest list that sees GOAL of each papyrus' ground, spread evenly by papyrus. COARSE (PHercMANB): this papyrus gets no fine windows after the head but N from level 2 of its 2.4 um scan (9.6 um, 64 times less to fetch), those of the pass in their order; they go to OUT.coarse. OUT.l2: the list with every window on a 2.4 um scan given by level 2 (same middle), for a disk that does not hold the fine scans. OUT.all: OUT and OUT.coarse mixed evenly behind the head."""
import collections, glob, os, sys
import numpy as np, pyarrow.parquet as pq
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from patch import Store; from windows import SIDE
PF, HEAD, XYZ, PARTS, GOAL, OUT = sys.argv[1:7]; HEAD = int(HEAD); GOAL = float(GOAL); CO, NC = (sys.argv[7], int(sys.argv[8])) if len(sys.argv) > 7 else ("", 0)
L = [l.split() for l in open(PF)]; name = lambda l: l[7].split("/atlas-")[1][:-5]; st = Store(XYZ); G = collections.defaultdict(list); r = np.random.default_rng(11)
for i in range(59):
    if os.path.exists(f"{XYZ}/{i}.idx.npy"):
        for t in pq.read_table(f"{PARTS}/{i}.parquet", columns=["scroll", "file", "row", "area_cm2", "voxel_um"]).to_pylist(): G[t["scroll"].lower()].append(t)
def middle(l): M = np.array(l[8:20], float).reshape(3, 4); return M[:, :3] @ (np.array(l[:3], float) + (int(l[3]) - 1) / 2) + M[:, 3]
def coarse(l):
    """the same window read from level 2: the labels' grid is that level's, so the matrix is the unit"""
    um = 4 * float(l[6]); d = SIDE(um); o = np.floor((middle(l) - (d - 1) / 2) / 2).astype(int) * 2; return None if (o < 0).any() else [*map(str, o), str(d), l[4][:-1] + "2", "-", "%g" % round(um, 3), l[7], *"1 0 0 0 0 1 0 0 0 0 1 0".split()]
rest = []; co = []; n = 0
for s in sorted({name(l) for l in L}):
    P = [(st(t["file"], t["row"])[6::12, 6::12].reshape(-1, 3), t["area_cm2"]) for t in G[s]]; P = [(p[np.isfinite(p[:, 0])], a) for p, a in P]; w = np.concatenate([np.full(len(p), a / max(1, len(p))) for p, a in P]); Q = np.concatenate([p for p, _ in P]); o = np.argsort(Q[:, 0]); Q, w = Q[o], w[o]; seen = np.zeros(len(Q), bool); h = .5 * 1024 * 2.4 / G[s][0]["voxel_um"]; hd = [l for l in L[:HEAD] if name(l) == s]; m = [l for l in L[HEAD:] if name(l) == s]; keep = []
    def see(l): c = middle(l); a, b = np.searchsorted(Q[:, 0], (c[0] - h, c[0] + h)); k = np.nonzero((np.abs(Q[a:b] - c) < h).all(1))[0] + a; seen[k] = True
    [see(l) for l in hd]; s0 = w[seen].sum() / w.sum(); C = s == CO.lower(); share = s0
    for l in m:
        share = w[seen].sum() / w.sum()
        if len(keep) >= NC if C else share >= GOAL: break
        q = coarse(l) if C else l
        if q: see(l); keep.append(q)
    share = w[seen].sum() / w.sum(); (co if C else rest).extend(((k + r.random()) / len(keep), " ".join(l)) for k, l in enumerate(keep)); print(s, len(hd), "+", len(keep), "windows; seen %.3f, %.3f" % (s0, share), "from level 2" if C else "", flush=True)
W = lambda f, x: open(f, "w", newline="\n").write("\n".join(x) + "\n"); head = [" ".join(l) for l in L[:HEAD]]; rest.sort(); co.sort(); W(OUT, head + [l for _, l in rest]); co and W(OUT + ".coarse", [l for _, l in co]); W(OUT + ".all", head + [l for _, l in sorted(rest + co)]); W(OUT + ".l2", [" ".join((coarse(l) or l) if float(l[6]) < 3 else l) for l in map(str.split, head + [l for _, l in rest])]); print("ALL", HEAD, "+", len(rest), "=", HEAD + len(rest), "windows; from level 2 besides", len(co))
