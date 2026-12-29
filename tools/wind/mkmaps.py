"""mkmaps.py: tools/wind/maps.json, the published transforms between two scans of a scroll as 3 x 4 matrices, z y x of one scan's level 0 -> the other's: {scroll: {from: {to: M}}}. The last published fit of each pair (r2 over r1), and its inverse; two steps where there is no direct one"""
import json, os, re, sys
import numpy as np
from prep import ls, rd; from sources import SRC
R = {}
for s in sorted({S["scroll"] for S in SRC.values()} | {"PHerc0841", "PHerc0009B", "PHerc1447", "PHerc0800", "PHerc0343P"}):
    G = {}
    for k in sorted(k for k in ls(s + "/transforms/") if k.endswith("/fit/transform.json")):
        m = re.search(r"/(\d{14})-to-(\d{14})-r\d+/", k); j = json.loads(rd(k)); M = np.array(j["transformation_matrix"], float)[:3]
        if not m: continue
        A = np.vstack([M[[2, 1, 0]][:, [2, 1, 0, 3]], [0, 0, 0, 1]]); f, t = (np.array(j[q], float)[:, ::-1] for q in ("moving_landmarks", "fixed_landmarks")) if j.get("moving_landmarks") else (np.zeros((0, 3)),) * 2; e = np.linalg.norm(f @ A[:3, :3].T + A[:3, 3] - t, axis=1) if len(f) else [0]; print(k, "landmarks off by", np.round(np.median(e), 1), "voxels"); G.setdefault(m[1], {})[m[2]] = A; G.setdefault(m[2], {})[m[1]] = np.linalg.inv(A)
    for a in list(G):
        for b in list(G[a]):
            for c in list(G[b]):
                if c != a and c not in G[a]: G[a][c] = G[b][c] @ G[a][b]
    R[s] = {a: {b: M[:3].tolist() for b, M in v.items()} for a, v in G.items()}
json.dump(R, open(os.path.dirname(os.path.abspath(__file__)) + "/maps.json", "w"), indent=0)
