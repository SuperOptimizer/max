"""stos.py: the stos labels (scrollprize/datasets, stos/, MIT; data/stos) on our grids. Points are level-0 zyx of the scans in its manifest. grid(scroll, points) brings them to
the level-2 grid of the same scan, (v + .5) / 4 - .5, or, where a real 8 to 10 um scan exists, by the bucket's own transform (x y z order, 2.4 um voxels -> that scan's) onto it.
stos.py overlap    how many of its points, hand drawn and grown, lie in our held-out boxes, or within 2.5 mm of them"""
import gzip, json, os, sys
import numpy as np, pyarrow.parquet as pq
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\", "/")
NATIVE = {"PHerc0139": ("20260102150214", "20250728140407"), "PHerc0500P2": ("20250526151718", "20250820143440"), "PHerc0814": ("20260309142202", "20250804134230")}
def level2(p): return (p + .5) / 4 - .5
def native(s):
    a, b = NATIVE[s]; j = json.load(gzip.open(R + "/dl/s3/metadata.json.gz"))["samples"][s]["volumes"][a]["properties"]["transforms"]
    m = np.array(next(t for t in j if t["to_volume_id"] == b)["transformation_matrix"]); return lambda p: (p[:, ::-1] @ m[:, :3].T + m[:, 3])[:, ::-1]
class Reg:
    """the refined registration of a 2.4 um scan on the native one (dl/reg/SCROLL, from the volcomp mirror: transform.json, field.f32), zyx in and out. The bucket's own transforms are off by a median 1.9 voxels on 0139
    (its README; .1 after this)"""
    def __init__(self, s):
        d = f"{R}/dl/reg/{s}/"; self.T = np.vstack([np.array(json.load(open(d + "transform.json"))["transformation_matrix"])[:3], [0, 0, 0, 1]]); j = json.load(open(d + "field.json")); self.F = np.fromfile(d + "field.f32", "<f4").reshape(j["shape"]); self.o, self.h, self.example = np.array(j["origin_xyz"]), j["spacing"], j["worked_example"]; self.I = np.linalg.inv(self.T)
    def D(self, p):
        from scipy import ndimage as ndi
        g = ((p - self.o) / self.h)[:, ::-1].T; return np.stack([ndi.map_coordinates(self.F[..., k], g, order=1, mode="nearest") for k in range(3)], -1)
    def native(self, q):
        t = q[:, ::-1] @ self.T[:3, :3].T + self.T[:3, 3]; p = t
        for _ in range(5): p = t - self.D(p)
        return p[:, ::-1]
    def fine(self, q): p = q[:, ::-1]; return ((p + self.D(p)) @ self.I[:3, :3].T + self.I[:3, 3])[:, ::-1]
def rows(scroll=None):
    """scroll, id, label, grown, points"""
    f = pq.ParquetFile(R + "/data/stos/stos_ink_labels.parquet")
    for b in f.iter_batches(256):
        c = b.to_pydict() if 0 else {k: b[k].to_pylist() for k in ("scroll", "scribble_id", "label", "grown")}; p = b["points_zyx"]; o = p.offsets.to_numpy(); v = p.values.flatten().to_numpy(zero_copy_only=False).reshape(-1, 3) if 0 else p.values.values.to_numpy(zero_copy_only=False).reshape(-1, 3)
        for i in range(b.num_rows):
            if scroll in (None, c["scroll"][i]): yield c["scroll"][i], c["scribble_id"][i], c["label"][i], c["grown"][i], v[o[i]:o[i + 1]].astype(np.float64)
def boxes(f): return np.array([[float(t) for t in l.split()[:6]] for l in open(R + "/data/" + f) if l.strip() and l[0] != "#"])
def main():
    only = sys.argv[2:]
    import collections
    H = {"PHercParis4": ("holdout-p4.tsv", level2, 9.6), "PHerc1667": ("holdout-1667.tsv", level2, 9.596), "PHerc0814": ("holdout-0814.tsv", native("PHerc0814"), 9.362)}
    for s, (f, g, um) in H.items():
        if only and s not in only: continue
        B = boxes(f); C = collections.defaultdict(lambda: np.zeros(3, np.int64)); E = np.zeros((len(B), 2, 2), np.int64); near = collections.defaultdict(set)
        for _, i, l, gr, p in rows(s):
            q = g(p).astype(np.float32); m = 2500 / um; i0, i1 = np.zeros(len(q), bool), np.zeros(len(q), bool); a = i0
            for e, bb in enumerate(B.astype(np.float32)):
                if ((q.min(0) > bb[3:] + m) | (q.max(0) < bb[:3] - m)).any(): continue
                d = np.linalg.norm(np.maximum(np.maximum(bb[:3] - q, q - bb[3:]), 0), axis=-1); i0 |= d == 0; i1 |= d < m; E[e, int(l == "ink")] += (int((d == 0).sum()), int((d < m).sum()))
            C[l, "grown" if gr else "hand"] += (len(q), i0.sum(), i1.sum())
            if a.any(): near[l, gr].add(i)
        print(s, f); [print("  ", *k, "points %d, in the held-out boxes %d, within 2.5 mm %d" % tuple(v), "| scribbles inside", len(near.get((k[0], k[1] == "grown"), ()))) for k, v in sorted(C.items())]
        if s == "PHercParis4": [print("   box", e, "not ink: inside %d, within 2.5 mm %d; ink: %d, %d" % tuple(v.ravel())) for e, v in enumerate(E)]
if __name__ == "__main__": main()
