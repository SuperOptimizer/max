"""segplaces.py S0139 PICK.tsv OUT: the picked tiles as places for render.py, nets.py and stosrun.py (prep.py's npz): OUT/maps, one a group of touching tiles with 60 nodes of mesh round it (the 2D nets' context), and
OUT/stos, blocks of 208 x 208 nodes (1 cm). Nodes are the published 2.4 um mesh's (20 fine voxels), brought to the native scan by the refined registration; lab holds a point every 4 pixels of the picked tiles only.
i0, j0: the first node in the segment, so a pixel is (node - i0) * px and the published map's is node * 20."""
import csv, os, sys, collections
import numpy as np, tifffile
from scipy import ndimage as ndi
sys.path.insert(0, "tools"); import stos
I, T, O = sys.argv[1:4]; r = stos.Reg("PHerc0139"); B = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/"; N = 104; px = 20 * 2.399 / 9.362; J = collections.defaultdict(list); n = collections.Counter(); F = set()
for t in csv.DictReader(open(T), delimiter="\t"): J[t["segment"]].append((int(t["i"]) // N, int(t["j"]) // N))
for k in ("maps", "stos"): os.makedirs(f"{O}/{k}", exist_ok=True)
for s, K in J.items():
    p = np.stack([tifffile.imread(f"{I}/{s}/fine/{c}.tif") for c in "zyx"], -1).astype(np.float64); ok = (p > 0).all(-1); g = np.full(p.shape, np.nan, np.float32); g[ok] = r.native(p[ok]); m = np.zeros((p.shape[0] // N + 1, p.shape[1] // N + 1), bool)
    for i, j in K: m[i, j] = True
    M = np.kron(m, np.ones((N, N), bool))[:p.shape[0], :p.shape[1]] & ok; L, _ = ndi.label(m, np.ones((3, 3)))
    def out(k, a, mask, pad):
        i0, j0, i1, j1 = max(a[0] - pad, 0), max(a[1] - pad, 0), min(a[2] + pad, p.shape[0]), min(a[3] + pad, p.shape[1]); q = g[i0:i1, j0:j1]; H, W = int(q.shape[0] * px), int(q.shape[1] * px); y, x = np.meshgrid(np.arange(2, H, 4), np.arange(2, W, 4), indexing="ij"); w = mask[i0:i1, j0:j1][(y / px).astype(int), (x / px).astype(int)]; y, x = y[w], x[w]
        if len(y) < 100: return
        f = f"{O}/{k}/PHerc0139-{s.split(chr(45))[1].split(chr(95))[0]}-{i0:04d}-{j0:04d}.npz"; f = f if f not in F else f[:-4] + "b.npz"; F.add(f)   # two groups may start at one corner
        np.savez_compressed(f, P=q, px=px, HW=(H, W), native=B + "20250728140407-9.362um-1.2m-113keV-masked.zarr", fine=B + "20260102150214-2.399um-0.2m-78keV-masked.zarr", um=9.362, M=r.I[:3], lab=np.stack([y, x, np.full(len(y), 2)], 1).astype(np.int32), grp=np.zeros(len(y), int), i0=i0, j0=j0, segment=s); n[k] += 1; n[k + " megapixels"] += H * W / 1e6
    for c, b in enumerate(ndi.find_objects(L)): out("maps", (b[0].start * N, b[1].start * N, b[0].stop * N, b[1].stop * N), M & np.kron(L == c + 1, np.ones((N, N), bool))[:p.shape[0], :p.shape[1]], 60)
    for u in np.unique(np.array(K) // 2, axis=0): out("stos", (*(u * 2 * N), *(u * 2 * N + 2 * N)), M, 8)
print(dict(n))
