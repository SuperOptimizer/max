"""piecetex.py RAWURL CACHE OUT.png WIDTH P.npz [P.npz ...]: the scan on flat pieces (pieceflat.py): each pixel (2 voxels) the mean over 5 depths, 1 voxel apart, along the sheet's normal; raw chunks of a public zarr (v2, u8, no compressor), read once into CACHE. A long piece is broken into rows of WIDTH pixels, each beginning where the last one ended; a bar of 1 cm. OUT-I.npy: the piece in one, unbroken"""
import sys, os, json, urllib.request as U, urllib.error, numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import map_coordinates, distance_transform_edt
from PIL import Image, ImageDraw
R, C, O, W = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); os.makedirs(C, exist_ok=True); A = json.loads(U.urlopen(R + "/.zarray", timeout=60).read()); c = A["chunks"][0]; sep = A.get("dimension_separator", "."); assert A["compressor"] is None and A["chunks"] == [c] * 3 and A["dtype"] == "|u1", A; print("chunks of", c)
def get(k):
    f = f"{C}/{k[0]}_{k[1]}_{k[2]}"
    if os.path.exists(f): return
    for i in range(6):
        try: b = U.urlopen(R + "/" + sep.join(map(str, k)), timeout=90).read(); break
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): b = b""; break
        except OSError: pass
    else: raise SystemExit(f"chunk {k}")
    open(f + ".part", "wb").write(b); os.replace(f + ".part", f)
rows = []
for q in sys.argv[5:]:
    z = np.load(q); P, N = z["xyz"], z["nrm"]; m = np.isfinite(P[..., 0]); X, V = P[m], N[m]; V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9); s = np.zeros(len(X), "f4"); D = np.concatenate([X + d * V for d in range(-2, 3)]) - .5; lo = np.floor(D).astype(int); ck = np.unique(np.concatenate([lo // c, (lo + 1) // c]), axis=0)
    with ThreadPoolExecutor(24) as e: list(e.map(get, [tuple(int(v) for v in k) for k in ck]))
    print(q, len(ck), "chunks", flush=True); val = np.zeros(len(D), "f4"); home = lo // c; o = np.lexsort(home.T[::-1]); h = home[o]; cut = np.nonzero(np.r_[True, (h[1:] != h[:-1]).any(1)])[0]
    def chunk(k):
        f = f"{C}/{k[0]}_{k[1]}_{k[2]}"; return np.fromfile(f, "u1").reshape(c, c, c) if os.path.exists(f) and os.path.getsize(f) == c ** 3 else np.zeros((c, c, c), "u1")
    def part(a, b):
        i = o[a:b]; k = home[i[0]]; B = np.zeros((c + 1,) * 3, "u1")
        for d in np.ndindex(2, 2, 2):
            if d != (0, 0, 0) and not (lo[i] - k * c == c - 1)[:, np.array(d) > 0].all(1).any(): continue
            Q = chunk(k + d); t = tuple(slice(c, c + 1) if v else slice(0, c) for v in d); B[t] = Q[tuple(slice(0, 1) if v else slice(None) for v in d)]
        val[i] = map_coordinates(B, (D[i] - k * c).T, order=1, output="f4", mode="nearest")
    with ThreadPoolExecutor(8) as e: list(e.map(lambda j: part(*j), zip(cut, np.r_[cut[1:], len(o)])))
    I = np.full(m.shape, np.nan, "f4"); I[m] = val.reshape(5, -1).mean(0); near = distance_transform_edt(~m, return_indices=True); fill = (near[0] <= 2); I = np.where(fill, I[tuple(near[1])], np.nan); a = np.nanpercentile(I, [1, 99.5]); G = np.where(fill, np.clip((I - a[0]) / (a[1] - a[0]), 0, 1) * 235 + 20, 0).astype("u1"); r = np.nonzero(fill.any(1))[0]; G = G[r[0]:r[-1] + 1]
    if G.shape[0] > G.shape[1]: G = G.T
    np.save(f"{O[:-4]}-{len(rows)}.npy", G)
    rows.append([G[:, x:x + W][np.nonzero(G[:, x:x + W].any(1))[0][0]:] for x in range(0, G.shape[1], W) if G[:, x:x + W].any()])
H = sum(g.shape[0] + 24 for r in rows for g in r) + 50 * len(rows); im = Image.new("L", (W + 40, H + 40), 0); d = ImageDraw.Draw(im); y = 10
for i, r in enumerate(rows):
    d.text((20, y), f"piece {i + 1}", fill=255); d.line([(120, y + 8), (120 + 10 / (2 * 9.362e-3), y + 8)], fill=255, width=3); d.text((130 + 10 / (2 * 9.362e-3), y), "1 cm", fill=255); y += 24
    for g in r: im.paste(Image.fromarray(g), (20, y)); y += g.shape[0] + 24
im.crop((0, 0, W + 40, y + 10)).save(O); print(O, im.size)
