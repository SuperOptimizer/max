"""budget.py OUT SEED BOX...: the budget of the faults that are left (docs/unroll.md): from each box 10 cuts (faults-new.npz: gap, jump, dislocation) and 10 windows with a wrong count (against ufsm, 45 voxels along the CT's normal, too few or too many as often as they come), drawn. A picture a place: the plane of the sheet's normal (to the right) and a direction along the sheet (down), 96 x 128 voxels of 9.6 um: the CT, the CT with our surfaces, the 2.4 um level. OUT/placeNN.jpg, OUT/key.tsv (what was drawn: not to be read before the marks)"""
import sys, os, json, struct, subprocess, urllib.request as U, numpy as np
from scipy.ndimage import map_coordinates
from PIL import Image, ImageDraw, ImageFont
OUT, SEED = sys.argv[1], int(sys.argv[2]); UW = os.path.abspath("tmp/uw-v.exe"); V = "https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHercParis3/volumes/20260427095331-2.400um-0.2m-78keV-masked.zarr/0/"; os.makedirs(OUT + "/l0", exist_ok=True); rng = np.random.default_rng(SEED); F = ImageFont.load_default(16)
CT = []
for i in range(256):
    c = i
    for _ in range(8): c = (c >> 1) ^ (0x82F63B78 if c & 1 else 0)
    CT.append(c)
def crc(b):
    c = 0xFFFFFFFF
    for x in b: c = CT[(c ^ x) & 255] ^ (c >> 8)
    return c ^ 0xFFFFFFFF
def get(p, a=None, b=None):
    h = {"User-Agent": "wsm-bench"}
    if a is not None: h["Range"] = f"bytes={a}-{b}" if b is not None else f"bytes={a}"
    for _ in range(4):
        try: return U.urlopen(U.Request(V + p, headers=h), timeout=60).read()
        except OSError as e: err = e
    raise err
IDX = {}
def level0(lo, hi):   # voxels lo .. hi of level 0: only the 128^3 chunks touched are fetched; each into a shard file that holds nothing else
    Z = f"{OUT}/l0"
    if not os.path.exists(Z + "/zarr.json"): open(Z + "/zarr.json", "wb").write(get("zarr.json"))
    need = {}
    for c in np.ndindex(*[hi[k] // 128 - lo[k] // 128 + 1 for k in range(3)]): g = [lo[k] // 128 + c[k] for k in range(3)]; need.setdefault(tuple(v // 8 for v in g), []).append(tuple(v % 8 for v in g))
    for s, cs in need.items():
        p = "c/%d/%d/%d" % s
        if s not in IDX: b = get(p, -(512 * 16 + 4)); IDX[s] = np.frombuffer(b[:8192], "<u8").reshape(8, 8, 8, 2)
        ix = np.full((8, 8, 8, 2), 2 ** 64 - 1, np.uint64); body = b""
        for c in cs:
            a, n = (int(v) for v in IDX[s][c])
            if a == 2 ** 64 - 1: continue
            ix[c] = (len(body), n); body += get(p, a, a + n - 1)
        q = ix.tobytes(); os.makedirs(os.path.dirname(Z + "/" + p), exist_ok=True); open(Z + "/" + p, "wb").write(body + q + struct.pack("<I", crc(q)))
    n = [hi[k] - lo[k] + 1 for k in range(3)]; subprocess.run([UW, "box", Z, *map(str, lo), *map(str, n), Z + "/b.u8"], check=True, stdout=subprocess.DEVNULL); return np.fromfile(Z + "/b.u8", np.uint8).reshape(n)
pl = []; key = []
for D in sys.argv[3:]:
    B = [int(float(v)) for v in open(D + "/box.txt").read().split()[:6]]; o = np.array(B[::2]); n = np.array(B[1::2]) - o; N = np.load(D + "/norm.npy"); a, b = ((N[:, c].astype("f4") - 1) / 127 - 1 for c in (0, 1)); nv = np.stack([1 - abs((a + b) / 2) - abs((a - b) / 2), (a + b) / 2, (a - b) / 2]); nv /= np.linalg.norm(nv, axis=0)
    Z = np.load(D + "/v3.npz"); S = np.where(Z["num"] > -32768, Z["num"] + Z["phi"].astype("f4") / 254, np.nan); Q = np.load(D + "/faults-new.npz"); inn = lambda P: ((P > 70) & (P < n - 70)).all(1); k = np.nonzero(inn(Q["at"]))[0]
    for i in rng.choice(k, 10, replace=False): pl.append((D, o, n, nv, S, Q["at"][i], "cut " + str(Q["kind"][i])))
    g = lambda q: np.memmap(f"{D}/fit-{q}.u8", np.uint8, "r", shape=tuple(n // 2))[2::4, 1::2, 1::2].astype("f4"); t = {q: g(q) / 255 for q in ("t1", "t2", "t3", "t4", "t5")}; sp = g("sp"); q = nv[0] ** 2 * (1 - t["t1"] - t["t2"]).clip(0, 1) + nv[1] ** 2 * t["t1"] + nv[2] ** 2 * t["t2"] + 2 * (nv[0] * nv[1] * (t["t3"] - .5) + nv[0] * nv[2] * (t["t4"] - .5) + nv[1] * nv[2] * (t["t5"] - .5)); den = np.where(sp > 0, 4 / np.maximum(sp, 1) * np.sqrt(q.clip(0, 1)), 0)
    z, y, x = np.nonzero((N[:, 2] > 127) & (N[:, 0] > 0) & (den > 1 / 45) & (den < 1 / 6)); C = np.stack([z * 8 + 4., y * 4 + 2., x * 4 + 2.], 1); k = np.nonzero(inn(C))[0]; k = rng.choice(k, 40000, replace=False); C = C[k]; W = nv[:, z[k], y[k], x[k]].T; d = np.zeros(len(k))
    at = lambda P: S[tuple(np.rint((P - 1) / 2).astype(int).T)]; dd = np.stack([den[tuple(((C + W * s) // np.array([8, 4, 4])).astype(int).T)] for s in range(-20, 21, 8)]).mean(0) * 45; T = abs(at(C + W * 22.5) - at(C - W * 22.5)) / dd; w = np.nonzero((T < .75) | (T > 1.25))[0]
    for i in rng.choice(w, 10, replace=False): pl.append((D, o, n, nv, S, C[i], f"count {'few' if T[i] < .75 else 'many'} ours {T[i] * dd[i]:.2f} ufsm {dd[i]:.2f}"))
    print(D, "windows wrong", round(len(w) / np.isfinite(T).sum(), 3), "few", round(float((T < .75).mean()), 3), flush=True)
order = rng.permutation(len(pl)); COL = [(255, 90, 60), (60, 200, 255), (255, 215, 0)]
for j, i in enumerate(order):
    D, o, n, nv, S, P, what = pl[i]; ct = np.memmap(D + "/ct.u8", np.uint8, "r", shape=tuple(n)); c = tuple((P // np.array([8, 4, 4])).astype(int)); u = nv[(slice(None),) + c].astype("f8"); t = np.array([1., 0, 0]) if abs(u[0]) < .7 else np.array([0, 1., 0]); t -= (t @ u) * u; t /= np.linalg.norm(t); K = 6
    v, h = np.meshgrid((np.arange(128 * K) + .5) / K - 64, (np.arange(96 * K) + .5) / K - 48, indexing="ij"); X = P[:, None, None] + t[:, None, None] * v + u[:, None, None] * h; im = map_coordinates(ct, X - .5, order=1); l = np.percentile(im[im > 0], [2, 99.5]) if (im > 0).any() else (0, 255); sc = lambda a, l: ((a.astype(float) - l[0]) / (l[1] - l[0]) * 255).clip(0, 255).astype(np.uint8); A = Image.fromarray(sc(im, l)).convert("RGB"); R = np.array(A)
    f = lambda q: q; G = X / 2 - .5; bs = np.floor(G).astype(int); fr = G - bs; cs = []
    for e in np.ndindex(2, 2, 2): cs.append(S[tuple(np.clip(bs[k] + e[k], 0, S.shape[k] - 1) for k in range(3))])
    cs = np.array(cs); sprd = np.nanmax(cs, 0) - np.nanmin(cs, 0); val = sum(cs[q] * np.prod([np.where(e[k], fr[k], 1 - fr[k]) for k in range(3)], 0) for q, e in enumerate(np.ndindex(2, 2, 2))); val[~(sprd < .9)] = np.nan; fl = np.floor(val)
    for ax in (0, 1):
        s0 = (slice(0, -1), slice(None)) if ax == 0 else (slice(None), slice(0, -1)); p = np.diff(fl, axis=ax); e = np.isfinite(p) & (abs(p) == 1); no = np.nan_to_num(np.maximum(fl[1:] if ax == 0 else fl[:, 1:], fl[s0])).astype(int); q, r = np.nonzero(e)
        for w in range(2): R[np.minimum(q + w, R.shape[0] - 1), r] = np.array(COL)[no[q, r] % 3]
    X0 = (P + o)[:, None, None] * 4 + (X - P[:, None, None]) * 4; lo = np.floor(X0.min((1, 2))).astype(int) - 1; hi = np.ceil(X0.max((1, 2))).astype(int) + 1; b0 = level0(lo.tolist(), hi.tolist()); i0 = map_coordinates(b0, X0 - lo[:, None, None] - .5, order=1); C0 = Image.fromarray(sc(i0, np.percentile(i0[i0 > 0], [2, 99.5]) if (i0 > 0).any() else (0, 255))).convert("RGB")
    M = Image.new("RGB", (3 * 96 * K + 20, 128 * K + 22), (255, 255, 255)); d_ = ImageDraw.Draw(M)
    for q, (a, tx) in enumerate(((A, "9.6 um"), (Image.fromarray(R), "our surfaces"), (C0, "2.4 um"))):
        q *= 96 * K + 10; M.paste(a, (q, 22)); d_.text((q + 4, 2), f"{j + 1:02d}  {tx}", fill=(0, 0, 0), font=F)
        for s in (-1, 1): d_.line([(q + 48 * K + s * 14, 22 + 64 * K), (q + 48 * K + s * 30, 22 + 64 * K)], fill=(0, 255, 0), width=2); d_.line([(q + int((48 + s * 22.5) * K), 22 + 64 * K - 8), (q + int((48 + s * 22.5) * K), 22 + 64 * K + 8)], fill=(0, 255, 0), width=2)
    M.save(f"{OUT}/place{j + 1:02d}.jpg", quality=90); key.append(f"{j + 1}\t{D}\t" + "\t".join(f"{v:.0f}" for v in P) + f"\t{what}"); print(j + 1, flush=True)
open(OUT + "/key.tsv", "w").write("\n".join(key) + "\n")
