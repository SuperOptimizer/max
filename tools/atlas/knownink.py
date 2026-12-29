"""knownink.py OUT BOX.. : (on a rented machine) the three nets' public maps of Paris 4 against ink drawn there before by people: the organisers' labels (org) and the 2023 columns (gp23), both volumes of 128^3 chunks at 9.6 um (255 ink, 1 drawn blank).
Needs beside it org/ and gp23/ (chunks z.y.x, .zarray) and BASE in the environment (the folder of the maps). A pixel counts where a label lies within 3 voxels of the surface. AUC by net, errors over places of 3 mm; OUT-BOX.npz: the pieces with the most label, maps and labels side by side for the eye"""
import io, json, os, re, sys, urllib.request, numpy as np, pyarrow.parquet as pq, zstandard
OUT = sys.argv[1]; U = os.environ["BASE"]; N = 92
def get(u):
    for k in range(4):
        try: return urllib.request.urlopen(u, timeout=120).read()
        except Exception:
            if k == 3: raise
def vol(d, p, n=128):
    k = np.rint(p).astype(np.int64); c = k // n; key = c @ np.array([1 << 40, 1 << 20, 1]); o = np.argsort(key, kind="stable"); st = np.r_[np.unique(key[o], return_index=True)[1], len(o)]; out = np.zeros(len(p), "u1")
    for a, b in zip(st[:-1], st[1:]):
        I = o[a:b]; e = c[I[0]]; w = d + "/" + ".".join(map(str, e))
        if w not in V: V[w] = np.frombuffer(zstandard.ZstdDecompressor().decompressobj().decompress(open(w, "rb").read()), "u1").reshape(n, n, n) if os.path.exists(w) else None
        if V[w] is not None: out[I] = V[w][tuple((k[I] - e * n).T)]
    return out
def auc(s, y):
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); q = s[o]; u, i, c = np.unique(q, return_inverse=True, return_counts=True); e = np.cumsum(c) - (c - 1) / 2; r[o] = e[i]; n = y.sum(); return (r[y].sum() - n * (n + 1) / 2) / max(n * (len(s) - n), 1)
V = {}; R = {"org": [], "gp23": []}; L = [n for n in re.findall(r'href="([^"]*\.parquet)"', get(U + "/maps/").decode())]
for box in sys.argv[2:]:
    z = np.load(io.BytesIO(get(f"{U}/boxes/{box}.npz")), allow_pickle=False); ids = z["rows"]; q = np.cumsum(np.ascontiguousarray(z["x"].T).reshape(-1).view("<i4").reshape(len(ids), N, N, 3), axis=2, dtype="i4"); X = np.where(q == -(1 << 30), np.nan, q / 256.) * 2 - .5; J = json.loads(z["strip"].tobytes()); f = 8 * J["um"] / 9.362; at = {tuple(map(int, divmod(int(i), 1000000))): k for k, i in enumerate(ids)}; best = []; V.clear(); print(box, len(ids), "pieces, um", J["um"], flush=True)
    for m in [n for n in L if n.startswith(box)]:
        t = pq.read_table(io.BytesIO(get(f"{U}/maps/{m}")), columns=["id", "top", "left", "height", "width", "v3_core", "v4_core", "st_core", "mask"])
        for i in range(t.num_rows):
            r, c = map(int, re.search(r"-r(\d+)-c(\d+)", t["id"][i].as_py()).groups()); k = at.get((r, c))
            if k is None: continue
            T, Q, h, w = (t[a][i].as_py() for a in ("top", "left", "height", "width")); M = np.stack([np.frombuffer(t[a][i].as_buffer(), "u1").reshape(h, w) for a in ("v3_core", "v4_core", "st_core", "mask")]).astype("f4")[:, 2::4, 2::4]
            y, x = np.meshgrid((T + np.arange(2, h, 4) + .5) / f - .5 - r, (Q + np.arange(2, w, 4) + .5) / f - .5 - c, indexing="ij"); a, b = np.clip(y.astype(int), 0, N - 2), np.clip(x.astype(int), 0, N - 2); u, v = (y - a)[..., None], (x - b)[..., None]; Y = X[k]
            P = (Y[a, b] * (1 - u) + Y[a + 1, b] * u) * (1 - v) + (Y[a, b + 1] * (1 - u) + Y[a + 1, b + 1] * u) * v; n = np.cross(Y[a, b + 1] - Y[a, b], Y[a + 1, b] - Y[a, b]); n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6); ok = (M[3] > 0) & np.isfinite(P).all(-1) & np.isfinite(n).all(-1)
            if not ok.any(): continue
            for s in R:
                D = np.stack([vol(s, (P + e * n)[ok]) for e in range(-3, 4)]); ink = (D > 127).any(0); blank = (D == 1).any(0) & ~ink; k2 = ink | blank
                if not k2.any(): continue
                F = np.zeros(ok.shape, "u1"); F[ok] = np.where(ink, 255, np.where(blank, 1, 0)); g = F > 0; pl = ((T + np.arange(2, h, 4))[:, None] // 320 * 100000 + (Q + np.arange(2, w, 4))[None] // 320); R[s].append(np.stack([np.broadcast_to(pl, g.shape)[g], F[g] > 127, *[(M[j][g] - 1) / 254 for j in range(3)]], 1).astype("f8"))
                if s == "org": best.append((int((F > 127).sum()), T, Q, M[:3].mean(0), M[3] > 0, F))
    best.sort(key=lambda e: -e[0]); np.savez_compressed(f"{OUT}-{box}.npz", **{f"p{j}_{a}": v for j, e in enumerate(best[:60]) for a, v in zip(("at", "mean", "ok", "lab"), (np.array(e[1:3]), e[3].astype("f4"), e[4], e[5]))})
    for s, A in R.items():
        if not A: print("  ", s, "no label met"); continue
        A = np.concatenate(A); y = A[:, 1] > 0; S = np.c_[A[:, 2:], A[:, 2:].mean(1)]; pl = A[:, 0]; U_ = np.unique(pl); g = np.random.default_rng(0); idx = {p: np.flatnonzero(pl == p) for p in U_}; B = [[auc(S[I, j], y[I]) for j in range(4)] for I in (np.concatenate([idx[p] for p in g.choice(U_, len(U_))]) for _ in range(30))]
        print("  ", s, "so far: %.2f cm2 with a label, ink %.2f, %d places of 3 mm" % (len(y) * (4 * 9.362e-4) ** 2, y.mean(), len(U_)), "AUC", *("%s %.3f +- %.3f" % (n, auc(S[:, j], y), np.std([b[j] for b in B])) for j, n in enumerate(("V3", "V4", "Studio", "mean"))), "; mean on ink %.2f, on blank %.2f" % (S[y, 3].mean(), S[~y, 3].mean()), flush=True)
