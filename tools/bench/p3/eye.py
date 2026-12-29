"""eye.py draw MAP WALLS.npz SHEETS-wallsheet.npz DOUBT.txt PUBDIR OUT | show MAP PUBDIR OUT RAWDIR NAME.. | open OUT ANSWERS.tsv: walls looked at by eye, without knowing which surface is whose (docs/wsm.md, "Forty walls by eye")
draw: 20 places where our strip steps off a published sheet that runs on and the fibres speak against our count, 20 where they are silent, 10 without a wall; OUT/key.json (not to be read before the answers are written), OUT/order.txt
show: a picture a place: the CT (4.8 um) cut along the way over the wall, 7 mm x 1 mm, bare; the same with the two surfaces as lines, A orange, B blue (whose is drawn by lot); flattened along A; flattened along B
open: the answers beside the key"""
import sys, os, json, numpy as np
AV = sys.argv; HL = 47; SEED = 1226   # pixels of the map to both sides: 3.5 mm
def strip(M): h, w, u0, v0, Q = [f(v) for f, v in zip((int, int, float, float, float), open(M + ".txt").read().split())]; return np.memmap(M + ".xyz.f4", "f4", "r", shape=(h, w, 3))
def mesh(D, q):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None; P = np.stack([np.asarray(Image.open(f"{D}/{q}.{a}.tif"), "f8") for a in "zyx"], 2); ok = (P > 0).all(2); P = (P + .5) / 8 - .5; P[~ok] = np.nan; n = np.zeros(P.shape); n[1:-1, 1:-1] = np.cross(P[1:-1, 2:] - P[1:-1, :-2], P[2:, 1:-1] - P[:-2, 1:-1]); l = np.linalg.norm(n, axis=2); g = ok & np.isfinite(l) & (l > 1e-6); return P[g], n[g] / l[g][:, None]
def off(T, n, x):   # signed distance of places from a mesh along its normal
    d, j = T.query(np.nan_to_num(x, nan=-1e6), distance_upper_bound=14); f = np.isfinite(d); j = np.where(f, j, 0); e = x - T.data[j]; s = (e * n[j]).sum(-1); lat = np.sqrt(np.maximum((e * e).sum(-1) - s * s, 0)); return np.where(f & (lat < 3), s, np.nan), n[j]
def draw(M, WL, SH, DB, PUB, OUT):
    from scipy.spatial import cKDTree
    X = strip(M); h, w = X.shape[:2]; R = np.load(WL)["R"]; z = np.load(SH); t, S, N = z["t"], z["S"], z["names"]; pc = np.loadtxt(DB + ".places", skiprows=1); vd = [l.split("\t")[0] for l in open(DB).read().split("\n")[2:] if l]; at = {}
    for r in pc: at[(int(r[5]), int(r[6]))] = vd[int(r[0])]
    v = np.array([at.get((int(r[17]), int(r[18])), "") for r in R]); g = np.array([str(q).endswith("g137-s137") for q in N])[np.maximum(S, 0)]; rng = np.random.default_rng(SEED); got = []; print("steps off a sheet, by the fibres' word:", {k: int(((abs(t) == 1) & ~g & (v == k)).sum()) for k in ("against", "silent", "for", "")})
    P = np.array([X[int(r[18]), int(r[17])] for r in R], "f8")
    def take(idx, kind, n):
        for i in rng.permutation(idx):
            if sum(q["kind"] == kind for q in got) >= n: break
            if all(q["sheet"] != str(N[S[i]]) or np.linalg.norm(np.array(q["p"]) - P[i]) > 534 for q in got): got.append(dict(kind=kind, sheet=str(N[S[i]]), u=int(R[i, 17]), v=int(R[i, 18]), ax=int(R[i, 4]), p=P[i].tolist(), step=int(t[i]), odds=float(R[i, 2])))
    ins = (R[:, 17] > HL + 8) & (R[:, 17] < w - HL - 8) & (R[:, 18] > HL + 8) & (R[:, 18] < h - HL - 8); st = (abs(t) == 1) & ins
    take(np.nonzero(st & ~g & (v == "against"))[0], "against", 20); take(np.nonzero(st & ~g & (v == "silent"))[0], "silent", 20); rec = []; W_ = cKDTree(np.c_[R[:, 17], R[:, 18]])
    names = [str(N[q]) for q in np.unique(S[S >= 0]) if not str(N[q]).endswith("g137-s137")]; k = 0; ms = {}; tr = 0; lo = np.asarray(X[HL + 10:h - HL - 10:8, HL + 10:w - HL - 10:8]); jj = np.argwhere(np.isfinite(lo[..., 0])); TR = cKDTree(lo[jj[:, 0], jj[:, 1]]); jj = jj * 8 + HL + 10
    while k < 10 and tr < 4000:   # places without a wall
        tr += 1; q = names[rng.integers(len(names))]
        if not os.path.exists(f"{PUB}/{q}.x.tif"): continue
        if q not in ms: ms[q] = mesh(PUB, q)
        p, n = ms[q]
        if len(p) < 2000: continue
        c = p[rng.integers(len(p))]; d, i = TR.query(c)
        if d > 30: continue
        a, b = jj[i]; ax = int(rng.integers(2)); u = b + (np.arange(-HL, HL + 1) if ax == 0 else 0) * np.ones(2 * HL + 1, int); y = a + (np.arange(-HL, HL + 1) if ax == 1 else 0) * np.ones(2 * HL + 1, int); s, _ = off(cKDTree(p), n, X[y, u].astype("f8"))
        if np.isnan(s).mean() > .05 or np.nanmax(abs(s)) > 2 or W_.query([b, a])[0] < 67 or any(r["sheet"] == q for r in got): continue
        got.append(dict(kind="none", sheet=q, u=int(b), v=int(a), ax=ax, p=X[a, b].astype(float).tolist(), step=0, odds=0.)); k += 1
    o = rng.permutation(len(got)); K = {}
    for i, j in enumerate(o): K[f"e{i:02d}"] = dict(got[j], ours="AB"[int(rng.integers(2))], turn=int(rng.integers(2)))
    i = np.nonzero(st & g)[0]; c = []   # the sheet of the letter row, for the record only
    for j in rng.permutation(i):
        if len(c) < 10 and all(np.linalg.norm(P[j] - P[q]) > 160 for q in c): c.append(j)
    for i, j in enumerate(c): K[f"g{i:02d}"] = dict(kind="g137", sheet=str(N[S[j]]), u=int(R[j, 17]), v=int(R[j, 18]), ax=int(R[j, 4]), p=P[j].tolist(), step=int(t[j]), odds=float(R[j, 2]), ours="AB"[int(rng.integers(2))], turn=int(rng.integers(2)))
    os.makedirs(OUT, exist_ok=True); json.dump(K, open(OUT + "/key.json", "w"), indent=0); open(OUT + "/order.txt", "w").write("\n".join(K) + "\n"); print({k: sum(q["kind"] == k for q in K.values()) for k in ("against", "silent", "none", "g137")}, "sheets", len({q["sheet"] for q in K.values()}))
def ct(p, RAW):   # places in cells -> CT of level 1, linear
    import urllib.request as U, urllib.error; from concurrent.futures import ThreadPoolExecutor; from scipy.ndimage import map_coordinates
    q = (p + .5) * 4 - .5; k = np.unique(np.concatenate([np.unique(((q.reshape(-1, 3) + d).astype("i8") >> 7), axis=0) for d in ((0, 0, 0), (1, 1, 1))]), axis=0); os.makedirs(RAW, exist_ok=True); u = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis3/volumes/20260427095331-2.400um-0.2m-78keV-masked.zarr/1/"; lo = k.min(0) * 128; V = np.zeros((k.max(0) + 1) * 128 - lo, "u1")
    def one(c):
        f = f"{RAW}/{c[0]}_{c[1]}_{c[2]}"
        if not os.path.exists(f):
            for _ in range(8):
                try: b = U.urlopen(f"{u}{c[0]}/{c[1]}/{c[2]}", timeout=60).read(); break
                except urllib.error.HTTPError as e:
                    if e.code in (403, 404): b = b""; break
                except OSError: pass
            else: raise SystemExit("chunk")
            g = f"{f}.{os.getpid()}"; open(g, "wb").write(b); os.replace(g, f)
        b = np.fromfile(f, "u1")
        if len(b) == 128 ** 3: o = c * 128 - lo; V[o[0]:o[0] + 128, o[1]:o[1] + 128, o[2]:o[2] + 128] = b.reshape(128, 128, 128)
    with ThreadPoolExecutor(16) as e: list(e.map(one, k))
    return map_coordinates(V, (q - lo).reshape(-1, 3).T, order=1, mode="nearest", output="f4").reshape(q.shape[:-1])
def show(M, PUB, OUT, RAW, *names):
    from PIL import Image, ImageDraw; from scipy.ndimage import gaussian_filter1d as gf; from scipy.spatial import cKDTree
    X = strip(M); K = json.load(open(OUT + "/key.json"))
    for nm in names or list(K):
        q = K[nm]; T = np.arange(-HL, HL + 1); C = np.arange(-2, 3); u, v, ax = q["u"], q["v"], q["ax"]; x = np.stack([np.asarray(X[(v + c if ax == 0 else v + T), (u + T if ax == 0 else u + c)], "f8") for c in C])   # 5 lines .3 mm across x along x 3
        for r in x:
            g = np.isfinite(r[:, 0]); [r.__setitem__((slice(None), k), np.interp(np.arange(len(r)), np.nonzero(g)[0], r[g, k])) for k in range(3)]
        p, n = mesh(PUB, q["sheet"]); s, nn = off(cKDTree(p), n, x); has = np.isfinite(s); y = x - np.where(has, s, 0)[..., None] * nn; m = np.isfinite(s[2])
        for r, g in zip(y, has):
            if g.sum() > 10: [r.__setitem__((slice(None), k), np.interp(np.arange(len(r)), np.nonzero(g)[0], r[g, k])) for k in range(3)]
        x, y = gf(x, 1.5, axis=1, mode="nearest"), gf(y, 1.5, axis=1, mode="nearest"); ref = gf((x + y) / 2, 12, axis=1, mode="nearest")
        if q["turn"]: x, y, ref, m = x[:, ::-1], y[:, ::-1], ref[:, ::-1], m[::-1]
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ref[2], axis=0), axis=1))]; e = np.arange(0, L[-1], .27); re = lambda a: np.stack([np.stack([np.interp(e, L, r[:, k]) for k in range(3)], 1) for r in a]); x, y, ref = re(x), re(y), re(ref); m = np.interp(e, L, m) > .99; D = np.arange(-26, 26.1, .27)
        def cut(P, sm):   # normal of the smoothed way, always turned as the published sheet's
            a = gf(P, sm, axis=1, mode="nearest"); t = np.gradient(a, axis=1); c = np.broadcast_to((a[-1] - a[0])[None], a.shape); c = gf(c, sm, axis=1, mode="nearest"); k = np.cross(t, c); k /= np.linalg.norm(k, axis=2, keepdims=True); k *= np.sign((k * nn[2, HL]).sum(-1).mean()); return k, ct(P[:, :, None] + k[:, :, None] * D[None, None, :, None], RAW).mean(0).T[::-1]
        kr, I = cut(ref, 60); A, B = (x, y) if q["ours"] == "A" else (y, x); _, IA = cut(A, 40); _, IB = cut(B, 40); lo, hi = np.percentile(I, [1, 99.5]); im = lambda J: np.repeat(np.clip((J - lo) / (hi - lo) * 255, 0, 255).astype("u1")[..., None], 3, 2); O = im(I); H = len(D)
        for P, col in ((A, (255, 150, 0)), (B, (0, 170, 255))):
            d = ((P[2] - ref[2]) * kr[2]).sum(1); r = np.clip(np.rint((26 - d) / .27).astype(int), 1, H - 2); i = np.nonzero(m)[0]; i = i[(i // 6) % 2 == (0 if col[0] else 1)]; O[r[i], i] = col; O[r[i] - 1, i] = col
        tick = lambda J: (J.__setitem__((slice(H // 2, H // 2 + 1), slice(0, 14)), (255, 255, 0)), J.__setitem__((slice(H // 2, H // 2 + 1), slice(-14, None)), (255, 255, 0)), J)[2]; gap = np.full((8, O.shape[1], 3), 90, "u1"); F = np.concatenate([im(I), gap, O, gap, tick(im(IA)), gap, tick(im(IB))]); f = Image.fromarray(F); d = ImageDraw.Draw(f); [d.text((4, 4 + i * (H + 8)), s_, fill=(255, 255, 255)) for i, s_ in enumerate((nm, "A orange, B blue", "along A", "along B"))]; f.save(f"{OUT}/{nm}.png"); print(nm, f.size, flush=True)
def open_(OUT, ANS):
    K = json.load(open(OUT + "/key.json")); print("place\tkind\tours\tanswer\tmeaning\tCT\tsheet\todds"); C = {}
    for l in open(ANS).read().split("\n"):
        f = l.split("\t")
        if len(f) < 3 or f[0] not in K: continue
        q = K[f[0]]; o = q["ours"]; r = "ours leaves, published keeps" if f[1] in "AB" and f[1] != o else "ours keeps, published leaves" if f[1] in "AB" else f[1]; C.setdefault(q["kind"], {}).setdefault(r, []).append(f[2]); print("\t".join([f[0], q["kind"], o, f[1], r, f[2], q["sheet"], f"{q['odds']:.2f}"]))
    for k, v in C.items(): print(k, {a: (len(b), {c: b.count(c) for c in sorted(set(b))}) for a, b in v.items()})
if __name__ == "__main__": {"draw": draw, "show": show, "open": open_}[AV[1]](*AV[2:])
