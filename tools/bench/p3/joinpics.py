"""joinpics.py pick MAP UMB J K0 K1 WALLS.npz WALLVOTE OUT [N 40] [PUBDIR] | draw OUT RAWDIR [NAME ..] | open OUT ANSWERS: the doubtful joins as pictures, one plain question each (docs/wsm.md, "Forty joins for the eye")
pick: the largest blocks whose count the fibres speak against or are silent on (WALLVOTE.tsv, .npz; WALLS.npz: wallvote.py's OUT-walls.npz), blocks that share half of their patches with a larger one left out; in each the one place of its wall where the layers lie furthest apart, so that an eye can tell: chosen without a look at what the fibres say there. OUT/key.json: which line is ours (by lot, not to be read before the answers are in)
draw: OUT/NAME.jpg, for a phone: the CT cut across the layers (4.8 um), 6 mm along the sheet, 1 mm deep and twice as high; the same with the way of line A, the same with the way of line B
open: ANSWERS: lines "NAME A|B|?": beside the key, with the block's cm2"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); AV, sys.argv = sys.argv, sys.argv[:1]
HL = 40; SEED = 1226; C = .018724   # map pixels (.075 mm) to each side of the wall
def geo(J, ks): at = [0]; c = []; [(c.append(np.load(f"{J}/{k}.geo.npz")["c"]), at.append(at[-1] + os.path.getsize(f"{J}/{k}.n") // 4)) for k in ks]; return np.array(at), c
def line(S, r, pa):   # a wall place -> both ways over it, along x 5 x 3, from the known side to the far one; how far apart they are there
    ax, T, dl, u, v = int(r[4]), r[5], int(r[13]), int(r[17]), int(r[18]); X = S.X; h, w = X.shape[:2]
    if not (HL * 2 + 12 < u < w - HL * 2 - 12 and HL * 2 + 12 < v < h - HL * 2 - 12): return None
    t = np.arange(-HL * 2, HL * 2 + 1); L = np.asarray(X[v, u + t] if ax == 0 else X[v + t, u], "f8"); d = np.linalg.norm(L - pa, axis=1); i = int(np.nanargmin(d)) if np.isfinite(d).any() else -1
    if i < 0 or d[i] > 25 or abs(t[i]) < 4: return None
    s = -1 if t[i] > 0 else 1; m = int(round(t[i] / 2)); q = m + s * np.arange(-HL, HL + 1); cr = np.arange(-2, 3); P = np.stack([np.asarray(X[v + c, u + q] if ax == 0 else X[v + q, u + c], "f8") for c in cr], 1)
    if not np.isfinite(P).all() or np.linalg.norm(np.diff(P[:, 2], axis=0), axis=1).max() > 12: return None
    f = lambda A: np.stack([gf(A[..., k], (3, 1), mode="nearest") for k in range(3)], -1); Q = f(P); n = np.cross(np.gradient(Q, axis=0), np.gradient(Q, axis=1)); n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-9); jy, jx = ((v, u + q) if ax == 0 else (v + q, u)); jy, jx = (np.broadcast_to(np.asarray(a) // 8, q.shape) for a in (jy, jx)); t0 = S.T[jy, jx]
    if not np.isfinite(t0).all() or abs(np.diff(t0)).max() > .5: return None
    d, i = S.TR.query(np.c_[Q[:, 2], (t0 + dl) * 200.], distance_upper_bound=60); ok = np.isfinite(d); i = np.where(ok, i, 0); nq = S.GN[i]; c = (nq * n[:, 2]).sum(1); e = ((S.TR.data[i, :3] - Q[:, 2]) * nq).sum(1) / np.where(abs(c) < .5, np.nan, c); ok &= np.isfinite(e) & (abs(e) > 1.5) & (abs(e) < 25); far = np.arange(len(q)) > HL + 3
    if ok[far].mean() < .95: return None
    sg = np.sign(np.median(e[far & ok])); ok &= np.sign(e) == sg
    if ok[far].mean() < .95: return None
    e = gf(np.interp(np.arange(len(q)), np.nonzero(ok)[0], e[ok]), 2, mode="nearest"); b = np.clip((np.arange(len(q)) - HL + 6) / 12, 0, 1); b = b * b * (3 - 2 * b); return P, P + (e * b)[:, None, None] * n, float(np.percentile(abs(e[far]), 10))
def pick(M, UMB, J, K0, K1, WL, WV, OUT, N="40", PUB=""):
    import flat; from scipy.spatial import cKDTree; S = flat.Strip(M, UMB); E = S.P; a = np.full(E.shape, np.nan); a[1:-1, 1:-1] = np.cross(E[1:-1, 2:] - E[1:-1, :-2], E[2:, 1:-1] - E[:-2, 1:-1]); a /= np.maximum(np.linalg.norm(a, axis=2, keepdims=True), 1e-9); S.GN = np.nan_to_num(a[S.g])
    at, c = geo(J, range(int(K0), int(K1) + 1)); place = lambda p: (lambda k: c[k][int(p) - at[k]] if int(p) - at[k] < len(c[k]) else np.full(3, np.nan))(int(np.searchsorted(at, p, side="right")) - 1); R = np.load(WL)["R"]; Z = np.load(WV + ".npz"); no = None
    if PUB: import eye; no = cKDTree(np.concatenate([eye.mesh(PUB, f[:-6])[0][::7] for f in os.listdir(PUB) if f.endswith("g137-s137.x.tif")]))
    T = [l.split("\t") for l in open(WV + ".tsv").read().splitlines()]; first = {}; B = []
    for i, f in enumerate(T): p = list(dict.fromkeys(q[0] for q in T)).index(f[0]); first.setdefault(p, i); B.append((p, i - first[p], float(f[1]), f[11], int(f[4]), f[2], f[3], i))
    q = [b for b in B if b[3] in ("against", "silent")]; print(len(q), "blocks", round(sum(b[2] for b in q)), "cm2 in the lists"); took = np.zeros(at[-1], bool); G = []; rng = np.random.default_rng(SEED); tot = 0.
    for p, r, cm, vd, dl, tu, sl, i in sorted(q, key=lambda b: -b[2]):
        nd = Z["node"][Z["at"][i]:Z["at"][i + 1]]; ov = took[nd].mean()
        if ov > .5: print(f"{T[i][0]} {cm} cm2 {vd}: {ov:.2f} of it is in a larger one"); continue
        w = np.nonzero((R[:, 0] == p) & (R[:, 1] == r))[0]; w = rng.permutation(w)[:400]; best = None
        for j in w:
            x = R[j, 14:17]
            if no is not None and no.query(x)[0] * C < 5: continue
            l = line(S, R[j], place(R[j, 10]))
            if l is not None and (best is None or l[2] > best[0]): best = (l[2], int(j), l)
        if best is None: print(f"{T[i][0]} {cm} cm2 {vd}: no place of {len(w)} that can be drawn"); continue
        took[nd] = True; tot += cm * (1 - ov); j = best[1]; G.append((dict(cm2=cm, verdict=vd, solve=T[i][0], asked=dl, turns=tu, slabs=sl, z=[round(float(v) * 8) for v in R[j, 14:17]], column=int(R[j, 17]), row=int(R[j, 18]), ax=int(R[j, 4]), gap_um=round(best[0] * C * 1000), odds=float(R[j, 2]), patches=[int(v) for v in R[j, 10:13]]), best[2])); print(f"{len(G)}: {T[i][0]} {cm} cm2 {vd}, turns {tu}: the ways part by {best[0] * C * 1000:.0f} um", flush=True)
        if len(G) == int(N): break
    os.makedirs(OUT, exist_ok=True); K = {}
    for k, i in enumerate(rng.permutation(len(G))): g, l = G[i]; o = "AB"[int(rng.integers(2))]; K[f"j{k + 1:02d}"] = dict(g, ours=o); np.savez(f"{OUT}/j{k + 1:02d}.npz", **dict(zip("AB" if o == "A" else "BA", l[:2])))
    json.dump(K, open(OUT + "/key.json", "w"), indent=0); print(len(K), f"places, {tot:.0f} cm2 of blocks between them")
def draw(OUT, RAW, *names):
    from PIL import Image, ImageDraw, ImageFont; import eye; N = len([f for f in os.listdir(OUT) if f.endswith(".npz")]); ft = lambda s: next((ImageFont.truetype(p, s) for p in ("C:/Windows/Fonts/segoeui.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf") if os.path.exists(p)), None) or ImageFont.load_default(s)
    for nm in names or sorted(f[:-4] for f in os.listdir(OUT) if f.endswith(".npz")):
        z = np.load(f"{OUT}/{nm}.npz"); x, y = (np.stack([gf(z[k][..., c], (1.5, 0), mode="nearest") for c in range(3)], -1) for k in "AB"); ref = np.stack([gf(((x + y) / 2)[..., c], (10, 1), mode="nearest") for c in range(3)], -1); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ref[:, 2], axis=0), axis=1))]; W = 1080; e = np.linspace(L[-1] / 2 - 160, L[-1] / 2 + 160, W) if L[-1] > 320 else np.linspace(0, L[-1], W); st = e[1] - e[0]; re = lambda a: np.stack([np.interp(e, L, a[:, i, k]) for i in range(5) for k in range(3)], 1).reshape(W, 5, 3); x, y, ref = re(x), re(y), re(ref)
        n = np.cross(np.gradient(ref, axis=0), np.gradient(ref, axis=1)); n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-9); D = np.arange(-27, 27.01, st); I = eye.ct(ref[:, :, None] + n[:, :, None] * D[None, None, :, None], RAW).mean(1).T[::-1]; lo, hi = np.percentile(I, [1, 99.7]); g = np.clip((I - lo) / (hi - lo) * 255, 0, 255).astype("u1"); H = 2 * len(D); g = Image.fromarray(g).resize((W, H), Image.BICUBIC).convert("RGB"); top, sep = 150, 74; F = Image.new("RGB", (W, top + 3 * (H + sep) + 52), (255, 255, 255)); d = ImageDraw.Draw(F); d.text((30, 18), f"{int(nm[1:])} of {N}: which line stays on one layer, A or B?", fill=(0, 0, 0), font=ft(40)); d.text((30, 78), "Follow the layer from the arrow on the left. Answer A, B or ?", fill=(60, 60, 60), font=ft(32))
        px = lambda P: ((27 - ((P[:, 2] - ref[:, 2]) * n[:, 2]).sum(1)) / st * 2)
        for k, (P, col, tx) in enumerate(((None, None, "without a line"), (x, (255, 120, 0), "A"), (y, (0, 120, 255), "B"))):
            Y = top + k * (H + sep); d.text((30, Y + 6), tx, fill=col or (0, 0, 0), font=ft(44 if k else 34)); Y += sep - 8; F.paste(g, (0, Y)); r = px(x if P is None else P)
            if P is not None: [d.ellipse((i - 4, Y + r[i] - 4, i + 4, Y + r[i] + 4), fill=col) for i in range(10, W, 26) if 0 < r[i] < H]
            r0 = Y + float(np.median(px(x)[:30])); d.polygon([(0, r0 - 16), (26, r0), (0, r0 + 16)], fill=(255, 220, 0))
        d.text((30, F.size[1] - 44), f"{e[-1] * C - e[0] * C:.1f} mm of papyrus, cut across the layers; heights drawn twice as large", fill=(90, 90, 90), font=ft(28)); F.save(f"{OUT}/{nm}.jpg", quality=88); print(nm, F.size, f"{st * C * 1000:.1f} um a pixel along", flush=True)
def open_(OUT, ANS):
    K = json.load(open(OUT + "/key.json")); C_ = {}
    for l in open(ANS):
        f = l.split()
        if len(f) > 1 and f[0] in K: q = K[f[0]]; r = "cannot tell" if f[1] not in "AB" else "as laid" if f[1] == q["ours"] else "the other way"; C_.setdefault(r, []).append(q["cm2"]); print(f[0], r, q["verdict"], q["cm2"], "cm2, turns", q["turns"])
    for r, v in C_.items(): print(r, len(v), f"{sum(v):.0f} cm2")
if __name__ == "__main__": from scipy.ndimage import gaussian_filter1d, gaussian_filter as gf; {"pick": pick, "draw": draw, "open": open_}[AV[1]](*AV[2:])
