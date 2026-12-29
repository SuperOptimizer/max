"""twolines.py: sections of a scan with two unwraps drawn in. draw(vol, p, n, A, B, out): two planes through the point p (voxels z y x of the level the strips are told in): along the sheet at one height, and up the scroll; scan left, both lines right.
A, B: lists of (grid h w 3, values h w or None, colour, width); a grid's cells of four finite corners are cut by the plane (marching squares); a value is written at some of the pieces"""
import numpy as np, urllib.request, os, time
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageDraw, ImageFont
class Vol:   # a raw zarr of 128^3 chunks over HTTPS; f: how many of its voxels are one of the strips'
    def __init__(s, url, f, cache): s.u, s.f, s.d, s.C = url, f, cache, {}; os.makedirs(cache, exist_ok=True); s.ex = ThreadPoolExecutor(12)
    def get(s, k):
        if k in s.C: return
        p = f"{s.d}/{k[0]}_{k[1]}_{k[2]}.npy"
        if os.path.exists(p): s.C[k] = np.load(p); return
        for t in range(5):
            try: b = urllib.request.urlopen(f"{s.u}/{k[0]}/{k[1]}/{k[2]}", timeout=60).read(); s.C[k] = np.frombuffer(b, "u1").reshape(128, 128, 128); np.save(p, s.C[k]); return
            except urllib.error.HTTPError as e:
                if e.code in (403, 404): s.C[k] = np.zeros((128, 128, 128), "u1"); return
            except OSError: time.sleep(2 ** t)
        raise SystemExit("no scan")
    def at(s, q):   # q: ... 3, strips' voxels; trilinear
        q = (q + .5) * s.f - .5; sh = q.shape[:-1]; q = np.maximum(q.reshape(-1, 3), 0); i = np.floor(q).astype(int); w = q - i; v = np.zeros(len(q))
        ks = np.unique(np.concatenate([(i + o) >> 7 for o in ((0, 0, 0), (1, 1, 1))] + [(i + np.array(o)) >> 7 for o in np.ndindex(2, 2, 2)]), axis=0); list(s.ex.map(s.get, [tuple(int(a) for a in k) for k in ks]))
        for o in np.ndindex(2, 2, 2):
            j = i + np.array(o); k = j >> 7; r = j & 127; g = np.prod(np.where(np.array(o), w, 1 - w), 1); key = (k[:, 0] << 40) + (k[:, 1] << 20) + k[:, 2]; u, inv = np.unique(key, return_inverse=True)
            for a, e in enumerate(u):
                m = inv == a; c = s.C[(int(e >> 40), int(e >> 20 & 0xfffff), int(e & 0xfffff))]; v[m] += g[m] * c[r[m, 0], r[m, 1], r[m, 2]]
        return v.reshape(sh)
def cut(G, V, p, eu, ev, en, R):   # pieces of the grid in the plane p + u eu + v ev, |u|, |v| < R: (u0 v0 u1 v1), value
    d = G - p; near = np.nonzero((np.nanmax(abs(np.where(np.isfinite(d), d, 1e9)), -1) < R * 1.8 + 30))
    if not len(near[0]): return np.zeros((0, 4)), np.zeros(0)
    a0, a1, b0, b1 = max(near[0].min() - 1, 0), near[0].max() + 2, max(near[1].min() - 1, 0), near[1].max() + 2; g = d[a0:a1, b0:b1]; val = V[a0:a1, b0:b1] if V is not None else None
    s, u, v = g @ en, g @ eu, g @ ev; c = [(slice(None, -1), slice(None, -1)), (slice(None, -1), slice(1, None)), (slice(1, None), slice(1, None)), (slice(1, None), slice(None, -1))]; S, U_, V_ = (np.stack([x[t] for t in c], -1) for x in (s, u, v)); ok = np.isfinite(S).all(-1) & (S.min(-1) < 0) & (S.max(-1) >= 0) & (np.ptp(U_, -1) < 60) & (np.ptp(V_, -1) < 60)
    S, U_, V_ = S[ok], U_[ok], V_[ok]; W = val[c[0]][ok] if val is not None else np.zeros(ok.sum()); L, Q = [], []
    for i in range(len(S)):
        P = []
        for a in range(4):
            b = (a + 1) % 4
            if (S[i, a] < 0) != (S[i, b] < 0): t = S[i, a] / (S[i, a] - S[i, b]); P.append((U_[i, a] + t * (U_[i, b] - U_[i, a]), V_[i, a] + t * (V_[i, b] - V_[i, a])))
        if len(P) >= 2 and max(abs(P[0][0]), abs(P[0][1])) < R * 1.05: L.append(P[0] + P[1]); Q.append(W[i])
    return np.array(L).reshape(-1, 4), np.array(Q)
def draw(vol, p, n, A, B, out, R=150, z=3.4, title=""):
    n = n / np.linalg.norm(n); h = np.array([0, n[1], n[2]]); h /= np.linalg.norm(h); t = np.array([0, -h[2], h[1]]); up = np.array([1., 0, 0]); S = int(2 * R * z); T = []
    try: ft = ImageFont.truetype("arial.ttf", 17)
    except OSError: ft = ImageFont.load_default()
    for eu, ev, en, nm in ((t, h, up, "along the sheet, at one height"), (up, h, t, "up the scroll (height to the right)")):
        a = (np.arange(S) + .5) / z - R; I = vol.at(p + a[None, :, None] * eu - a[:, None, None] * ev); lo, hi = np.percentile(I[I > 0], [2, 99.5]) if (I > 0).any() else (0, 255); im = Image.fromarray(np.uint8(np.clip((I - lo) / max(hi - lo, 1) * 255, 0, 255))).convert("RGB"); jm = im.copy(); D = ImageDraw.Draw(jm); f = lambda u, v: ((u + R) * z, (R - v) * z)
        for G, V, col, wd in A + B:
            L, Q = cut(G, V, p, eu, ev, en, R)
            for l in L: D.line([f(l[0], l[1]), f(l[2], l[3])], fill=col, width=wd)
            if V is not None and len(L):
                m = (L[:, 0] + L[:, 2]) / 2; x0 = {tuple(np.array(c) // 1): 0 for c in ()}; tgt = -.86 * R if any(G is a[0] for a in A) else .72 * R
                for q in np.unique(np.rint(Q)):
                    k = np.nonzero((abs(Q - q) < .5) & (abs(m - tgt) < .1 * R))[0]
                    if len(k): e = L[k[abs(m[k] - tgt).argmin()]]; x, y = f(e[0], e[1]); D.text((x, y - 9), f"{Q[k[abs(m[k] - tgt).argmin()]]:.1f}", fill=col, font=ft, stroke_width=2, stroke_fill="black")
        r = 9; c = S / 2; D.ellipse((c - r, c - r, c + r, c + r), outline=(80, 200, 255), width=2); w = Image.new("RGB", (2 * S + 6, S), "white"); w.paste(im, (0, 0)); w.paste(jm, (S + 6, 0)); ImageDraw.Draw(w).text((6, 4), nm, fill=(255, 255, 0), font=ft, stroke_width=2, stroke_fill="black"); T.append(w)
    M = Image.new("RGB", (T[0].width, 2 * T[0].height + 34), "white"); M.paste(T[0], (0, 28)); M.paste(T[1], (0, 34 + T[0].height)); ImageDraw.Draw(M).text((6, 4), title, fill="black", font=ft); M.save(out, quality=88)
