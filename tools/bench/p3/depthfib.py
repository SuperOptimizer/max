"""depthfib.py sample RAWURL CACHE P.npz OUT.npy | turn P.npz STACK.npy OUT.npz: does a flat piece (pieceflat.py) keep to one depth of its sheet?
sample: the scan on the piece's pixels (2 voxels) at depths DS voxels along the normal, u8, 0 = no papyrus there or outside.
turn: at each depth, which way the fine lines run in the sheet's own crossed grid (+1 round the scroll, -1 up along it), by places of 16 pixels, smooth over .7 mm: the shift in depth (at most 8 voxels) at which each place looks like the piece as a whole, found on half of the pixels and judged on the other. OUT: shift, C (direction at depth 0), Q (by depth), D (density), th"""
import sys, os, json, heapq, urllib.request as U, urllib.error, numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import gaussian_filter as G, distance_transform_edt as edt
DS = np.arange(-24, 25, 2); B = 16
def sample(url, C, f, out):
    A = json.loads(U.urlopen(url + "/.zarray", timeout=60).read()); c = A["chunks"][0]; sep = A.get("dimension_separator", "."); assert A["compressor"] is None and A["dtype"] == "|u1"; os.makedirs(C, exist_ok=True); z = np.load(f); m = np.isfinite(z["xyz"][..., 0]); X, V = z["xyz"][m], z["nrm"][m]; V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
    def get(k):
        g = f"{C}/{k[0]}_{k[1]}_{k[2]}"
        if os.path.exists(g): return
        for _ in range(6):
            try: b = U.urlopen(url + "/" + sep.join(map(str, k)), timeout=90).read(); break
            except urllib.error.HTTPError as e:
                if e.code in (403, 404): b = b""; break
            except OSError: pass
        else: raise SystemExit(f"chunk {k}")
        open(g + ".part", "wb").write(b); os.replace(g + ".part", g)
    key = lambda q: (q[:, 0] << 40) + (q[:, 1] << 20) + q[:, 2]; un = lambda k: (int(k >> 40), int(k >> 20 & 0xfffff), int(k & 0xfffff)); I = np.zeros((len(DS), len(X)), "u1")
    ks = np.unique(np.concatenate([np.unique(key(np.maximum(np.rint(X + d * V - .5), 0).astype("i8") // c)) for d in (DS[0], DS[0] / 2, 0, DS[-1] / 2, DS[-1])]))
    with ThreadPoolExecutor(24) as e: list(e.map(get, [un(k) for k in ks]))
    print(len(ks), "chunks", flush=True); q0 = np.maximum(np.rint(X - .5), 0).astype("i8"); home = key(q0 // c); o = np.argsort(home, kind="stable"); cut = np.nonzero(np.r_[True, np.diff(home[o]) != 0])[0]
    def part(a, b):   # points of one chunk, all depths, with whatever neighbours they reach into
        i = o[a:b]; H = {}
        for n, d in enumerate(DS):
            s = np.zeros(len(i), "f4")
            for e in (-.7, .7):
                q = np.maximum(np.rint(X[i] + (d + e) * V[i] - .5), 0).astype("i8"); k = key(q // c); r = q % c
                for u in np.unique(k):
                    if u not in H: g = "%s/%d_%d_%d" % ((C,) + un(u)); H[u] = np.fromfile(g, "u1").reshape(c, c, c) if os.path.exists(g) and os.path.getsize(g) == c ** 3 else None
                    w = k == u
                    if H[u] is not None: s[w] += H[u][r[w, 0], r[w, 1], r[w, 2]] / 2
            I[n, i] = np.rint(s)
    with ThreadPoolExecutor(8) as e: list(e.map(lambda j: part(*j), zip(cut, np.r_[cut[1:], len(o)])))
    J = np.zeros((len(DS),) + m.shape, "u1"); J[:, m] = I; np.save(out, J); print(out, J.shape, "empty by depth", (I == 0).mean(1).round(3))
def pool(a): h, w = a.shape; return a[:h // B * B, :w // B * B].reshape(h // B, B, w // B, B).sum((1, 3))
def turn(f, stack, out):
    z = np.load(f); m = np.isfinite(z["xyz"][..., 0]); near = edt(~m, return_distances=False, return_indices=True); Z = G(z["xyz"][..., 0][tuple(near)], 6); gy, gx = np.gradient(Z); S = np.load(stack, mmap_mode="r"); inner = edt(m) > 5; h, w = m.shape; ch = ((np.arange(h)[:, None] // 32 + np.arange(w)[None] // 32) % 2).astype(bool); nm = np.maximum(G(m.astype("f4"), 3), .05)
    def one(n):   # doubled angle of the slope of lines .8 - 3 pixels wide, by halves of a board of 32 pixels
        I = S[n].astype("f4"); I[~m] = 0; I = G(np.where(m, I - G(I, 3) / nm, 0), .8); y, x = np.gradient(I); xx, yy, xy = x * x - y * y, 2 * x * y, x * x + y * y; lim = np.quantile(xy[inner], .95); s = np.where(inner, np.minimum(1, lim / np.maximum(xy, 1e-9)), 0) / lim; return [pool(np.where(q, v * s, 0)) for q in (ch, ~ch) for v in (xx, yy, xy)] + [pool(np.where(inner, S[n], 0).astype("f4"))]
    with ThreadPoolExecutor(4) as e: r = np.array(list(e.map(one, range(len(DS)))), "f4")
    ok = pool(inner.astype("f4")) / B / B; D = r[:, 6] / B / B / np.maximum(ok, .1); r = r[:, :6].reshape(len(DS), 2, 3, *ok.shape)
    # the sheet's own grid: its lines cross at right angles, so four times the angle, smooth over 1.5 mm, all depths; carried from place to place. Not the scroll's axis: where the sheet bulges they part (docs)
    q = G(r.sum(1), (0, 0, 2, 2)); v = ((q[:, 0] + 1j * q[:, 1]) / np.maximum(q[:, 2], 1e-9)) ** 2; M = ok > .3; v = np.where(M, v, 0).sum(0); v = G(v.real, 4) + 1j * G(v.imag, 4); a4 = np.angle(v) / 4; con = abs(v); H, W = ok.shape; th = np.full((H, W), np.nan); lab = np.zeros((H, W), int); nl = 0; hp = np.pi / 2
    while (M & np.isnan(th)).any():
        s = np.unravel_index(np.where(M & np.isnan(th), con, -1).argmax(), (H, W)); nl += 1; th[s] = a4[s]; hq = [(-con[s], s)]
        while hq:
            _, (y, x) = heapq.heappop(hq); lab[y, x] = nl
            for b in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= b[0] < H and 0 <= b[1] < W and M[b] and np.isnan(th[b]): th[b] = a4[b] + hp * np.rint((th[y, x] - a4[b]) / hp); heapq.heappush(hq, (-con[b], b))
    gx, gy = (pool(np.where(m, g, 0)) / B / B for g in (gx, gy)); c2, s2 = np.nan_to_num(np.cos(2 * th)), np.nan_to_num(np.sin(2 * th)); r = np.stack([c2 * r[:, :, 0] + s2 * r[:, :, 1], r[:, :, 2]], 2); k0 = len(DS) // 2; say = []
    for l in range(1, nl + 1):   # which way is round: the layer most of a connected part lies on (at depth 0). By the scroll's axis: printed beside it
        k = (lab == l) & (ok > .5)
        if not k.any(): continue
        a = r[k0, :, 0].sum(0)[k].sum(); r[:, :, 0] *= np.where((lab == l) & (a < 0), -1, 1); c = (c2 * (gx ** 2 - gy ** 2) + s2 * 2 * gx * gy)[k].sum() * np.sign(a) / (gx ** 2 + gy ** 2)[k].sum(); k.sum() > 40 and say.append((int(k.sum()), round(float(c), 2)))
    m = ok > .5; q = G(r, (0, 0, 0, 2, 2)); A, B_ = (q[:, i, 0] / np.maximum(q[:, i, 1], 1e-9) for i in (0, 1)); Q = q[:, :, 0].sum(1) / np.maximum(q[:, :, 1].sum(1), 1e-9); T0 = Q[:, m].mean(1); g = np.arange(len(DS))[:, None, None]; at = lambda P, k: np.take_along_axis(P, np.clip(g + k[None], 0, len(DS) - 1), 0)
    def fit(A):   # the shift (steps of DS) at which a place's directions over 10 voxels each side go best with the piece's own mean, up to 4 steps
        T = T0
        for _ in range(5): k = np.array([(A[k0 - 5 + k:k0 + 6 + k] * T[k0 - 5:k0 + 6, None, None]).sum(0) for k in range(-4, 5)]).argmax(0) - 4; T = at(A, k)[:, m].mean(1)
        return k
    k, kb, kk = fit(A), fit(B_), fit(Q); f_ = lambda v: " ".join(f"{100 * x:+4.0f}" for x in v[4:-4]); C = Q[k0]; u = np.quantile(2 * abs(kk[m]), [.5, .9]); np.savez_compressed(out, shift=np.where(m, 2 * kk, 99).astype("i1"), C=np.where(m, C, np.nan).astype("f4"), Q=Q.astype("f2"), D=D.astype("f4"), th=th.astype("f4"), ok=ok.astype("f4"))
    print(f"{f}: {m.sum() * (B * 2 * .009362) ** 2 / 100:.2f} cm2; parts (places, agreement with the axis) {say[:4]}\n  depth        " + " ".join(f"{d:+4d}" for d in DS[4:-4]) + f"\n  other half   {f_(B_[:, m].mean(1))}  round at 0: {(B_[k0][m] > 0).mean():.3f}\n  moved        {f_(at(B_, k)[:, m].mean(1))}  round at 0: {(at(B_, k)[k0][m] > 0).mean():.3f}; halves within 2 voxels {(abs(k - kb)[m] <= 1).mean():.3f}\n  |shift| median {u[0]:.0f} 90 % {u[1]:.0f} voxels; at 0: round {(C[m] > .05).mean():.3f}, neither {(abs(C[m]) <= .05).mean():.3f}, upright {(C[m] < -.05).mean():.3f}", flush=True)
if __name__ == "__main__": {"sample": sample, "turn": turn}[sys.argv[1]](*sys.argv[2:])
