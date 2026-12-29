"""labcheck.py CT.zarr/LEVEL OUTDIR ZONE|CANVASDIR ...: are the labels where the ink is? Without any model: the CT itself is read on each canvas along the
normal, t = -10..8 voxels outward from the written face as labels3d.py takes it, each layer less its own mean over .8 mm, and the painted pixels are compared with the
vouched blank within 1 mm of paint: AUC per t, and at the best t again with the labels moved by 1, 2 and 3 mm (8 directions), mirrored in each axis, and dilated or eroded by
a pixel or so (the stroke's true width). OUTDIR/<canvas>.png: the CT layer at the best t, the same with the labels' outline (ink red, vouched cyan), and the
papyrus profile's mean over t. The table goes to OUTDIR/check.tsv."""
import os, sys
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hlabels, labels3d
from zr import read
Q = np.arange(-10, 9)
def auc(v, m, k):
    """ink m against the rest of k"""
    a, b = v[m & k], v[k & ~m]
    if len(a) < 200 or len(b) < 200: return np.nan
    r = np.random.default_rng(0); a, b = (x if len(x) < 40000 else r.choice(x, 40000, False) for x in (a, b)); o = np.concatenate([a, b]).argsort(kind="stable").argsort()
    return (o[:len(a)].sum() - len(a) * (len(a) - 1) / 2) / len(a) / len(b)
def layers(ct, c, step, shape, reg):
    """the canvas' CT at every step-th pixel of the region reg (y0, x0, y1, x1): (len(Q), h, w), nan outside"""
    y, x = np.mgrid[reg[0]:reg[2]:step, reg[1]:reg[3]:step].astype(float); p = labels3d.up(c.a, y * c.s, x * c.s); q = labels3d.up(c.normals(), y * c.s, x * c.s) * c.side; g = labels3d.face(c, False)
    f = g[np.clip(y / 4, 0, g.shape[0] - 1).astype(int), np.clip(x / 4, 0, g.shape[1] - 1).astype(int)] * c.side; f = np.where(np.isfinite(f), f, 0); V = np.full((len(Q), *y.shape), np.nan, np.float32); T = 96
    for i in range(0, y.shape[0], T):
        for j in range(0, y.shape[1], T):
            s = np.s_[i:i + T, j:j + T]; pp = p[s] + q[s] * f[s][..., None]; ok = np.isfinite(pp).all(-1)
            if not ok.any(): continue
            lo = np.maximum(np.floor(pp[ok].min(0)).astype(int) - 12, 0); hi = np.minimum(np.ceil(pp[ok].max(0)).astype(int) + 13, shape); n = hi - lo
            if (n <= 0).any() or np.prod(n.astype(float)) > 6e8: continue
            b = read(ct, *map(int, lo), *map(int, n)).astype(np.float32)
            for k, t in enumerate(Q): V[k][s] = np.where(ok, ndi.map_coordinates(b, np.moveaxis(np.nan_to_num(pp + q[s] * t - lo), -1, 0), order=1, mode="constant"), np.nan)
    return V
def flat(v, s):
    k = np.isfinite(v) & (v > 0); z = np.where(k, v, 0); w = ndi.gaussian_filter(k.astype(np.float32), s); return np.where(k, v - ndi.gaussian_filter(z, s) / np.maximum(w, 1e-3), 0), k
def main():
    ct, out, *zs = sys.argv[1:]; os.makedirs(out, exist_ok=True); import json; shape = np.array(json.load(open(ct + "/zarr.json"))["shape"]); L = []
    for d in [d for z in zs for d in ([z] if os.path.exists(z + "/record.json") else hlabels.canvases([z]))]:
        c = hlabels.Canvas(d)
        if c.side not in (1, -1): print(c.name, "no side"); continue
        # the tile of 2400 px with the most ink on both sides of the balance
        st = 2; mm = c.pxum * st / 1000; T = 2400; best = max(((min(c.ink[a:a + T, b:b + T].sum(), (c.vou & ~c.ink)[a:a + T, b:b + T].sum() + c.ink[a:a + T, b:b + T].sum() / 50), a, b) for a in range(0, c.ink.shape[0], T // 2) for b in range(0, c.ink.shape[1], T // 2)))
        reg = (best[1], best[2], min(best[1] + T, c.ink.shape[0]), min(best[2] + T, c.ink.shape[1])); s = np.s_[reg[0]:reg[2]:st, reg[1]:reg[3]:st]; I, K = c.ink[s], (c.vou | c.ink)[s]
        V = layers(ct, c, st, shape, reg); near = ndi.distance_transform_edt(~I) * mm < 1; F = [flat(v, .8 / mm) for v in V]; A = np.array([auc(f, I, K & k & near) for f, k in F])
        if not np.isfinite(A).any(): print(c.zone, c.name, "nothing to compare"); continue
        u = np.nan_to_num(np.abs(A - .5)); in3 = np.where(np.abs(Q) <= 5, u, 0); b = int(in3.argmax()); g = np.sign(A[b] - .5); f, k = F[b]; f = ndi.gaussian_filter(f, 1) * g; k0 = k; base = auc(f, I, K & k0 & near)
        def moved(M):
            i, kk = M(I), M(K); return auc(f, i, kk & k0 & (ndi.distance_transform_edt(~i) * mm < 1) if i.any() else kk)
        S = [np.nanmean([moved(lambda m: ndi.shift(m, (r * np.cos(t) / mm, r * np.sin(t) / mm), order=0)) for t in np.arange(8) * np.pi / 4]) for r in (.1, .2, 1, 2, 3)]; mir = [moved(lambda m: m[::-1]), moved(lambda m: m[:, ::-1])]
        W = [auc(f, np.asarray(m), K & k0 & near) for m in (ndi.binary_erosion(I, iterations=4), ndi.binary_erosion(I, iterations=2), ndi.binary_dilation(I, iterations=2), ndi.binary_dilation(I, iterations=4))]
        prof = [float(np.nanmean(np.where(K, v, np.nan))) for v in V]; R = [c.scroll, c.zone, c.name, int(Q[b]), int(g), round(base, 3), *(round(float(x), 3) for x in S), *(round(float(x), 3) for x in mir), *(round(float(x), 3) for x in W), " ".join(f"{x:.2f}" for x in A), " ".join(f"{x:.0f}" for x in prof)]
        L.append(R); print(*R, sep="\t", flush=True); h = np.clip(128 + f / max(np.std(f[k0 & K]), 1e-3) * 45, 0, 255).astype(np.uint8); h[~k0] = 0; o = np.stack([h] * 3, -1)
        for m, col in ((K, (0, 200, 200)), (I, (255, 40, 40))): e = m & ~ndi.binary_erosion(m); o[e] = col
        Image.fromarray(np.concatenate([np.stack([h] * 3, -1), np.zeros((h.shape[0], 8, 3), np.uint8), o], 1)).save(f"{out}/{c.scroll}-{c.name}.png")
    open(out + "/check.tsv", "a", encoding="utf8", newline="\n").write("".join("\t".join(map(str, r)) + "\n" for r in L))
if __name__ == "__main__": main()
