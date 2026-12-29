"""fraglab.py FRAGDIR OUT.zarr [--um 9.36] [--from UM (3.24): the voxel of surf.npz's places] [--ct FRAGDIR/ct.zarr] [--fall 15: grey levels an edge must have] [--reach 3: how far from the mesh it is sought] [--flip: the normals point in]: the infrared ink of an exposed surface (tools/fragmap.py's surf.npz) as the trainer's 3D labels (tools/labels3d.py's values).
Ink: the mask people drew on the infrared photograph, more than .04 mm inside its edge (the photograph turns over within .03 mm of it). Blank (1): papyrus of the mask, .06 mm or more from any paint, where the
photograph is not dark (unpainted dark places: faded or doubtful ink) . The face is the scan's greatest fall within 3 voxels of the mesh, smoothed; cells without one stay unknown.
t = outward distance from it, voxels: [-2, 1] the label; 3 to 6 out and 4 to 8 in: 2. Prints cm2, the face's place against the mesh, the scan's profile, and photograph against scan: the shift, by tiles, at which
the two agree best."""
import json, os, sys
import numpy as np
from numcodecs import Zstd
from PIL import Image
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zr import read
Image.MAX_IMAGE_PIXELS = None
def tiles(ct, shape, p, n, m, T, dt=np.float32):
    """the scan at p + T n, cells of m; by tiles of the map"""
    h, w = m.shape; P = np.zeros((len(T), h, w), dt)
    for y in range(0, h, 128):
        for x in range(0, w, 128):
            s = np.s_[y:y + 128, x:x + 128]; k = m[s]
            if not k.any(): continue
            q, u = p[s][k], n[s][k]; lo = np.maximum(np.floor((q - 12).min(0)).astype(int), 0); hi = np.minimum(np.ceil((q + 13).max(0)).astype(int), shape); V = read(ct, *map(int, lo), *map(int, hi - lo))
            for e, t in enumerate(T): v = ndi.map_coordinates(V, (q + u * float(t) - lo).T, order=1, output=np.float32); P[e][s][k] = v if dt == np.float32 else np.rint(v)
    return P
def main():
    a = sys.argv[1:]; g = lambda k, v: a[a.index(k) + 1] if k in a else v; d, out = a[:2]; ct = g("--ct", d + "/ct.zarr"); f = float(g("--um", 9.36)) / float(g("--from", 3.24)); j = ct + "/.zarray"; shape = json.load(open(j if os.path.exists(j) else ct + "/zarr.json"))["shape"]
    s = np.load(d + "/surf.npz"); S = int(s["step"]) if "step" in s else 3; PX = S * (float(s["um"]) if "um" in s else 3.24) / 1000   # canvas pixels and mm a cell
    m = s["mask"] > .5; i = s["ink"] > .5; h, w = m.shape; flip = -1 if "--flip" in a else 1; p = (s["p"] + .5) / f - .5; n = s["n"] * flip; ok = m & np.isfinite(p).all(-1) & np.isfinite(n).all(-1); p[~ok] = 0
    ir = np.asarray(Image.open(d + "/ir.png").convert("L"), np.float32)[:h * S, :w * S].reshape(h, S, w, S).mean((1, 3)); gs = ndi.gaussian_filter
    paper = (ok & ~ndi.binary_dilation(i, iterations=8)).astype(np.float32); r = ir / np.maximum(gs(ir * paper, 150) / np.maximum(gs(paper, 150), 1e-2), 1)
    din = ndi.distance_transform_edt(np.pad(i, 1))[1:-1, 1:-1] * PX; dout = ndi.distance_transform_edt(~i) * PX; dm = ndi.distance_transform_edt(np.pad(ok, 1))[1:-1, 1:-1] * PX
    lim = .5 * (1 + np.median(r[ok & (din > .08)])) if (din > .08).any() else .9; dark = gs(r, 3) < lim
    lab = np.zeros((h, w), np.uint8); lab[ok & ~i & (dout > .06) & ~dark] = 1; lab[ok & i & (din > .04)] = 255; lab[dm < .06] = 0
    RE = float(g("--reach", 3)); T = np.arange(-11, 10); P = tiles(ct, shape, p, n, ok, T, np.uint8); wt = np.maximum(gs(ok.astype(np.float32), 1.5), 1e-3); Q = np.stack([(gs(v.astype(np.float32), 1.5) / wt).astype(np.float16) for v in P]); del P
    F = np.full(Q.shape, -1e3, np.float16)
    for e in range(2, len(T) - 2): F[e] = (Q[e - 1] + Q[e - 2]) / 2 - (Q[e + 1] + Q[e + 2]) / 2 if abs(T[e]) <= RE else -1e3   # half precision: 21 depths of a 25 M cell map stay under 8 GB
    del Q; b = F.argmax(0); o = F.max(0).astype(np.float32); L, R = (np.take_along_axis(F, np.clip(b + e, 0, len(T) - 1)[None], 0)[0].astype(np.float32) for e in (-1, 1)); del F
    c = np.where((L > -999) & (R > -999), .5 * (R - L) / np.minimum(L - 2 * o + R, -1e-3) * -1, 0); c = np.clip(c, -.5, .5); t = T[b] + c; good = ok & (o >= float(g("--fall", 15))); av = lambda v, k, sg: gs(np.where(k, v, 0).astype(np.float32), sg) / np.maximum(gs(k.astype(np.float32), sg), 1e-3)
    near = av(t, good, 6); good &= np.abs(t - near) < 1.5; t = av(t, good, 1.5); good = ndi.binary_dilation(good, iterations=2) & ok & (np.abs(t) < RE + .5); C = PX ** 2 / 100
    print(d, "paper %.2f cm2: ink painted %.2f, blank %.2f, unpainted but dark (left unknown) %.2f; labelled ink %.2f blank %.2f; face found on %.3f, %s voxels from the mesh (5 50 95%%)" % (ok.sum() * C, (i & ok).sum() * C, (ok & ~i).sum() * C, (ok & ~i & dark & (dout > .06)).sum() * C, ((lab > 1) & good).sum() * C, ((lab == 1) & good).sum() * C, good.sum() / ok.sum(), np.percentile(t[good], [5, 50, 95]).round(1)))
    pt = tiles(ct, shape, p + n * np.where(good, t, 0)[..., None], n, good, T, np.uint8); print(" scan along the normal from the face", dict(zip(T.tolist(), [int(np.median(v[good])) for v in pt])), "| ink less blank", dict(zip(T.tolist(), [round(float(v[good & (lab > 1)].mean() - v[good & (lab == 1)].mean()), 1) for v in pt])))
    # photograph against scan: fibres show in both. Band-passed, correlated by tiles of 2.5 mm; either sign
    face = pt[(T >= -2) & (T <= 0)].mean(0, dtype=np.float32); bp = lambda v, k: (lambda z: np.where(k, z / max(z[k].std(), 1e-6), 0))(av(v, k, 1.5) - av(v, k, 6)); k = good & (dout > .06); A, B = bp(face, k), bp(r, k); best, Z = [], []; X = np.zeros((41, 41)); N = 256
    for y in range(0, h - N + 1, N):
        for x in range(0, w - N + 1, N):
            q = np.s_[y:y + N, x:x + N]
            if k[q].mean() < .5: continue
            z = np.fft.fftshift(np.fft.ifft2(np.fft.fft2(A[q]) * np.conj(np.fft.fft2(B[q]))).real)[N // 2 - 20:N // 2 + 21, N // 2 - 20:N // 2 + 21] / k[q].sum(); X += z; y0, x0 = np.unravel_index(np.abs(z).argmax(), z.shape); Z.append(np.abs(z).max() / z.std()); best.append((y0 - 20, x0 - 20))
    best = np.array(best); Z = np.array(Z); X /= len(Z); y0, x0 = np.unravel_index(np.abs(X).argmax(), X.shape); sure = Z > 5
    print(" photograph against scan, %d tiles: all together best at %s um, correlation %.3f, %.1f sd of the other shifts; %d tiles with a peak over 5 sd: |shift| p50 %.0f p90 %.0f um" % (len(Z), ((y0 - 20) * PX * 1000 // 1, (x0 - 20) * PX * 1000 // 1), X[y0, x0], np.abs(X[y0, x0]) / X.std(), sure.sum(), *(np.percentile(np.hypot(*best[sure].T) * PX * 1000, [50, 90]) if sure.any() else (np.nan, np.nan))))
    np.savez_compressed(d + "/face.npz", t=np.where(good, t, np.nan).astype(np.float32), lab=lab)
    # slab by slab of 128 slices, in memory: only the points' own box, never the whole scan (PHerc0500P2's is 124 GB)
    base = (p + n * np.where(good, t, 0)[..., None]).astype(np.float32); n = np.nan_to_num(n).astype(np.float32); kn = good & np.isfinite(base).all(-1) & ((n * n).sum(-1) > .5); base = np.nan_to_num(base); y, x = (v.ravel() for v in np.mgrid[0:h - 1:.5, 0:w - 1:.5].astype(np.float32)); at = lambda a, fy, fx: a[fy(y).astype(np.int32), fx(x).astype(np.int32)]
    mid = lambda v: v + .5; j = at(kn, mid, mid) & at(kn, np.floor, np.floor) & at(kn, np.ceil, np.ceil); y, x = y[j], x[j]; up = lambda a, k: ndi.map_coordinates(a, (y[k], x[k]), order=1, output=np.float32); z0 = up(base[..., 0], slice(None)); l, nr = at(lab, mid, mid), at(ok & (dm > .06), mid, mid)
    order = sorted(np.arange(-8, 6.01, .5), key=lambda v: -abs(v + .5)); cnt = np.zeros(256, np.int64); zs = Zstd(3); s8 = [-(-v // 8) for v in shape]; c8 = {}; o8 = out.replace(".zarr", "-c8.zarr")
    for o_, sh in ((out, shape), (o8, s8)): os.makedirs(o_); json.dump(dict(zarr_format=2, shape=list(sh), chunks=[128] * 3, dtype="|u1", compressor=dict(id="zstd", level=3), fill_value=0, filters=None, order="C", dimension_separator="."), open(o_ + "/.zarray", "w"))
    for a_ in range(int(max(z0.min() - 9, 0)) // 128, int(min(z0.max() + 9, shape[0] - 1)) // 128 + 1):
        k = np.nonzero((z0 > a_ * 128 - 10) & (z0 < a_ * 128 + 138))[0]
        if not len(k): continue
        e = [up(base[..., c], k) for c in range(3)]; u = [up(n[..., c], k) for c in range(3)]; lo = [a_ * 128] + [int(max(v.min() - 10, 0)) // 128 * 128 for v in e[1:]]; sz = [128] + [-(-int(min(v.max() + 10, m) - q) // 128) * 128 for v, q, m in zip(e[1:], lo[1:], shape[1:])]
        if np.prod(sz, dtype=np.int64) > 2.5e9: raise SystemExit("a slab of %s voxels: more memory than this tool may take" % sz)
        V = np.zeros(sz, np.uint8); lk, nk = l[k], nr[k]
        for v in order:
            val = lk if -2 <= v <= 1 else np.where(nk, 2, 0).astype(np.uint8) if v >= 3 or v <= -4 else np.zeros_like(lk); q = [np.rint(a + b * v).astype(np.int64) for a, b in zip(e, u)]
            g_ = np.all([(a >= c) & (a < min(c + m, f_)) for a, c, m, f_ in zip(q, lo, sz, shape)], 0) & (nk if abs(v + .5) > 1.5 else True); V[tuple(a[g_] - c for a, c in zip(q, lo))] = val[g_]
        for b_ in range(0, sz[1], 128):
            for c_ in range(0, sz[2], 128):
                B = V[:, b_:b_ + 128, c_:c_ + 128]
                if not B.any(): continue
                I = (a_, (lo[1] + b_) // 128, (lo[2] + c_) // 128); open("%s/%d.%d.%d" % (out, *I), "wb").write(zs.encode(B.tobytes())); cnt += np.bincount(B.ravel(), minlength=256)
                c8.setdefault(tuple(v // 8 for v in I), np.zeros((128,) * 3, np.uint8))[tuple(slice(v % 8 * 16, v % 8 * 16 + 16) for v in I)] = B.reshape(16, 8, 16, 8, 16, 8).max((1, 3, 5))
    for I, B in c8.items(): open("%s/%d.%d.%d" % (o8, *I), "wb").write(zs.encode(B.tobytes()))
    print(" ", out, "voxels ink %d, 1: %d, 2: %d" % (cnt[255], cnt[1], cnt[2]))
if __name__ == "__main__": main()
