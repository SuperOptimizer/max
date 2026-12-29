"""synstat.py NAME=FILE.u8,NZ,NY,NX ...: the same figures of a real and a synthetic box of CT at about 9.6 um, without any label.
grey: the air's and the papyrus's middle, parted by Otsu's threshold (none: masked zeros), the noise in open air and inside papyrus (deviation after a 3-voxel mean, only 3 voxels from any edge),
  and how fast noise falls with frequency (the high band's share: |f| over .3 of a cycle a voxel against .1 - .3, in papyrus-free or whole boxes alike);
sheets: along the normal (structure tensor, sigma 2.5) at 60,000 papyrus voxels: the papyrus's share, runs of papyrus and of air (voxels: 10, 50, 90 %), and the period (2nd figure: from the ridges, one a sheet:
  maxima of the CT smoothed by .8 along the normal, at least 3 apart); fused: runs of papyrus longer than 1.8 ridge spacings; seamless: ridges between which the CT never falls below half way to the threshold;
bends: 1 / radius of the sheets (the normals' change along the sheet over 12 voxels): 50, 90, 99 %, 1/voxel; along z apart from in the slice."""
import sys, numpy as np
from scipy import ndimage as nd
def otsu(h):
    p = h / h.sum(); w = np.cumsum(p); m = np.cumsum(p * np.arange(256)); v = (m[-1] * w - m) ** 2 / np.maximum(w * (1 - w), 1e-12); return int(np.argmax(v))
def main():
    rng = np.random.default_rng(1)
    for a in sys.argv[1:]:
        nm, q = a.split("="); f, *n = q.split(","); n = list(map(int, n)); u = np.fromfile(f, np.uint8).reshape(n)
        if u.size > 200e6: u = u[: min(n[0], 256), :768, :768]
        v = u.astype(np.float32); h = np.bincount(u[u > 0].ravel(), minlength=256).astype(float); T = otsu(h); air, pap = (u > 0) & (u < T), u >= T
        c = np.cumsum(h); g = np.arange(256); med = lambda lo, hi: int(np.searchsorted(np.cumsum(h[lo:hi]), h[lo:hi].sum() / 2)) + lo
        r = v - nd.uniform_filter(v, 3); ea = nd.binary_erosion(air, iterations=3); ep = nd.binary_erosion(pap, iterations=3)
        s = lambda m: float(r[m].std()) if m.sum() > 500 else float("nan")
        z0 = v[:192, :192, :192] - v[:192, :192, :192].mean(); W = [np.hanning(k) for k in z0.shape]; F = np.abs(np.fft.rfftn(z0 * W[0][:, None, None] * W[1][None, :, None] * W[2][None, None, :])) ** 2
        k = np.sqrt(np.fft.fftfreq(z0.shape[0])[:, None, None] ** 2 + np.fft.fftfreq(z0.shape[1])[None, :, None] ** 2 + np.fft.rfftfreq(z0.shape[2])[None, None, :] ** 2)
        band = lambda a, b: F[(k >= a) & (k < b)].mean()
        w = nd.gaussian_filter(v, 1.2); G = [nd.sobel(w, i) for i in range(3)]; J = {}
        for i in range(3):
            for j in range(i, 3): J[i, j] = nd.gaussian_filter(G[i] * G[j], 2.5)
        P = np.argwhere(pap[24:-24, 24:-24, 24:-24]) + 24; P = P[rng.integers(0, len(P), 60000)]
        def nrm(p):
            p = np.clip(np.rint(p).astype(int), 0, np.array(u.shape) - 1); M = np.zeros((len(p), 3, 3), np.float32)
            for (i, j), x in J.items(): M[:, i, j] = M[:, j, i] = x[tuple(p.T)]
            e, V = np.linalg.eigh(M); return V[:, :, 2], 1 - e[:, 1] / np.maximum(e[:, 2], 1e-9)
        N, coh = nrm(P); t = np.arange(-20, 20.01, .5); L = nd.map_coordinates(v, (P[:, None] + t[None, :, None] * N[:, None]).transpose(2, 0, 1), order=1)
        ok = coh > .5; L = L[ok]; B = L >= T; rp, ra = [], []
        for b in B[:20000]:
            d = np.flatnonzero(np.diff(b.astype(np.int8))); l = np.diff(d) / 2
            for i, e in zip(d[:-1], l): (rp if b[i + 1] else ra).append(e)
        Ls = nd.gaussian_filter1d(L, 1.6, axis=1); sp, seam = [], []
        for x in Ls[:20000]:
            m = np.flatnonzero((x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:]) & (x[1:-1] > T)) + 1; last = None
            for i in m:
                if last is not None and i - last < 6:
                    if x[i] > x[last]: last = i
                    continue
                if last is not None: sp.append((i - last) / 2); seam.append(x[last:i].min() > T + .5 * (min(x[i], x[last]) - T))
                last = i
        sp = np.array(sp); ks = []
        for zed in (1, 0):   # along the sheet: up the scroll, and in the slice
            e = np.zeros_like(N); e[:, 0] = 1; d = e - (e * N).sum(1)[:, None] * N; d /= np.maximum(np.linalg.norm(d, axis=1), 1e-6)[:, None]
            if not zed: d = np.cross(N, d)
            N2, _ = nrm(P + 12 * d); ks.append(np.percentile((np.arccos(np.clip(np.abs((N * N2).sum(1)), 0, 1)) / 12)[ok], [50, 90, 99]))
        q = lambda x: "/".join(f"{y:.1f}" for y in np.percentile(x, [10, 50, 90])) if len(x) > 50 else "-"
        md = np.median(sp) if len(sp) else np.nan
        print(f"{nm:14s} T {T} air {med(1, T)} pap {med(T, 256)} | noise air {s(ea):.1f} pap {s(ep):.1f} high/mid {band(.3, .5) / band(.1, .3):.3f} | pap share {pap.sum() / max((u > 0).sum(), 1):.2f} runs pap {q(rp)} air {q(ra)} ridges {q(sp)} "
              f"fused {np.mean(np.array(rp) > 1.8 * md):.2f} seamless {np.mean(seam):.2f} coherent {ok.mean():.2f} | bends z " + "/".join(f"{x:.4f}" for x in ks[0]) + " in slice " + "/".join(f"{x:.4f}" for x in ks[1]), flush=True)
main()
