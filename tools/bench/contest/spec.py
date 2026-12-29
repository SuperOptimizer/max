"""spec.py OUT.npz BOX ...: the scan as the net sees it: cubes of 96 voxels, standardised by their own voxels over 0; radial power spectrum (Hann window), mean of the cubes with over .6 papyrus (grey 85), and the greys: papyrus, air, share of clipped values. OUT: f, P"""
import sys, numpy as np
S = 96; w = np.hanning(S + 2)[1:-1]; W = w[:, None, None] * w[None, :, None] * w[None, None]; fr = np.sqrt(sum(np.meshgrid(*[np.fft.fftfreq(S) ** 2] * 2, np.fft.rfftfreq(S) ** 2, indexing="ij"))); b = np.minimum((fr * S).astype(int), S); A, n, g = 0, 0, []; sh = lambda D: [int(b_) - int(a) for a, b_ in zip(*[iter(open(D + "/box.txt").read().split()[:6])] * 2)]
for D in sys.argv[2:]:
    c = np.memmap(D + "/ct.u8", "u1", "r", shape=tuple(sh(D)))
    for z in range(0, c.shape[0] - S + 1, S):
        for y in range(0, c.shape[1] - S + 1, S):
            for x in range(0, c.shape[2] - S + 1, S):
                q = np.array(c[z:z + S, y:y + S, x:x + S]).astype("f4"); p = q > 85
                if p.mean() < .6 or (q == 0).mean() > .02: continue
                g.append((q.mean(), q.std(), np.median(q[p]), np.percentile(q, 2), (q >= 255).mean(), p.mean())); q = (q - q.mean()) / q.std(); A = A + np.bincount(b.ravel(), (np.abs(np.fft.rfftn(q * W)) ** 2).ravel(), S + 1); n += 1
P = A / np.maximum(np.bincount(b.ravel(), None, S + 1), 1) / n / (W ** 2).sum(); f = (np.arange(S + 1) + .5) / S; np.savez(sys.argv[1], f=f, P=P); g = np.array(g).mean(0); print(f"{n} cubes: mean {g[0]:.0f}, sd {g[1]:.1f}, papyrus {g[2]:.0f}, 2 % {g[3]:.0f}, at 255 {g[4]:.4f}, papyrus share {g[5]:.2f}"); print("  power by wavelength, voxels: " + "; ".join(f"{1 / f[i]:.1f}: {P[i]:.4g}" for i in (2, 4, 6, 8, 11, 15, 20, 25, 30, 36, 42, 47)))
