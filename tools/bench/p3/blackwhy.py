"""blackwhy.py VOTEDIR K TILES Z0 NZ Y0 NY X0 NX (cells of the vote): why do cells have no patch? VOTEDIR/K.lab.u8 and K.tsv (uw vote --keep 2), TILES/pP/tI.bin the vote's tiles. The common phase again from the tiles, and for each cell without a patch the first that holds:
no tile there; no tile calls it papyrus (the net's own mask); papyrus only in tiles left out (worth); the tiles used cancel (coherence .15 and under); an answer, but its patch has under 24 cells. For those of the third and fourth: do grids agree (coherence of the tiles there, each alike)"""
import sys, numpy as np
from collections import defaultdict
D, K, Q = sys.argv[1:4]; z0, nz, y0, ny, x0, nx = map(int, sys.argv[4:10]); _, y_, NY, x_, NX = {int(l.split()[0]): list(map(int, l.split()[1:])) for l in open("slabs.txt")}[int(K)]; N = (372, NY // 2, NX // 2); lab = np.array(np.memmap(f"{D}/{K}.lab.u8", "u1", "r", shape=N)[z0:z0 + nz, y0:y0 + ny, x0:x0 + nx]); h = lab.shape; o = np.array([z0, y0, x0]); x = np.arange(96) + .5; w = np.minimum(np.minimum(x, 96 - x) / 19.2, 1).astype("f4"); W = w[:, None, None] * w[None, :, None] * w[None, None] + 1e-3
any_, pap, papk = (np.zeros(h, "u1") for _ in range(3)); R, wt, Ra, wa = np.zeros(h, "c8"), np.zeros(h, "f4"), np.zeros(h, "c8"), np.zeros(h, "f4"); nt = [0, 0]
for l in open(f"{D}/{K}.tsv"):
    if l[0] == "#": continue
    v = l.split(); a = np.array([int(q) for q in v[7:10]]) - o; lo, hi = np.maximum(a, 0), np.minimum(a + 96, h)
    if (hi <= lo).any(): continue
    b = np.fromfile(f"{Q}/p{v[0]}/t{int(v[1]):07d}.bin", "u1"); e = 96 ** 3; s = tuple(slice(p, q) for p, q in zip(lo, hi)); t = tuple(slice(p - c, q - c) for p, q, c in zip(lo, hi, a)); p = (b[:2 * e].view("<i2").reshape(96, 96, 96)[t] / 2048.).astype("f4"); m = b[3 * e:].reshape(96, 96, 96)[t] > 0; k = v[5] == "1"; nt[k] += 1; any_[s] += 1; pap[s] += m; r = np.exp(2j * np.pi * (p * int(v[2]) + float(v[3]))).astype("c8") * m; Ra[s] += r * W[t]; wa[s] += m * W[t]
    if k: papk[s] += m; ww = float(v[4]) ** 2 * W[t]; R[s] += r * ww; wt[s] += m * ww
coh = np.where(wt > 1e-4, abs(R) / np.maximum(wt, 1e-6), 0); ca = np.where(wa > 1e-4, abs(Ra) / np.maximum(wa, 1e-6), 0); B = lab == 0; c = {}; left = B.copy()
for n, q in (("no tile", any_ == 0), ("no tile calls it papyrus", pap == 0), ("papyrus only in tiles left out", papk == 0), ("tiles used cancel", coh <= .15), ("small patch or none", np.ones(h, bool))): c[n] = left & q; left &= ~q
print(f"tiles used {nt[1]}, left out {nt[0]}; cells {B.size}, black {B.mean():.4f}")
for n, q in c.items(): print(f"  {n:32s} {q.sum() / B.sum():.3f} of the black; tiles on a cell {any_[q].mean() if q.any() else 0:.1f}, calling it papyrus {pap[q].mean() if q.any() else 0:.1f}, coherence of all alike: median {np.median(ca[q]) if q.any() else 0:.2f}, over .7 on {(ca[q] > .7).mean() if q.any() else 0:.3f}")
print(f"  not black: coherence median {np.median(coh[~B]):.3f}, 5 % {np.quantile(coh[~B][::50], .05):.3f}, papyrus in {(pap / np.maximum(any_, 1))[~B].mean():.3f} of the tiles"); cat = np.zeros(h, "u1")
for i, q in enumerate(c.values()): cat[q] = i + 1
np.savez_compressed("black.npz", cat=cat[nz // 2], lab=lab[nz // 2], coh=(coh[nz // 2] * 255).astype("u1"), ang=np.angle(R[nz // 2]).astype("f4"), pap=pap[nz // 2], anyt=any_[nz // 2])
