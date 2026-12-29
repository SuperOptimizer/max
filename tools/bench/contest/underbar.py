"""underbar.py O BAR: a strip of the ground below the reserved border holds no point at or above it. A bridge can run a few points past the last row the votes reach; publish.py refuses such a strip.
Points of O.xyz.f4 with z >= BAR (scan voxels) become no point at all: xyz not a number, every layer O.*.u8 the value it has where there is no point (its commonest there). Says how many went and of what grade; stops if any of them was followed ground, for then something else is wrong"""
import sys, glob, numpy as np
O, BAR = sys.argv[1], float(sys.argv[2]); h, w = map(int, open(O + ".txt").read().split()[:2]); X = np.memmap(O + ".xyz.f4", "f4", "r+", shape=(h, w, 3)); L = {f: np.memmap(f, "u1", "r+") for f in sorted(glob.glob(O + ".*.u8"))}; L = {f: a.reshape(h, w) for f, a in L.items() if a.size == h * w}
G = [a for f, a in L.items() if f.endswith((".g.u8", ".g0.u8"))]; assert G, "no grades"; at = []; none = {f: np.zeros(256, "i8") for f in L}
for r in range(0, h, 64):
    z = np.asarray(X[r:r + 64, :, 0]) * 2 - .5; no = ~np.isfinite(z); i, j = np.nonzero(~no & (z >= BAR)); at.append((i + r, j))
    if r % 512 == 0:
        for f, a in L.items(): none[f] += np.bincount(a[r:r + 64][no], minlength=256)
i, j = (np.concatenate(v) for v in zip(*at)); g = np.max([a[i, j] for a in G], 0) if len(i) else np.zeros(0, "u1"); assert not (g > 1).any(), f"{int((g > 1).sum())} points of followed ground lie at or above {BAR:.0f}: not a bridge's end, look first"
if len(i):
    X[i, j] = np.nan; X.flush()
    for f, a in L.items(): a[i, j] = none[f].argmax(); a.flush()
print(f"{len(i)} points at or above {BAR:.0f} taken out, all of them bridged; layers' values without a point:", {f[len(O) + 1:-3]: int(n.argmax()) for f, n in none.items()})
