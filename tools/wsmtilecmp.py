"""wsmtilecmp.py DIR_A DIR_B: the same tiles run two ways, tile by tile, before any sync. B is brought onto A by one sign and one offset a tile (all a phase is
known up to); then over cells with papyrus (band over .35 in A): the share over half a turn off, the median |difference| in turns; the median tile, the tiles over 2 % and the worst
by name are what docs/wsm.md's second rule for number formats reads, with A the f32 run."""
import sys, os, numpy as np
A, B = sys.argv[1:3]; N = 96 ** 3; fa, me, bd, nm = [], [], [], []
def rd(p):
    r = np.fromfile(p, np.uint8); return r[:2 * N].view(np.int16) / 2048., r[2 * N:3 * N] / 255., r[3 * N:4 * N] > 0
na, nb = ({os.path.relpath(os.path.join(r, f), d) for r, _, F in os.walk(d) for f in F if f.endswith(".bin")} for d in (A, B))   # (--tta: a folder an orientation)
if na != nb: print(f"NOT THE SAME TILES: {len(na)} and {len(nb)}, {len(na & nb)} in both")
for f in sorted(na & nb):
    p, b, g = rd(f"{A}/{f}"); q, c, _ = rd(f"{B}/{f}"); m = g & (b > .35)
    if m.sum() < 1000: continue
    p, q = p[m], q[m]; best = None
    for s in (1, -1):
        d = p - s * q; d = np.abs(d - np.median(d)); e = ((d > .5).mean(), np.median(d)); best = e if best is None or e < best else best
    nm.append(f[:-4]); fa.append(best[0]); me.append(best[1]); bd.append(np.abs(b - c)[m].mean())
fa = np.array(fa); print(f"{len(fa)} tiles: over half a turn off {100 * fa.mean():.3f} % (worst tile {100 * fa.max():.2f} %, tiles over 5 %: {(fa > .05).sum()}); median |d| {np.mean(me):.4f} turns; band |d| {np.mean(bd):.4f}; median tile {100 * np.median(fa):.4f} %, tiles over 2 %: {(fa > .02).sum()}; worst: " + ", ".join(f"{nm[i]} {100 * fa[i]:.1f} %" for i in np.argsort(-fa)[:4]))
