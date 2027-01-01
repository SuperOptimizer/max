"""holdmask.py NODES CM OUT.u8.zst --shape Z,Y,X [--slip A:B:MM|LO-HI,..[:core|:out]]... [--boxes never-train.tsv] [--near 15] [--up 12] [--side 512]
The places of a dense winding volume no training cube may hold, as a mask of blocks of 64 voxels of the scan: one zstd frame of ceil(Z/64) * ceil(Y/64) * ceil(X/64) bytes, z slowest; 1: barred, 0: free.
NODES: the strip's nodes (uw strip); CM: centimetres a node.
--slip   the count of turns may step by one across a cut, A to B cm along the strip; MM: the cut's height below the strip's upper rim, one for each equal part of A..B. Barred: the sheets --up mm above and below the cut.
         LO-HI instead of a height: the cut lies somewhere between these two (mm below the rim, as they are), and everything between them is barred; 0-9999 bars the strip's whole height there.
         Where the slip begins and ends (known to 30 cm only, hence --near cm to both sides) every sheet of the strip's whole height, at least 1.2 turns of them: rings round the scroll. core: it runs in to the core, so no ring at A; out: to the outer end, none at B.
--boxes  the rows of this file for "wind": z0 y0 x0 z1 y1 x1; every block they touch.
Checked at the end, else it fails: no free cube of --side voxels, wherever it begins, holds sheets of two of the three places ABOVE the cut, BELOW it, and BEYOND its ends; and no path of free blocks, by sides, edges or corners, leads from ABOVE to BELOW or BEYOND."""
import argparse, sys
import numpy as np, zstandard
from scipy import ndimage as nd
PART = 1 << 24; T = np.dtype([("p", "3f4"), ("th", "f4"), ("comp", "i4"), ("m", "i4"), ("c", "i4"), ("r", "i4")]); S = 64; FULL = np.ones((3, 3, 3), bool)
def args(a=None):
    A = argparse.ArgumentParser(); A.add_argument("nodes"); A.add_argument("cm", type=float); A.add_argument("out"); A.add_argument("--shape", required=True); A.add_argument("--slip", action="append", default=[]); A.add_argument("--boxes"); A.add_argument("--near", type=float, default=15); A.add_argument("--up", type=float, default=12); A.add_argument("--side", type=int, default=512)
    return A.parse_args(a)
def blocks(p, n):   # the blocks that hold these points
    g = np.zeros(n, bool); i = (p // S).astype(np.int64); k = ((i >= 0) & (i < n)).all(1); g[tuple(i[k].T)] = True; return g
def parts(N): return (N[i:i + PART] for i in range(0, len(N), PART))   # (a large scroll has 400 million nodes, 12 GB: never all of them at once)
def turns(th, c, x, w):   # of the strip within w cm of x: the sheets' angle is known but for whole turns, so it is followed along the strip, place by place of 2 mm
    k = np.abs(c - x) < w; g = ((c[k] - x + w) / .2).astype(np.int64); z = np.zeros(int(w * 10) + 2, complex); np.add.at(z, g, np.exp(1j * th[k])); z = z[np.abs(z) > 0]; return np.ptp(np.unwrap(np.angle(z))) / (2 * np.pi) if len(z) > 1 else 0
def band(v, up): return [float(x) for x in v.split("-")] if "-" in v else [float(v) + 5 - up, float(v) + 5 + up]   # a height comes from slips.py, which names the middle of a band 10 mm high: 5 more
def slip(s, N, O, n):
    q = s.split(":"); a, b = float(q[0]), float(q[1]); mm = np.array([band(v, O.up) for v in q[2].split(",")]); open_ = q[3] if len(q) > 3 else ""; e = np.linspace(a, b, len(mm) + 1); wide = "-" in q[2]
    at = (-1e9 if open_ == "core" else a), (1e9 if open_ == "out" else b); near = []
    for x in at:   # a ring of 1.2 turns at least
        w = O.near; L = [(q["th"][k], q["c"][k] * O.cm) for q in (parts(N) if abs(x) < 1e9 else ()) for k in [np.abs(q["c"] * O.cm - x) < 100]]; th, c = [np.concatenate(v) for v in zip(*L)] if L else (None, None)
        while abs(x) < 1e9 and turns(th, c, x, w) < 1.2: w += 2.5; assert w < 100, "no whole turn round the slip's end"
        near.append(w)
    m, U, D, B = (np.zeros(n, bool) for _ in range(4))
    for q in parts(N):
        c = q["c"] * O.cm; lo, hi = (np.interp(c, (e[1:] + e[:-1]) / 2, mm[:, i]) for i in (0, 1)); h = q["r"] * O.cm * 10
        if wide: i = np.clip(np.searchsorted(e, c, "right") - 1, 0, len(mm) - 1); lo, hi = np.minimum(lo, mm[i, 0]), np.maximum(hi, mm[i, 1])   # a part's whole range is barred over its whole length
        d = h - (lo + hi) / 2; ring = (np.abs(c - at[0]) < near[0]) | (np.abs(c - at[1]) < near[1]); within = (c > at[0]) & (c < at[1]); off = ring | within & (h > lo) & (h < hi); P = q["p"]
        for g, k in ((m, off), (U, ~off & within & (d < 0)), (D, ~off & within & (d > 0)), (B, ~off & ~within)): g |= blocks(P[k], n)
    raw = int(m.sum())
    K = -(-(O.side - 1) // S) + 1; cube = lambda g: nd.maximum_filter(g, K, mode="constant", origin=-(K // 2))   # K: so many blocks a cube touches at most; for the cube that begins at a block
    w = np.where(U, 1, np.where(D, 2, np.where(B, 3, 0))).astype("u1"); m |= (U & D) | (U & B) | (D & B); w = w[tuple(nd.distance_transform_edt(w == 0, return_distances=False, return_indices=True))]   # every block takes the side of the sheet next to it, and where two sides meet both are barred: a wall without holes, through voids and air too
    m |= (nd.maximum_filter(w, 3) != nd.minimum_filter(w, 3))
    free = ~cube(m); u, l, o = (cube(x & ~m) & free for x in (U, D, B)); bad = [int((x & y).sum()) for x, y in ((u, l), (u, o), (l, o))]; L, _ = nd.label(~m, FULL); of = [set(np.unique(L[x & ~m])) - {0} for x in (U, D, B)]; ways = [len(of[i] & of[j]) for i, j in ((0, 1), (0, 2), (1, 2))]
    print(f"  slip {a:.0f} to {b:.0f} cm{' ' + open_ if open_ else ''}, rings {', '.join(f'at {x:.0f} cm, {v:.1f} to a side' for x, v in zip(at, near) if abs(x) < 1e9) or 'none'}: {raw} blocks with sheets, {int(m.sum())} with the wall; free cubes with sheets above and below the cut, above and beyond, below and beyond: {bad}; free ground that joins them: {ways}", flush=True)
    if any(bad) or any(ways): raise SystemExit("the mask has holes")
    return m
def words(s):   # the same for the README
    q = s.split(":"); a, b = float(q[0]), float(q[1]); L = q[2].split(","); e = np.linspace(a, b, len(L) + 1); at = lambda x: "the core" if x <= a and q[3:] == ["core"] else "the outer end" if x >= b and q[3:] == ["out"] else f"{x:.0f} cm"; t = f"a cut of the strip {'from ' * (q[3:] == ['core'])}{at(a)} to {at(b)} along it, "
    if "-" not in q[2]: L = [float(v) + 5 for v in L]; return t + f"{min(L):.0f} to {max(L):.0f} mm below its upper rim"
    B = [band(v, 12) for v in L]; W = [v[0] <= 0 and v[1] >= 9999 for v in B]; K = [v for v, w in zip(B, W) if not w]; R = []
    for i, w in enumerate(W):
        if w and R and R[-1][1] == i: R[-1][1] = i + 1
        elif w: R.append([i, i + 1])
    o = " and ".join(f"from {at(e[i])} to {at(e[j])}" for i, j in R) + " " if K else ""
    return t + " and, ".join([f"somewhere {min(v[0] for v in K):.0f} to {max(v[1] for v in K):.0f} mm below its upper rim" for K in [K] if K] + [o + "at a height the ink does not tell (the strip's whole height is barred there)"] * bool(R))
def main(O):
    n = tuple(-(-int(v) // S) for v in O.shape.split(",")); h = np.fromfile(O.nodes, "i8", 4); N = np.memmap(O.nodes, T, "r", 32, (h[0],)); sheet = np.zeros(n, bool); M = np.zeros(n, bool)
    for q in parts(N): sheet |= blocks(q["p"], n)
    for s in O.slip: M |= slip(s, N, O, n)
    j = 0
    if O.boxes:
        for l in open(O.boxes, encoding="utf-8").read().split("\n")[1:]:
            q = l.split("\t")
            if "wind" in q[0]: b = [float(v) for v in q[1:7]]; M[tuple(slice(max(0, int(b[i] // S)), max(0, int(-(-b[i + 3] // S)))) for i in range(3))] = True; j += 1
    K = -(-(O.side - 1) // S) + 1; free = ~nd.maximum_filter(M, K, mode="constant", cval=0); print(f"{O.out}: {n[0]} x {n[1]} x {n[2]} blocks, {int(M.sum())} barred, {(M & sheet).sum() / sheet.sum():.1%} of those with sheets in them; {len(O.slip)} slips, {j} boxes; {(nd.maximum_filter(free, K, mode='constant') & sheet).sum() / sheet.sum():.1%} of the blocks with sheets can still lie in a free cube of {O.side}")
    open(O.out, "wb").write(zstandard.ZstdCompressor(level=19).compress(M.astype("u1").tobytes()))
    open(O.out.replace(".u8.zst", ".txt"), "w", newline="\n").write("".join(words(s) + "\n" for s in O.slip))
    z = open(O.out, "rb").read(); assert zstandard.frame_content_size(z) == n[0] * n[1] * n[2] and np.array_equal(np.frombuffer(zstandard.decompress(z), "u1").reshape(n), M)
if __name__ == "__main__": main(args())
