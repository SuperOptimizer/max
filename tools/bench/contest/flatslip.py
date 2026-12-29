"""flatslip.py J KLO KHI U.n [OUT]: does a count of turns slip along a flat plane? Papyrus knows no planes; the cubes a count is solved in do (units.py CUBE 256 or 64 cells, 2 voxels each, shifted by half or not).
For every plane 128 voxels from the last, on z, y and x, whole and in tiles of 512 x 512 voxels: the share of the weight of v3's links over it that the count leaves unmet, against the four planes on either side.
facegate.py asks only the faces of the unshifted cubes of 512 voxels, and takes those of the shifted ones for the quiet ground beside: on 28 December 2026 it let a count of PHerc0139 pass whose tears had only moved there.
A plane stands out: over .03 unmet and 2.5 times as much as beside. A patch: tiles of one plane that touch, each over .10 and 3 times beside, together over .002 of the weight over the plane, three or more, and one way (the turns the count is off by have one sign by weight, over .5 net): so a count slips; noise goes both ways.
Prints them, the worst first; OUT-flat.tsv: a line for each tile of either, its box in voxels (z0 z1 y0 y1 x0 x1, 192 voxels to each side of the plane) for all who learn or judge by the turns: no box of theirs should lie across one. Exit 2 if a plane stands out. NP processes (6)"""
import sys, os, numpy as np, warnings
ST, TL, M, Q = 128, 512, 260, 50; LK = [("a", "i4"), ("b", "i4"), ("k", "i4"), ("w", "f4")]
def one(a):
    J, k, U, at = a; f = open(f"{J}/{k}.g", "rb"); n, m = map(int, f.readline().split()[1:]); f.seek(4 * n, 1); L = np.fromfile(f, LK, m); g = np.load(f"{J}/{k}.geo.npz"); q = np.full((n, 3), np.nan, "f4"); r = len(g["c"]); q[:r] = g["c"] * 2; q[:r][g["faces"] == 0] = np.nan; c = np.fromfile(U, "i4", n, offset=4 * at)
    a, b = L["a"], L["b"]; ok = np.isfinite(q[a, 0]) & np.isfinite(q[b, 0]) & (c[a] > -2 ** 29) & (c[b] > -2 ** 29); a, b, w = a[ok], b[ok], L["w"][ok].astype("f8"); e = c[b] - c[a] - L["k"][ok]; bad = w * (e != 0); s = w * np.clip(e, -1, 1); out = []
    for d in range(3):   # planes z0 = ST * t with p <= z0 < q
        i, j = np.ceil(q[a, d] / ST).astype("i8"), np.ceil(q[b, d] / ST).astype("i8"); up = np.where(j > i, 1, -1); i, j = np.minimum(i, j), np.maximum(i, j); x = i < j; o = [v for v in range(3) if v != d]; t = (q[a][x][:, o] // TL).astype("i8"); key = (t[:, 0] * Q + t[:, 1]) * M; N = Q * Q * M
        out.append([np.cumsum((np.bincount(key + i[x], v, N) - np.bincount(key + j[x], v, N)).reshape(Q * Q, M), 1).astype("f4") for v in (w[x], bad[x], (s * up)[x])])
    return np.array(out)
def side(s, W, f=np.nanmedian): x = np.where(W > 0, s, np.nan); return f(np.stack([np.roll(x, o, -1) for o in (-4, -3, -2, -1, 1, 2, 3, 4)]), 0)
def patches(ok):   # tiles of one plane that touch
    from scipy.ndimage import label
    return label(ok, np.ones((3, 3)))
if __name__ == "__main__":
    import multiprocessing as mp; warnings.simplefilter("ignore"); J, lo, hi, U = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; O = sys.argv[5] if len(sys.argv) > 5 else None; A = []; at = 0
    for k in range(lo, hi + 1): A.append((J, k, U, at)); at += int(open(f"{J}/{k}.g", "rb").readline().split()[1])
    assert at * 4 == os.path.getsize(U), (at, os.path.getsize(U) / 4); R = 0
    with mp.get_context("fork" if hasattr(os, "fork") else "spawn").Pool(int(os.environ.get("NP", 6))) as p:
        for r in p.imap(one, A): R = R + r.astype("f8")
    kind = lambda z: "cubes" if z % 512 == 0 else "shifted cubes" if z % 512 == 256 else "small cubes"; pl, pt, rows = [], [], []; name = "zyx"
    for d in range(3):
        W, B, S = R[d]; o = [v for v in range(3) if v != d]
        def row(i, p, what):
            b = [0] * 6; b[2 * d], b[2 * d + 1] = p * ST - 192, p * ST + 192
            for v, t in zip(o, (i // Q, i % Q)): b[2 * v], b[2 * v + 1] = int(t) * TL, int(t) * TL + TL
            rows.append((name[d], p * ST, what, *b, round(float(s[i, p]), 3), round(float(np.nan_to_num(c[i, p])), 3), int(W[i, p])))
        s = B / np.maximum(W, 1e-9); c = side(s, W); T = W.sum(0); P = B.sum(0) / np.maximum(T, 1e-9); C = side(P, T); big = T > .1 * np.median(T[T > 0]); ok = (W > .02 * np.percentile(W[W > 0], 90)) & (s > .10) & (s > 3 * np.nan_to_num(c)); out = big & (P > .03) & (P > 2.5 * C)
        for p in np.nonzero(big)[0]:
            l, n = patches(ok[:, p].reshape(Q, Q)); l = l.ravel(); mine = set()
            for u in range(1, n + 1):
                g = l == u; x = (B[g, p] - np.nan_to_num(c[g, p]) * W[g, p]).sum(); way = abs(S[g, p].sum()) / max(B[g, p].sum(), 1e-9)
                if g.sum() >= 3 and x > .002 * T[p] and way > .5: pt.append((x, f"{name[d]} {p * ST} ({kind(p * ST)}) {int(g.sum())} tiles, {x / T[p]:.4f} of the plane, {way:.2f} one way")); mine |= set(np.nonzero(g)[0])
            if out[p]: pl.append(((P[p] - C[p]) * T[p], f"{name[d]} {p * ST} ({kind(p * ST)}) {P[p]:.3f} (beside {C[p]:.3f})")); mine |= set(np.nonzero(ok[:, p])[0])
            for i in sorted(mine): row(i, p, "plane" if out[p] else "patch")
    all_ = R[0, 1].sum() / R[0, 0].sum(); f = lambda q, n: "; ".join(t for _, t in sorted(q, reverse=True)[:n]) or "none"
    print(f"FLAT SLIPS: {len(pl)} planes stand out: {f(pl, 12)}"); print(f"  patches on single planes: {len(pt)}: {f(pt, 16)}"); print(f"  {len(rows)} tiles; unmet over planes of z {all_:.4f}")
    if O: open(O + "-flat.tsv", "w", newline="\n").write("axis\tplane\twhat\tz0\tz1\ty0\ty1\tx0\tx1\tunmet\tbeside\tweight\n" + "".join("\t".join(map(str, r)) + "\n" for r in sorted(rows)))
    sys.exit(2 if pl else 0)
