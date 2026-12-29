"""wall.py O UMB [NP 8]: where a laid strip lies on the scan's own wall and on no papyrus. The masked scans keep a thin even shell round the scroll (the container, or what the mask left of it); where the outermost turns are broken off, WSM v3 reads it as the next sheet, the strip follows it and an ink net may call it ink. Run after airdown.py: such ground is marked in O.air.u8 too, becomes "bridged" and leaves "sure"; its cm2 go into O.air.json ("wall"), the marks alone into O.wall.u8.
Told by two things together: (1) the scan along the strip (O.ct.u8) is even: papyrus is a weave, the shell has none. The grey's difference to its 7 x 7 mean, over that mean, over 11 x 11 nodes, is under half of the strip's middle value on more than half of 21 x 21 nodes; (2) at the same height and angle about the centre line UMB nothing that was followed lies more than 60 voxels farther out, on more than half of the patch. Then .9 mm around, over followed ground.
28 December 2026: PHerc1203 34 cm2 of 6,521 followed, PHerc0191 34 of 9,004: every even patch over .5 cm2 at the outer end lies outermost on .79 of itself and more, every one inside the roll (papyrus of faint fibres, 11 cm2 on PHerc0191) on none. PHerc1667's edge is another thing, the grey drawn outwards by the mask: rimwall.py"""
import sys, os, json, numpy as np
from concurrent.futures import ProcessPoolExecutor as Pool   # a worker killed for want of memory ends the program; multiprocessing's Pool would wait for ever
from scipy import ndimage as nd
O, U = sys.argv[1:3]; NP = int(sys.argv[3]) if len(sys.argv) > 3 else 8; H, W = map(int, open(O + ".txt").read().split()[:2]); mm = float(open(O + ".txt").read().split()[4]) * 2e-3 * float(os.environ.get("UM", 9.362)); GN = ".g0.u8" if os.path.exists(O + ".g0.u8") else ".g.u8"; m_ = lambda e, k="r": np.memmap(O + e, "u1", k, shape=(H, W)); S = 6000; E = 80; UZ = np.loadtxt(U); BZ, BA = 32, 720; NZ = int(UZ[-1, 0] / 2 // BZ) + 40
def rough(x):
    s = slice(max(x - E, 0), min(x + S + E, W)); m = (np.asarray(m_(GN)[:, s]) > 1).astype("f4"); c = np.asarray(m_(".ct.u8")[:, s]).astype("f4") * m; u = nd.uniform_filter(c, 7) / np.maximum(nd.uniform_filter(m, 7), .02); r = np.sqrt(nd.uniform_filter(((c - u) * m) ** 2, 11) / np.maximum(nd.uniform_filter(m, 11), .02)) / np.maximum(u, 20); r[m == 0] = np.nan; return r, s
def polar(p):   # radius in voxels, and the bin of 64 voxels of height and half a degree
    y, x = (p[:, i] - np.interp(p[:, 0], UZ[:, 0], UZ[:, i]) for i in (1, 2)); return np.hypot(y, x), np.clip((p[:, 0] / 2 // BZ).astype(int), 0, NZ - 1) * BA + ((np.arctan2(y, x) / (2 * np.pi) % 1) * BA).astype(int) % BA
def xyz(r, c): return np.asarray(np.memmap(O + ".xyz.f4", "f4", "r", shape=(H, W, 3))[r, c]) * 2.
def first(x): r = rough(x)[0][::4, ::4]; X = xyz(slice(0, H, 2), slice(x, x + S, 2)); R, b = polar(X[(np.asarray(m_(GN)[::2, x:x + S:2]) > 1) & np.isfinite(X[..., 0])]); M = np.zeros(NZ * BA, "f4"); np.maximum.at(M, b, R); return np.histogram(r[np.isfinite(r)], 1000, (0, 1))[0], M
def even(q): x, T = q; r, s = rough(x); k = np.isfinite(r); lo = nd.uniform_filter((k & (np.nan_to_num(r) < T)).astype("f4"), 21) > .5 * np.maximum(nd.uniform_filter(k.astype("f4"), 21), .1); return x, np.packbits(nd.binary_opening(lo & k, iterations=6)[:, x - s.start:x - s.start + min(S, W - x)], axis=1)
if __name__ == "__main__":
    if os.path.exists(O + ".wall.u8"): raise SystemExit("wall.py: this strip has its marks already (O.wall.u8)")
    w = np.zeros((H, W), "u1"); a = mm * mm / 100
    with Pool(NP) as P:
        A = list(P.map(first, range(0, W, S))); h = sum(q[0] for q in A); RM = np.max([q[1] for q in A], 0); M = float(np.searchsorted(np.cumsum(h), h.sum() / 2)) / 1000
        for x, b in P.map(even, [(x, M / 2) for x in range(0, W, S)]): n = min(S, W - x); w[:, x:x + n] = np.unpackbits(b, axis=1)[:, :n]
    L, n = nd.label(w); B = nd.find_objects(L); inside = 0; T = []
    for i, o in enumerate(B):
        m = L[o] == i + 1; X = xyz(*o); k = m & np.isfinite(X[..., 0]); R, b = polar(X[k]); f = float((RM[b] - R < 60).mean()) if len(R) else 0; T.append((m.sum() * a, f, o))
        if f <= .5: w[o][m] = 0; inside += m.sum() * a
    G = m_(GN, "r+"); full = np.asarray(G) > 1; tot = full.sum() * a; w = nd.binary_dilation(w > 0, iterations=int(round(.9 / mm)), mask=full); c = [float((w & (np.asarray(G) == g)).sum() * a) for g in (3, 2)]
    assert sum(c) <= .12 * tot, f"too much of the strip would be wall: {c} of {tot}"
    w.astype("u1").tofile(O + ".wall.u8"); G[w] = 1; m_(".air.u8", "r+")[w] = 1
    if os.path.exists(O + ".sure.u8"): m_(".sure.u8", "r+")[w] = 0
    J = json.load(open(O + ".air.json")); J["wall"] = dict(cm2=[round(v, 2) for v in c], followed=round(tot, 1), even_inside=round(float(inside), 2), rough=M); json.dump(J, open(O + ".air.json", "w"))
    print(f"wall: {c[0]:.1f} cm2 of trusted and {c[1]:.1f} of most likely ground lie on the scan's own wall ({sum(c) / tot:.4f} of {tot:.0f} followed); bridged now. Even ground inside the roll, left as it is: {inside:.1f} cm2")
    for z, f, o in sorted(T, key=lambda t: -t[0])[:12]: print(f"  {z:.2f} cm2, outermost {f:.2f}, columns {o[1].start} to {o[1].stop}, rows {o[0].start} to {o[0].stop}")
