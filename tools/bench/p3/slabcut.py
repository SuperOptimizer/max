"""slabcut.py PREFIX NUM.i16 JUDGEDIR NAME Z0 Y0 X0 NZ NY NX [NUMBERS GRAPH.g] (env UMB=FILE, SENSE=-1): a kept slab's field cut into the boxes JUDGEDIR/k0..k7 as f-NAME.npz (no coherence: zeros), and with NUMBERS and GRAPH its links as f-NAME-graph.npz, so that markl.py reads the slab's own mark there.
The slab's count has a seam behind the centre line (uw vote --umb: x below it, at its y), where it steps by a turn on an unbroken sheet; faults.py knows nothing of it and calls each crossing a fault. With UMB the seam is taken out of the numbers (not out of the links), scan voxels as in the file. Right for a box the line runs through or that lies behind it."""
import os, sys, numpy as np
P, F, J, nm = sys.argv[1:5]; O = np.array([int(v) for v in sys.argv[5:8]]); N = tuple(int(v) // 2 for v in sys.argv[8:11]); mm = lambda f, t: np.memmap(f, t, "r", shape=N); G = sys.argv[11:13]
if G:
    f = open(G[1], "rb"); n, m = map(int, f.readline().split()[1:]); np.fromfile(f, "i4", n); Q = np.fromfile(f, [("a", "i4"), ("b", "i4"), ("k", "i4"), ("w", "f4")], m); c = np.fromfile(G[0], "i4"); f = open(P + ".labt", "rb"); bz, by, bx = map(int, f.readline().split()[1:]); at = np.fromfile(f, "i8", bz * by * bx + 1); tb = np.fromfile(f, "i4")
U = np.loadtxt(os.environ["UMB"]) if os.environ.get("UMB") else None; SENSE = int(os.environ.get("SENSE", -1))
for i in range(8):
    D = f"{J}/k{i}"; B = [int(float(v)) for v in open(D + "/box.txt").read().split()[:6]]; o = (np.array(B[::2]) - O) // 2; h = (np.array(B[1::2]) - B[::2]) // 2; s = tuple(slice(u, u + v) for u, v in zip(o, h)); num, phi = np.array(mm(F, "i2")[s]), np.array(mm(P + ".phi.i8", "i1")[s])
    if U is not None:
        z, y, x = (B[2 * a] + 2 * np.arange(h[a]) + 1. for a in range(3)); cy, cx = (np.interp(z, U[:, 0], U[:, a])[:, None, None] for a in (1, 2)); num[(num > -32768) & (y[None, :, None] < cy) & (x[None, None] < cx)] -= SENSE
    np.savez(f"{D}/f-{nm}.npz", num=num, phi=phi, coh=np.zeros(phi.shape, "u1"))
    if G:
        l = np.array(mm(P + ".lab.u8", "u1")[s]).astype("i8"); g = [np.arange(u, u + v) // 16 for u, v in zip(o, h)]; b = (g[0][:, None, None] * by + g[1][None, :, None]) * bx + g[2][None, None]; lab = np.where(l > 0, tb[np.minimum(at[b] + l - 1, len(tb) - 1)], -1).astype("i4"); u = np.unique(lab[lab >= 0]); near = np.zeros(n, bool); near[u] = True
        for _ in range(2): k = near[Q["a"]] | near[Q["b"]]; near[Q["a"][k]] = True; near[Q["b"][k]] = True   # the patches here, those linked to them, and theirs
        q = Q[near[Q["a"]] & near[Q["b"]]].copy(); w = np.nonzero(near)[0]; r = np.full(n, -1, "i4"); r[w] = np.arange(len(w)); q["a"], q["b"] = r[q["a"]], r[q["b"]]; np.savez(f"{D}/f-{nm}-graph.npz", Q=q, L=len(q), c=c[w], P=len(w), lab=np.where(lab >= 0, r[np.maximum(lab, 0)], -1).astype("i4"))
