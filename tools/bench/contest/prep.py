"""prep.py SCROLL L4.npy: SCROLL-umb.txt (z y x each 100 slices, from the organisers' points below the bar) and SCROLL-mask.bin (level 4, papyrus) for wsm tiles --where; counts the tiles. SCROLL.json's "old": the points lie in an older volume; its shift (z y x) at a z, and its stretch in z, to the one that is read"""
import sys, json, urllib.request, numpy as np
S = sys.argv[1]; C = json.load(open(f"pkg/{S}.json")); A = np.load(sys.argv[2], mmap_mode="r"); J = json.load(urllib.request.urlopen(C["umb"], timeout=60)); W = C.get("old"); P = np.array(sorted((p["z"], p["y"], p["x"]) for p in J["control_points"] if p["z"] < (W["bar"] if W else C["bar"])), "f8"); P = P + np.array(W["shift"]) + np.outer((P[:, 0] - W["at"]) * W["stretch"], [1, 0, 0]) if W else P; print(len(P), "points below the bar of", len(J["control_points"]), "last", P[-1])
z = np.arange(0, C["bar"] + 100, 100); f = open(f"pkg/{S}-umb.txt", "w", newline="\n"); np.savetxt(f, np.stack([z, np.interp(z, P[:, 0], P[:, 1]), np.interp(z, P[:, 0], P[:, 2])], 1), "%.1f"); f.close()
m = (np.asarray(A) >= C["mask"]).astype("u1"); m[-(-C["bar"] // 16):] = 0; open(f"pkg/{S}-mask.bin", "wb").write(b"mask 16 %d %d %d\n" % m.shape + m.tobytes()); I = np.pad(m.astype("i4").cumsum(0).cumsum(1).cumsum(2), ((1, 0),) * 3)
T = {int(l.split()[0]): [int(v) for v in l.split()[1:]] for l in open(f"pkg/{S}-slabs.txt")}; SH = [(0, 0, 0), (18, 56, 96), (38, 114, 38), (56, 18, 134)]; tot = {}
for k, (z0, y0, ny, x0, nx) in T.items():
    n = []
    for s in SH:
        g = np.array(np.meshgrid(z0 + s[0] + 154 * np.arange(4), y0 + s[1] + 154 * np.arange((ny - 192 - s[1]) // 154 + 1), x0 + s[2] + 154 * np.arange((nx - 192 - s[2]) // 154 + 1), indexing="ij")).reshape(3, -1); a, b = g // 16, (g + 192 + 15) // 16; sh = np.array(m.shape)[:, None]; a, b = np.minimum(a, sh), np.minimum(b, sh); c = sum((-1) ** (i + j + l) * I[(b, a)[i][0], (b, a)[j][1], (b, a)[l][2]] for i in (0, 1) for j in (0, 1) for l in (0, 1)); n.append(((200 * c > 12 ** 3).sum(), len(c)))
    tot[k] = n; print(k, z0, [int(v[0]) for v in n], "of", n[0][1])
print("tiles", sum(int(v[0]) for n in tot.values() for v in n), "of", sum(v[1] for n in tot.values() for v in n))
