# bands.py DIR UM [STEP cm]: where the papyrus of a strip is followed: per STEP cm of length, from the outer end inwards, the share of each eighth of the z range (low z first) that is followed (grade 2, 3), of what lies between the strip's own lowest and highest z there
import sys, numpy as np
D, um = sys.argv[1], float(sys.argv[2]); st = float(sys.argv[3]) if len(sys.argv) > 3 else 25
h, w = [int(v) for v in open(D + "/s.txt").read().split()[:2]]; mm = 8 * um / 1000; g = np.memmap(D + "/s.g.u8", "u1", "r", shape=(h, w)); x = np.memmap(D + "/s.xyz.f4", "f4", "r", shape=(h, w, 3)); q = 6
G = np.asarray(g[::q, ::q]); Z = np.asarray(x[::q, ::q, 0]) * 2 - .5; k = G >= 2; zz = Z[k]; a, b = np.percentile(zz, [.2, 99.8]); e = np.linspace(a, b, 9); full = (e[1] - e[0]) * um / 1e4; n = int(st * 10 / mm / q); W = G.shape[1]
print("z", e.round().astype(int), "length", round(w * mm / 1000, 2), "m; one eighth is", round(full, 2), "cm high; core at 0")
for c in range(W - (W % n or n), -1, -n):
    s = slice(c, min(c + n, W)); m = (s.stop - s.start) * q * mm / 10; H = np.histogram(Z[:, s][k[:, s]], e)[0] * (q * mm / 10) ** 2 / m / full; print(f"{c * q * mm / 10:6.0f} cm", " ".join(f"{v:4.2f}" for v in H), f" bridged {(G[:, s] == 1).mean() / max((G[:, s] > 0).mean(), 1e-9):.2f}")
