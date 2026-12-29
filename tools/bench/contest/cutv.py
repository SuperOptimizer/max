"""cutv.py CT.u8 N.uwn NZ,NY,NX OZ,OY,OX FROM TO PASS: slabjudge.py's boxes again in another scan of the same papyrus: the places of FROM/k0..k7 (box.txt), the CT, sheet directions and spacing planes (from the tiles PASS) from the other scan, into TO/k0..k7"""
import sys, os, numpy as np
from multiprocessing import Pool
CT, NF = sys.argv[1:3]; S, O = (tuple(int(v) for v in a.split(",")) for a in sys.argv[3:5]); FR, TO, PS = sys.argv[5:8]; B = (480, 640, 640)
def tile(a):   # slabjudge.py's
    p, q = a; b = np.fromfile(p, "u1"); m = 96; ph = b[:2 * m ** 3].view("i2").reshape(m, m, m).astype("f4") / 2048; g = np.sqrt(sum(np.gradient(ph, axis=k) ** 2 for k in range(3))) / 2; pp = b[3 * m ** 3:].reshape(m, m, m) > 0; u = pp * (g < .3); r = lambda v: v.reshape(m // 8, 8, m // 8, 8, m // 8, 8).sum((1, 3, 5)); return np.array([int(v) // 16 for v in q]), r(u * g), r(u * 1.)
if __name__ == "__main__":
    f = open(NF, "rb"); H = f.readline().split(); V = np.frombuffer(f.read(), "u1").reshape(int(H[2]), 4, int(H[4]), int(H[5])); ct = np.memmap(CT, "u1", "r", shape=S); n = tuple(v // 16 + 9 for v in S); den, wt = np.zeros(n, "f4"), np.zeros(n, "f4"); L = [(f"{PS}/t{int(q[0]):07d}.bin", [int(v) for v in q[4:7]]) for l in open(PS + "/tiles.tsv") if l[0].isdigit() for q in [l.split()]]; L = [a for a in L if os.path.exists(a[0])]
    with Pool(24) as P:
        for o, a, b in P.imap_unordered(tile, L, 16): e = tuple(slice(v, v + b.shape[0]) for v in o); den[e] += a; wt[e] += b
    from scipy.ndimage import uniform_filter
    den = uniform_filter(den, 3) / np.maximum(uniform_filter(wt, 3), 1e-3); sp = np.where(den > 1e-3, np.clip(4 * 3 ** -.5 / np.maximum(den, 1e-3), 0, 255), 0).astype("u1"); print("tiles", len(L), "spacing 10 50 90 %, voxels", (np.percentile(sp[sp > 0], [10, 50, 90]) / (4 * 3 ** -.5)).round(1))
    for i in range(8):
        t = open(f"{FR}/k{i}/box.txt").read(); z, y, x = np.array([int(v) for v in t.split()[:6]])[::2] - O; assert y % 4 == 0 and x % 4 == 0;   # z to 8 voxels below, as slabjudge.py has it
        d = f"{TO}/k{i}"; os.makedirs(d, exist_ok=True); open(d + "/box.txt", "w").write(t)
        ct[z:z + B[0], y:y + B[1], x:x + B[2]].tofile(d + "/ct.u8"); np.save(d + "/norm.npy", V[z // 8:(z + B[0]) // 8, :, y // 4:(y + B[1]) // 4, x // 4:(x + B[2]) // 4]); g = np.meshgrid(*[(np.arange(m // 2) * 2 + a) // 16 for a, m in zip((z, y, x), B)], indexing="ij"); sp[tuple(g)].tofile(d + "/fit-sp.u8")
        for t, v in (("t1", 85), ("t2", 85), ("t3", 128), ("t4", 128), ("t5", 128)): np.full(tuple(m // 2 for m in B), v, "u1").tofile(f"{d}/fit-{t}.u8")
