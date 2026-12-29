"""rimwall.py O L3.u8 NZ,NY,NX [NP 8]: which of a laid strip (O.xyz.f4, O.txt, O.g0.u8 or O.g.u8; mappack.py unpack) is the wall at the edge of the scan's mask and no papyrus. The masked scans end in an even shell, 6 to 10 voxels thick, striped across, stairs outside (the edge's grey drawn outwards); WSM v3 reads it as a sheet, the strip follows it, and an ink net calls it ink (PHerc1667, seen on 28 December 2026).
L3: the scan at an eighth of the size, raw. Outside: exactly 0 there and joined to the volume's border (joined on blocks of two, so not through cracks). A place is wall if the nearest outside cell's middle lies within RIM (default 18) voxels: the shell's far side is at most a cell and a half from it. Writes O.rim.u8: 1 wall, 0 not, and prints the shares, the distances' counts (a shell shows as a peak under RIM with a gap behind it) and where along the strip it lies"""
import sys, os, json, numpy as np
from concurrent.futures import ProcessPoolExecutor as Pool   # a worker killed for want of memory ends the program; multiprocessing's Pool would wait for ever
from scipy import ndimage as nd
O, F = sys.argv[1:3]; S3 = tuple(map(int, sys.argv[3].split(","))); NP = int(sys.argv[4]) if len(sys.argv) > 4 else 8; RIM = float(os.environ.get("RIM", 18)); h, w = map(int, open(O + ".txt").read().split()[:2]); Q = float(open(O + ".txt").read().split()[4]); UM = float(os.environ.get("UM", 9.362)); A = (Q * 2e-4 * UM) ** 2; G = O + (".g0.u8" if os.path.exists(O + ".g0.u8") else ".g.u8"); DF = F + ".rim"
def far(z0):   # distance to the outside, eighths of a voxel's 8, capped: 25 a level-3 cell
    a, b = max(z0 - 8, 0), min(z0 + 64 + 8, S3[0]); V = np.memmap(F, "u1", "r", shape=S3)[a:b] == 0; c = np.memmap(DF + "2", "u1", "r", shape=tuple((s + 1) // 2 for s in S3))[a // 2:(b + 1) // 2] > 0; e = np.repeat(np.repeat(np.repeat(c, 2, 0), 2, 1), 2, 2)[a % 2:][:b - a, :S3[1], :S3[2]]
    e = nd.binary_dilation(e, iterations=2, mask=V) | e; n = min(64, S3[0] - z0); r = nd.distance_transform_edt(~e)[z0 - a:z0 - a + n] if e.any() else np.full((n, *S3[1:]), 10.); np.memmap(DF, "u1", "r+", shape=S3)[z0:z0 + n] = np.minimum(np.rint(r * 25), 255); return int(e[z0 - a:z0 - a + n].sum())
def part(x):
    P = np.asarray(np.memmap(O + ".xyz.f4", "f4", "r", shape=(h, w, 3))[:, x:x + 4096]); g = np.asarray(np.memmap(G, "u1", "r", shape=(h, w))[:, x:x + 4096]); ok = np.isfinite(P[..., 0]) & (g > 0); d = np.full(g.shape, 255, "u1"); i = np.rint(P[ok] / 4 - .5).astype(int); i = np.clip(i, 0, np.array(S3) - 1); d[ok] = np.memmap(DF, "u1", "r", shape=S3)[i[:, 0], i[:, 1], i[:, 2]]
    v = d * (8 / 25.); m = v <= RIM; np.memmap(O + ".rim.u8", "u1", "r+", shape=(h, w))[:, x:x + 4096] = m; return [np.bincount(np.minimum((v[g == k] / 4).astype(int), 20), minlength=21) for k in (3, 2, 1)] + [np.array([(m & (g == k)).sum() for k in (3, 2, 1)] + [(g == k).sum() for k in (3, 2, 1)])]
if __name__ == "__main__":
    if not os.path.exists(DF + ".done"):
        V = np.memmap(F, "u1", "r", shape=S3); p = [(0, s % 2) for s in S3]; Z = np.pad(V == 0, p, constant_values=True).reshape((S3[0] + 1) // 2, 2, (S3[1] + 1) // 2, 2, (S3[2] + 1) // 2, 2).all((1, 3, 5)); L, n = nd.label(Z); b = np.unique(np.r_[L[:, 0].ravel(), L[:, -1].ravel(), L[:, :, 0].ravel(), L[:, :, -1].ravel()]); b = b[b > 0]; c = np.isin(L, b); c.astype("u1").tofile(DF + "2"); print(f"zero {Z.mean():.4f}, joined to the border {c.mean():.4f} of the volume"); del L, Z; open(DF, "wb").truncate(int(np.prod(S3)))
        with Pool(NP) as q: list(q.map(far, range(0, S3[0], 64)))
        open(DF + ".done", "w").close()
    open(O + ".rim.u8", "wb").truncate(h * w)
    with Pool(NP) as q: R = list(q.map(part, range(0, w, 4096)))
    H = np.sum([r[:3] for r in R], 0); n = np.sum([r[3] for r in R], 0); X = np.array([r[3][:2].sum() for r in R]) * A; T = np.array([r[3][3:5].sum() for r in R]) * A
    print(json.dumps(dict(cm2=dict(zip(("trusted", "likely", "bridged"), [[round(float(a * A), 1), round(float(b * A), 1)] for a, b in zip(n[:3], n[3:])])), share=round(float(n[:2].sum() / max(n[3:5].sum(), 1)), 4))))
    print("cm2 trusted and likely by distance to the outside, steps of 4 voxels from 0:", ((H[0] + H[1]) * A).round(1).tolist()); print("wall cm2 of followed cm2, each 4,096 columns:", " ".join(f"{a:.0f}/{b:.0f}" for a, b in zip(X, T)))
