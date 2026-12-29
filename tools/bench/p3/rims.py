"""rims.py HOME J O K [TOP]: where do the trusted pieces (joinslabs.py, one slab K) end? For each cell of a piece within .13 turn of the sheet's middle, its neighbours (6) that lie on the sheet too (within .25 turn) but not in the piece: at a cell without a patch (black: on papyrus, or not), at a patch the trust mark leaves out (a missed link near), at a trusted patch over a link that is not met or too thin, at the slab's face. Shares of the rim's cells: all pieces of 1 cm2 and over, and the TOP largest (20)"""
import sys, os, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); av = sys.argv; sys.argv = av[:1]
import joinslabs as J
def one(z0):
    zs = range(max(z0 - 1, 0), min(z0 + 17, J.NZ)); L = {z: J.ids(S, z) for z in zs}; Q = {z: np.where(l >= 0, PC[np.maximum(l, 0)], -2) for z, (l, _) in L.items()}; o = np.zeros((2, 6), "i8")
    for z in range(z0, min(z0 + 16, J.NZ)):
        q, p = Q[z], L[z][1]; c = (q >= 0) & (abs(p) < 33) & (np.where(q >= 0, A[np.maximum(q, 0)], 0) >= 1); t = c & (np.where(q >= 0, A[np.maximum(q, 0)], 0) >= CUT); pap = np.unpackbits(S["pap"][min(z, J.SP - 1)], axis=1, count=S["h"][2]) > 0
        for d in range(6):
            if d < 2:
                n = z + (1 if d else -1)
                if not 0 <= n < J.NZ: o[0, 4] += c.sum(); o[1, 4] += t.sum(); continue
                qn, pn = Q[n], L[n][1]; pp = np.unpackbits(S["pap"][min(n, J.SP - 1)], axis=1, count=S["h"][2]) > 0
            else: sh = (1 if d % 2 else -1, d // 2 - 1); qn, pn, pp = (np.roll(v, sh[0], sh[1]) for v in (q, p, pap))
            blk = qn == -2; on = (abs(pn) < 64) & (qn != q); K = np.where(blk, np.where(pp, 0, 1), np.where(qn == -1, 2, 3))
            for i, m in enumerate((c, t)): x = m & on; o[i] += np.r_[np.bincount(K[x], None, 4), 0, 0]; o[i, 5] += (m & (abs(pn) < 64) & (qn == q)).sum()
    return o
if __name__ == "__main__":
    H, D, O, k = av[1:5]; top = int(av[5]) if len(av) > 5 else 20; Z = np.load(O + "-pieces.npz"); PC, A = Z["piece"], Z["area"]; CUT = np.sort(A)[-top]; S = J.load(H, int(k)); mk = Z["mark"]
    with Pool(24) as p: r = sum(p.map(one, range(0, J.NZ, 16)))
    for n, o in zip(("pieces of 1 cm2 and over", f"the {top} largest"), r): e = o[:5]; print(f"{n}: rim {e.sum()} neighbours ({e.sum() / (e.sum() + o[5]):.4f} of all on the sheet): black on papyrus {e[0] / e.sum():.3f}, black in air {e[1] / e.sum():.3f}, patch not trusted {e[2] / e.sum():.3f}, trusted patch but no met link {e[3] / e.sum():.3f}, slab's face {e[4] / e.sum():.3f}")
