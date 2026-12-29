"""facelinks.py find HOME J K [NP 16] | see J NAME=NUM.n:K,K,.. .. | walls J OUT NUM.n:K,K,.. : the open face of a sheet as a witness (docs/wsm.md, "Walls and open faces")
facelinks.py mesh HOME J K PUBDIR: published sheets as a judge. Where such a sheet goes on over the border of two blocks, does a link along the sheet lead to the patch the sheet goes on in? By how much of a face is seen
find: a face cell is papyrus with four cells of air (75 um) before it along its patch's normal, from the second cell on; two face cells of two patches that touch (a step of one cell at most) on the same side are the same sheet seen to run on. J/K.face.npy: for each link of J/K.g how many cells of its border are seen so (255 at most). Slab K's labels and papyrus in HOME, J/K.g and J/K.geo.npz
see: of the links along a sheet with a face (FACE=8 cells and over) and of those without, the share the numbers break, by how many cells are seen; runs of broken ones with their height"""
import sys, os, numpy as np
sys.argv, AV = ["joinslabs.py", ""], sys.argv; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import joinslabs as J
from multiprocessing import Pool
FACE = int(os.environ.get("FACE", 8)); SP = J.SP
def zst(f, off, cnt): return J.un(f, count=off + cnt)[off:]
def one(r):   # planes r[0] .. r[1] - 1: pairs of patches and how many cells
    a, b = r; h = H; w8 = (h[2] + 7) // 8; lo, hi = max(a - 6, 0), min(b + 7, SP); P = np.unpackbits(PAP[lo:hi], axis=2, count=h[2]) > 0; keep = None; K = []; ny, nx = h[1:]
    for z in range(a, min(b + 1, SP)):
        l = LAB[z].astype("i8"); i = (z // 16 * BY + np.arange(ny)[:, None] // 16) * BX + np.arange(nx)[None] // 16; p = P[z - lo]; q = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
        if z > lo and z + 1 < hi: q &= P[z - 1 - lo][1:-1, 1:-1] & P[z + 1 - lo][1:-1, 1:-1]
        m = p & (l > 0); m[1:-1, 1:-1] &= ~q; m[:7] = m[-7:] = False; m[:, :7] = m[:, -7:] = False; y, x = np.nonzero(m); d = TB[np.minimum(AT[i[y, x]] + l[y, x] - 1, len(TB) - 1)]; g = d >= 0; y, x, d = y[g], x[g], d[g]; n = NV[d]; G = []
        for s in (1, -1):
            ok = np.ones(len(d), bool); j = np.arange(len(d))
            for t in (2, 3, 4, 5):
                q = np.rint(s * t * n[j]).astype("i4"); zz = z + q[:, 0]; g = (zz >= lo) & (zz < hi); g[g] = ~P[zz[g] - lo, y[j[g]] + q[g, 1], x[j[g]] + q[g, 2]]; j = j[g]
            u = np.zeros((ny, nx), "i4"); u[y[j], x[j]] = d[j] + 1; G.append((u, y[j], x[j], d[j]))
        for s in (0, 1):
            u, yy, xx, dd = G[s]
            if z < b:
                for oy, ox in ((0, 1), (1, 0), (1, 1), (1, -1)): e = u[yy + oy, xx + ox] - 1; g = (e >= 0) & (e != dd); K.append(np.stack([dd[g].astype("i8"), e[g].astype("i8"), (z * 8 + s) * ny * nx * 1 + yy[g].astype("i8") * nx + xx[g]]))
            if keep is not None:
                v, y0, x0, d0 = keep[s]
                for oy in (-1, 0, 1):
                    for ox in (-1, 0, 1): e = u[y0 + oy, x0 + ox] - 1; g = (e >= 0) & (e != d0); K.append(np.stack([d0[g].astype("i8"), e[g].astype("i8"), ((z - 1) * 8 + s) * ny * nx + y0[g].astype("i8") * nx + x0[g]]))
        keep = G
    K = np.concatenate(K, 1); s = K[2] // (ny * nx) % 8; f = np.minimum(K[0], K[1]) * NP * 2 + np.maximum(K[0], K[1]) * 2 + s; o = np.unique(np.stack([f, K[2]]), axis=1); return np.unique(o[0], return_counts=True)
def find(HOME, D, k, pr):
    global H, PAP, LAB, AT, TB, BY, BX, NV, NP; S = J.T[k]; H = (SP, S[2] // 2, S[4] // 2); w = f"{D}/face{k}.lab"; J.subprocess.run(["zstd", "-q", "-f", "-d", "-o", w, f"{HOME}/{k}.lab.u8.zst"], check=True); LAB = np.memmap(w, "u1", "r", shape=(J.NZ, H[1], H[2])); PAP = J.un(f"{HOME}/{k}.pap.zst").reshape(SP, H[1], -1)
    b = J.un(f"{HOME}/{k}.labt.zst"); i = bytes(b[:80]).index(b"\n") + 1; bz, BY, BX = map(int, bytes(b[:i]).split()[1:]); AT = np.frombuffer(b[i:i + 8 * (bz * BY * BX + 1)].tobytes(), "i8"); TB = np.frombuffer(b[i + 8 * len(AT):].tobytes(), "i4").astype("i8"); v = np.load(f"{D}/{k}.geo.npz")["v"]; NV = (v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)).astype("f4"); n, _, E, _ = J.graph(D, k); NP = n; R = [(z, min(z + 14, SP)) for z in range(0, SP, 14)]; assert len(v) <= n
    if pr > 1:
        with Pool(pr) as q: out = list(q.imap_unordered(one, R))
    else:
        from multiprocessing.pool import ThreadPool; out = list(ThreadPool(3).imap_unordered(one, R))
    f, i = np.unique(np.concatenate([o[0] for o in out]), return_inverse=True); c = np.bincount(i, np.concatenate([o[1] for o in out])); q, i = np.unique(f // 2, return_inverse=True); m = np.zeros(len(q)); np.maximum.at(m, i, c)   # the side seen better
    e = np.minimum(E["a"], E["b"]).astype("i8") * n + np.maximum(E["a"], E["b"]); j = np.minimum(np.searchsorted(q, e), len(q) - 1); r = np.where(q[j] == e, m[j], 0); np.save(f"{D}/{k}.face.npy", np.minimum(r, 255).astype("u1")); hit = np.isin(q, e); del LAB; os.remove(w)
    J.say(f"slab {k}: {int(c.sum())} face cells at borders of patches, {len(q)} pairs, with a link {hit.mean():.3f} (by cells {m[hit].sum() / m.sum():.3f}); links along a sheet {(E['k'] == 0).sum()}, with a face of {FACE} cells and over {((r >= FACE) & (E['k'] == 0)).sum()}")
if __name__ == "__main__" and AV[1] == "find": find(AV[2], AV[3], int(AV[4]), int(AV[5]) if len(AV) > 5 else 16)
elif __name__ == "__main__" and AV[1] == "see":
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    for a in AV[3:]:
        nm, r = a.split("=", 1); f, ks = r.rsplit(":", 1); c = np.fromfile(f, "i4"); at = 0
        for k in map(int, ks.split(",")):
            n, _, E, S = J.graph(AV[2], k); cc = c[at:at + n]; at += n
            if not os.path.exists(f"{AV[2]}/{k}.face.npy"): continue
            F = np.load(f"{AV[2]}/{k}.face.npy"); g = E["k"] == 0; e, F = E[g], F[g]; bad = cc[e["a"]] != cc[e["b"]]; w = e["w"].astype("f8"); print(f"{nm} slab {k}: links along a sheet broken: of all {bad.mean():.4f} (by weight {w[bad].sum() / w.sum():.4f})")
            for lo, hi in ((0, 1), (1, 4), (4, 8), (8, 16), (16, 32), (32, 256)): q = (F >= lo) & (F < hi); print(f"   {lo} - {hi - 1} face cells: {q.sum()} links, broken {bad[q].mean():.4f}, by weight {w[q & bad].sum() / max(w[q].sum(), 1):.4f}, their middle weight {np.median(w[q]):.0f}, of the broken {np.median(w[q & bad]) if (q & bad).any() else 0:.0f}")
            i = np.nonzero(bad & (F >= FACE))[0]; ok = ~bad; G = csr_matrix((np.ones(ok.sum(), "i1"), (e["a"][ok], e["b"][ok])), (n, n)); G = G + G.T; x = np.load(f"{AV[2]}/{k}.geo.npz")["c"]; A, B = e["a"][i], e["b"][i]; m = len(i)
            # two broken links are one run if both their ends are the same patches or tied along the sheet
            I = csr_matrix((np.ones(m, "i1"), (np.arange(m), A)), (m, n)); K = csr_matrix((np.ones(m, "i1"), (np.arange(m), B)), (m, n)); GI = G + csr_matrix((np.ones(n, "i1"), (np.arange(n), np.arange(n))), (n, n)); U = ((I @ GI @ I.T) > 0).multiply((K @ GI @ K.T) > 0); U = U + (((I @ GI @ K.T) > 0).multiply((K @ GI @ I.T) > 0)); nc, l = connected_components(U, False); z = (x[A, 0] + x[B, 0]) / 2; lo = np.full(nc, 1e9); hi = np.zeros(nc); np.minimum.at(lo, l, z); np.maximum.at(hi, l, z); h = (hi - lo + 16) * .018724; print("   runs of broken links with a face, by height mm: " + ", ".join(f"{t}+ {int((h >= t).sum())}" for t in (.3, 1, 2, 3, 4, 5)))
elif __name__ == "__main__" and AV[1] == "mesh":
    from PIL import Image
    import glob
    HOME, D, k, PUB = AV[2], AV[3], int(AV[4]), AV[5]; S = J.T[k]; h = (J.NZ, S[2] // 2, S[4] // 2); b = J.un(f"{HOME}/{k}.labt.zst"); i = bytes(b[:80]).index(b"\n") + 1; bz, by, bx = map(int, bytes(b[:i]).split()[1:]); AT = np.frombuffer(b[i:i + 8 * (bz * by * bx + 1)].tobytes(), "i8"); TB = np.frombuffer(b[i + 8 * len(AT):].tobytes(), "i4"); w = f"{D}/mesh{k}.lab"; J.subprocess.run(["zstd", "-q", "-f", "-d", "-o", w, f"{HOME}/{k}.lab.u8.zst"], check=True); L = np.memmap(w, "u1", "r", shape=h)
    n, _, E, _ = J.graph(D, k); F = np.load(f"{D}/{k}.face.npy"); g = E["k"] == 0; A = np.r_[E["a"][g], E["b"][g]].astype("i8"); B = np.r_[E["b"][g], E["a"][g]].astype("i8"); F = np.r_[F[g], F[g]]; W = np.r_[E["w"][g], E["w"][g]]; bl = np.full(n, -1, "i8"); bl[TB] = np.repeat(np.arange(len(AT) - 1), np.diff(AT))[:len(TB)]; o = np.argsort(A * (1 << 26) + bl[B], kind="stable"); A, B, F, W = A[o], B[o], F[o], W[o]; key = A * (1 << 26) + bl[B]; R = []; ns = 0
    for f in sorted(glob.glob(PUB + "/*.z.tif")):
        z = np.asarray(Image.open(f), "f8")
        if (z / 8 - S[0] / 2).max() < 0 or (z[z > 0] / 8 - S[0] / 2).min() > J.SP: continue
        P = np.stack([z] + [np.asarray(Image.open(f[:-5] + a + ".tif"), "f8") for a in "yx"], 2); q = np.rint((P + .5) / 8 - .5 - np.array([S[0] / 2, S[1] / 2, S[3] / 2])).astype("i8"); ok = (P > 0).all(2) & (q >= 0).all(2) & (q < h).all(2) & (q[..., 0] < J.SP); c = np.where(ok[..., None], q, 0); l = L[c[..., 0], c[..., 1], c[..., 2]].astype("i8"); bk = (c[..., 0] // 16 * by + c[..., 1] // 16) * bx + c[..., 2] // 16; d = np.where(ok & (l > 0), TB[np.minimum(AT[bk] + l - 1, len(TB) - 1)], -1); ns += (d >= 0).any()
        for u, v in ((d[:, :-1], d[:, 1:]), (d[:-1], d[1:])): m = (u >= 0) & (v >= 0) & (bl[u] != bl[v]); R.append(np.stack([np.r_[u[m], v[m]], np.r_[v[m], u[m]]]))
    R = np.unique(np.concatenate(R, 1).astype("i8"), axis=1); u, v = R; y = u * (1 << 26) + bl[v]; lo, hi = np.searchsorted(key, y), np.searchsorted(key, y, "right"); T = [];   # for each step of a sheet: all links of its patch into that block
    for j in range(int((hi - lo).max())): m = lo + j < hi; e = lo[m] + j; T.append(np.stack([F[e], B[e] == v[m], W[e]]))
    T = np.concatenate(T, 1); print(f"slab {k}: {ns} sheets, {len(u)} steps over a border, a link into that block for {np.mean(hi > lo):.3f}")
    for lo, hi in ((0, 1), (1, 8), (8, 16), (16, 32), (32, 256)):
        m = (T[0] >= lo) & (T[0] < hi); t = T[:, m]; print(f"   {lo} - {hi - 1} face cells: {m.sum()} links, to another patch than the sheet {1 - t[1].mean():.4f}, by weight {1 - (t[1] * t[2]).sum() / t[2].sum():.4f}; " + "; ".join(f"weight {a}-{b}: {1 - t[1][(t[2] >= a) & (t[2] < b)].mean():.4f}" for a, b in ((0, 50), (50, 100), (100, 200), (200, 1e9)) if ((t[2] >= a) & (t[2] < b)).sum() > 50))
    del L; os.remove(w)
