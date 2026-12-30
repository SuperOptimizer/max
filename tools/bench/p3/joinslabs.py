"""joinslabs.py digest HOME J K [K ...] | solve UW J OUT K K ... | pieces J OUT K K ...: packed slabs (compact.py, whole9.py) put together, for pieces that go through several of them (docs/wsm.md, "Pieces instead of one sheet").
digest: needs slabs K and K + 1 (none: the end). J/K.npz: each patch's surface on papyrus by zone of height (the lower 32 cells, the middle, the upper 32: neighbours share 64 cells and each counts half of them), and what it shares with patches of K + 1: a, b, step of the count, cells. With J/K.npz and J/K-1.npz made, slab K's phase and labels are not needed here any more; J keeps its graph.
solve: each slab alone (J/K.n, once), laid side by side by the commonest difference of the shared cells, then all links and the shared cells (a link each, by their number) in one more solve: OUT.n.
pieces: as pieces.py, for the trusted (missed 0) and for all; links over the seam behind the centre line count as links along the sheet"""
import sys, os, subprocess, time, numpy as np
from concurrent.futures import ProcessPoolExecutor
class Pool(ProcessPoolExecutor):   # a worker killed for want of memory ends the program with an error; multiprocessing's Pool waits for its answer for ever (seven digests hung for half an hour, 2026-12-28)
    def imap_unordered(s, f, x): return super().map(f, x)
    def map(s, f, x): return list(super().map(f, x))
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
AV = sys.argv + [""]
LK = [("a", "i4"), ("b", "i4"), ("k", "i4"), ("w", "f4")]; T = {int(l.split()[0]): [int(v) for v in l.split()[1:]] for l in open("slabs.txt")}; NZ, SP = 372, 308; C = 2 * 9.362e-4; say = lambda *a: print(time.strftime("%X", time.gmtime()), *a, flush=True)
def un(f, t="u1", count=None):
    p = subprocess.Popen(["zstd", "-q", "-d", "-c", f], stdout=subprocess.PIPE); b = p.stdout.read() if count is None else p.stdout.read(count); p.stdout.close(); p.wait() if count is None else p.kill(); p.wait(); return np.frombuffer(b, t)
def graph(J, k): f = open(f"{J}/{k}.g", "rb"); n, m = map(int, f.readline().split()[1:]); c = np.fromfile(f, "i4", n); return n, c, np.fromfile(f, LK, m), np.fromfile(f"{J}/{k}.s", "i4")
def load(H, k, planes=NZ):
    _, y, ny, x, nx = T[k]; h = (planes, ny // 2, nx // 2); c = int(np.prod(h)); b = un(f"{H}/{k}.labt.zst"); i = bytes(b[:80]).index(b"\n") + 1; bz, by, bx, *sh = map(int, bytes(b[:i]).split()[1:]); at = np.frombuffer(b[i:i + 8 * (bz * by * bx + 1)].tobytes(), "i8"); tb = np.frombuffer(b[i + 8 * len(at):].tobytes(), "i4")   # sh: blocks moved by so many cells (recut.c), else none
    return dict(sh=sh or [0, 0, 0], h=h, lab=un(f"{H}/{k}.lab.u8.zst", count=c).reshape(h), d=un(f"{H}/{k}.dphi.zst", "i1", c).reshape(h), pap=un(f"{H}/{k}.pap.zst", count=min(planes, SP) * h[1] * ((h[2] + 7) // 8)).reshape(min(planes, SP), h[1], -1), at=at, tb=tb, by=by, bx=bx, o=(y // 2, x // 2))
def ids(S, z):   # one plane: patch (-1 none) and phase
    l = S["lab"][z].astype("i8"); q = S["sh"]; b = ((z + q[0]) // 16 * S["by"] + (np.arange(S["h"][1])[:, None] + q[1]) // 16) * S["bx"] + (np.arange(S["h"][2])[None] + q[2]) // 16; return np.where(l > 0, S["tb"][np.minimum(S["at"][b] + l - 1, len(S["tb"]) - 1)], -1), np.cumsum(S["d"][z], axis=1, dtype="i1").astype("i2")
def cut(A, B): lo = [max(p, q) for p, q in zip(A["o"], B["o"])]; hi = [min(p + s, q + t) for p, s, q, t in zip(A["o"], A["h"][1:], B["o"], B["h"][1:])]; return tuple(tuple(slice(l - o, h - o) for l, h, o in zip(lo, hi, X["o"])) for X in (A, B))
def papyrus(z):
    if z < SP: return np.unpackbits(A["pap"][z], axis=1, count=A["h"][2]) > 0
    if B is None: return np.ones(A["h"][1:], bool)
    m = np.zeros(A["h"][1:], bool); s, t = cut(A, B); m[s] = (np.unpackbits(B["pap"][z - SP], axis=1, count=B["h"][2]) > 0)[t]; return m
def one(z0):
    n = NP; F = np.zeros((3, 3, n), "i4") ; zs = range(z0, min(z0 + 17, NZ)); L = [ids(A, z) for z in zs]; M = [papyrus(z) & (l[0] >= 0) for z, l in zip(zs, L)]
    def put(i, l0, m, p0, p1, m1, a): x = m & m1 & ((p0 < 0) != (p1 < 0)) & (abs(p0 - p1) < 127); F[0 if z0 + i < 32 else 1 if z0 + i < NZ - 32 else 2, a] += np.bincount(l0[x], None, n).astype("i4")
    for i in range(min(16, len(L))):
        l, p = L[i]
        if i + 1 < len(L): put(i, l, M[i], p, L[i + 1][1], M[i + 1], 0)
        put(i, l[:-1], M[i][:-1], p[:-1], p[1:], M[i][1:], 1); put(i, l[:, :-1], M[i][:, :-1], p[:, :-1], p[:, 1:], M[i][:, 1:], 2)
    u = np.nonzero(F.any((0, 1)))[0]; return u, F[:, :, u]
def share(z):   # plane z of B is plane z + SP of A
    s, t = cut(A, B); a, p = ids(A, z + SP); b, q = ids(B, z); a, p, b, q = a[s], p[s], b[t], q[t]; g = (a >= 0) & (b >= 0); e = (p[g] - q[g]) / 254.; r = np.rint(e - GA); v, c = np.unique((a[g].astype("i8") * (1 << 31) + b[g]) * 5 + r.astype("i8") + 2, return_counts=True); return v, c, np.exp(2j * np.pi * e).sum(), np.exp(2j * np.pi * (p[g] + q[g]) / 254.).sum(), g.sum(), (abs(e - GA - r) > .25).sum()
def digest(H, J, k):
    global A, B, NP, GA
    if os.path.exists(f"{J}/{k}.npz"): return
    t = time.time(); os.makedirs(J, exist_ok=True); [subprocess.run(["zstd", "-q", "-f", "-d", "-o", f"{J}/{k}.{e}", f"{H}/{k}.{e}.zst"], check=True) for e in ("g", "s")]; NP = int(open(f"{J}/{k}.g", "rb").readline().split()[1]); A = load(H, k); assert A["tb"].min() >= 0; B = load(H, k + 1, 64) if k + 1 in T and os.path.exists(f"{H}/{k + 1}.sums.txt") else None; F = np.zeros((3, 3, NP), "i4"); tb = A["tb"]; n16 = np.repeat(np.arange(len(A["at"]) - 1), np.diff(A["at"])); bl = np.full(NP, -1, "i4"); bl[tb] = n16[:len(tb)]; r = {}
    with Pool(int(os.environ.get("NPD", 24))) as q:
        for u, f in q.imap_unordered(one, range(0, NZ, 16)): F[:, :, u] += f
    if B is not None:
        GA = 0.
        with Pool(int(os.environ.get("NPD", 24))) as q: s = q.map(share, range(0, 64, 4))
        w = sum(x[2] for x in s); n = sum(x[4] for x in s); say(f"slab {k} and {k + 1}: phases alike {abs(w) / n:.3f} at {np.angle(w) / 2 / np.pi:+.3f} turns (mirrored {abs(sum(x[3] for x in s)) / n:.3f})"); GA = float(np.angle(w) / 2 / np.pi)
        with Pool(int(os.environ.get("NPD", 24))) as q: s = q.map(share, range(64))
        v, i = np.unique(np.concatenate([x[0] for x in s]), return_inverse=True); c = np.bincount(i, np.concatenate([x[1] for x in s])); r = dict(oa=(v // 5 >> 31).astype("i4"), ob=(v // 5 & (1 << 31) - 1).astype("i4"), ok=(v % 5 - 2).astype("i4"), oc=c.astype("f4"), gauge=GA); n = sum(x[4] for x in s); say(f"  {n} shared cells, phase over .25 turn off on {sum(x[5] for x in s) / n:.4f}, {len(v)} pairs of patches")
    np.savez(f"{J}/tmp{k}.npz", area=np.sqrt((F.astype("f4") ** 2).sum(1)) * C * C, block=bl, dims=np.array([A["by"], A["bx"]]), **r); os.replace(f"{J}/tmp{k}.npz", f"{J}/{k}.npz"); say(f"slab {k}: {NP} patches, surface {np.sqrt((F.astype('f4') ** 2).sum(1)).sum() * C * C:.0f} cm2, {time.time() - t:.0f} s")
def run(UW, g, n, s): r = subprocess.run([UW, "solve", g, n, "--slot", s, "--sect", "128,32,8", "--all", "0"], capture_output=True, text=True); assert not r.returncode, r.stderr; return r.stdout.strip().splitlines()[-1]
def common(d, w): v, i = np.unique(d, return_inverse=True); s = np.bincount(i, w); return int(v[s.argmax()]), float(s.max() / s.sum())
def sided(s, c, faces, umb):   # places round the centre with the right side of the cut behind it (2048 and over above it): files of uw vote from before 2026-12-26 have 2048 for patches that touch it from below. c: middles of the patches, as sheetgeo.py
    n = len(c); g = (abs(s[:n] - 2048) < 1024) & (faces > 0); z = c[g, 0] * 2.; f = lambda i: np.interp(z, umb[:, 0], umb[:, i]); r = s.copy(); p, x = r[:n][g], c[g, 2] * 2 < f(2); r[:n][g] = np.where(x, np.where(c[g, 1] * 2 < f(1), np.maximum(p, 2048), np.minimum(p, 2047)), p); return r
def places(J, k, s):   # needs J/K.geo.npz (sheetgeo.py) and the centre line, umb0.txt or UMB
    u = os.environ.get("UMB", "umb0.txt"); o = f"{J}/{k}.geo.npz"
    if not (os.path.exists(u) and os.path.exists(o)): say(f"slab {k}: the sides of the cut behind the centre as the vote wrote them ({u if os.path.exists(o) else o} is not there)"); return s
    z = np.load(o); r = sided(s, z["c"], z["faces"], np.loadtxt(u)); say(f"slab {k}: {(r != s).sum()} patches put on the other side of the cut behind the centre"); return r
def over(E, S): a, b = E["a"], E["b"]; be = (S >= 1024) & (S < 3072); up = (S >= 2048).astype("i4"); return np.where(be[a] & be[b], up[b] - up[a], 0)   # over the cut behind the centre: 1 from below to above, -1 back, else 0
def sense(E, S, o=None): o = over(E, S) if o is None else o; g = o != 0; k, w, o = E["k"][g], E["w"][g].astype("f8"), o[g]; return int(open("w/sense").read()) if not len(k) and os.path.exists("w/open") else 1 if w[k == o].sum() > w[k == -o].sum() else -1   # by how much an unbroken sheet's count steps over the cut: read from the links themselves (nearly all of one kind; a scroll wound the other way round, PHerc0191, 1218, has 1)
def net(E, S): o = over(E, S); return E["k"] - sense(E, S, o) * o   # 0: along one sheet, +-1: to the next
def joined(J, ks):   # all links of the slabs, one numbering of patches
    E, S, at = [], [], [0]
    for k in ks: n, _, e, s = graph(J, k); e = e.copy(); e["a"] += at[-1]; e["b"] += at[-1]; E.append(e); S.append(places(J, k, s)); at.append(at[-1] + n)
    ne = sum(map(len, E))
    for i, k in enumerate(ks[:-1]): z = np.load(f"{J}/{k}.npz"); g = z["oc"] >= 8; q = np.zeros(g.sum(), LK); q["a"], q["b"], q["k"], q["w"] = z["oa"][g] + at[i], z["ob"][g] + at[i + 1], z["ok"][g], z["oc"][g]; E.append(q)
    return np.concatenate(E), np.concatenate(S), at, ne
if __name__ == "__main__" and AV[1] == "digest": [digest(sys.argv[2], sys.argv[3], int(k)) for k in sys.argv[4:]]
if __name__ == "__main__" and AV[1] == "solve":
    UW, J, O = sys.argv[2:5]; ks = sorted(map(int, sys.argv[5:])); assert ks == list(range(ks[0], ks[-1] + 1)); N = []
    for k in ks:
        if not os.path.exists(f"{J}/{k}.n"): t = time.time(); say(f"slab {k} alone:", run(UW, f"{J}/{k}.g", f"{J}/{k}.part", f"{J}/{k}.s"), f"{time.time() - t:.0f} s"); os.replace(f"{J}/{k}.part", f"{J}/{k}.n")
        N.append(np.fromfile(f"{J}/{k}.n", "i4"))
    for i, k in enumerate(ks[:-1]): z = np.load(f"{J}/{k}.npz"); d, w = common(N[i][z["oa"]] + z["ok"] - N[i + 1][z["ob"]], z["oc"]); N[i + 1] = N[i + 1] + d; say(f"slabs {k} and {k + 1}: the same difference on {w:.3f} of the shared cells")
    if len(ks) > 1:
        E, S, at, ne = joined(J, ks); c = np.concatenate(N).astype("i4"); cost = lambda c, e: float((e["w"] * abs(c[e["b"]] - c[e["a"]] - e["k"])).sum() / e["w"].sum()); say(f"side by side: links {cost(c, E[:ne]):.5f}, shared {cost(c, E[ne:]):.5f}"); t = time.time()
        with open(O + ".g", "wb") as f: f.write(b"uwv1 %d %d\n" % (len(c), len(E))); f.write(c.tobytes()); f.write(E.tobytes())
        S.astype("i4").tofile(O + ".s"); say(run(UW, O + ".g", O + ".n", O + ".s"), f"{time.time() - t:.0f} s"); c = np.fromfile(O + ".n", "i4"); say(f"together: links {cost(c, E[:ne]):.5f}, shared {cost(c, E[ne:]):.5f}"); os.remove(O + ".g"); os.remove(O + ".s")
    else: N[0].astype("i4").tofile(O + ".n")
if __name__ == "__main__" and AV[1] == "pieces":
    J, O = sys.argv[2:4]; ks = sorted(map(int, sys.argv[4:])); E, S, at, ne = joined(J, ks); n = at[-1]; c = np.fromfile(O + ".n", "i4"); A = np.concatenate([sum(z["area"][h] for h in range(3) if (h != 0 or i == 0) and (h != 2 or i == len(ks) - 1)) for i, z in enumerate(np.load(f"{J}/{k}.npz") for k in ks)]).astype("f8"); a, b = E["a"], E["b"]
    nt = net(E, S)
    ms = (c[b] - c[a] != E["k"]) * E["w"].astype("f8"); M, W = (np.bincount(a, w, n) + np.bincount(b, w, n) for w in (ms, E["w"])); q = np.unique(np.minimum(a, b).astype("i8") * n + np.maximum(a, b)); u, v = q // n, q % n; del q; M, W = (x + np.bincount(u, x[v], n) + np.bincount(v, x[u], n) for x in (M, W)); mk = np.where(W > 0, M / np.maximum(W, 1e-9), 9.); say(f"slabs {ks}: {n} patches, {A.sum():.0f} cm2 on papyrus, links missed by weight {ms.sum() / E['w'].sum():.4f}; links over the seam along a sheet {((nt == 0) & (E['k'] != 0)).sum()}")
    along = (nt == 0) & (ms == 0) & (E["w"] >= 4); l_ = None
    for nm, t in (("trusted", mk <= 1e-9), ("by met links alone", np.ones(n, bool))):
        i = np.nonzero(along & t[a] & t[b])[0]; nc, l = connected_components(csr_matrix((np.ones(len(i), "i1"), (a[i], b[i])), (n, n)), False); s0 = np.bincount(l[t], A[t], nc); s = np.sort(s0)[::-1]; tot = s.sum(); big = s[s >= 1]; say(f"  {nm}: {tot:.0f} cm2 ({tot / A.sum():.3f}); half of it in pieces of {s[np.searchsorted(np.cumsum(s), tot / 2)]:.2f} cm2 and over; of 1 cm2 and over {len(big)}, holding {big.sum() / tot:.3f}; of 5 and over {(s >= 5).sum()}, holding {s[s >= 5].sum() / tot:.3f}; largest {np.round(s[:5], 1)}")
        if nm == "trusted": np.savez(O + "-pieces.npz", piece=np.where(t, l, -1).astype("i4"), area=s0.astype("f4"), num=c.astype("i4"), mark=mk.astype("f4"), at=np.array(at), slabs=np.array(ks))
