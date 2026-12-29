"""vvote.py BOX OUT.npz PASS...: one winding field of a box from the tiles of several passes (v8tiles.py; or BOX/t alone): docs/wsm.md, "Eight passes and a vote".
Each tile's sign and offset from the others' common phase (its own share taken out), its worth from how well it stands still against it; patches of sheet from the common phase; the least cut over patches and tiles, where a tile says of each patch in it which number it has.
Environment: LAM .2 (a disagreement between sheets, against one across a sheet), VOTE .1 (a cell of a tile's count against a cell of a border), WMIN .4, EVID 1 (the weight of a link through air against one through papyrus), UW. OUT: num, phi, coh as vsheet.py, and conf: the share of the votes that a cell's number has"""
import sys, os, time, subprocess, numpy as np
from scipy.ndimage import map_coordinates
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree, breadth_first_order
D, OUT = sys.argv[1:3]; PASS = sys.argv[3:]; UW = os.environ.get("UW", "tmp/uw-v.exe"); ev = lambda k, d: float(os.environ.get(k, d)); LAM, VOTE, WMIN = ev("LAM", .2), ev("VOTE", .1), ev("WMIN", .4); PB = 16; TAU = 2 * np.pi; t0 = time.time()
B = np.array(open(D + "/box.txt").read().split(), float); o = B[[0, 2, 4]]; n = tuple(int(v) for v in (B[[1, 3, 5]] - o) // 2); c0, c1 = B[6:8], B[8:10]
def say(*a): print(f"{time.time() - t0:6.1f}", *a, flush=True)
T = []   # file, origin in cells, cells a side, the tile's own cell in cells of the grid
for p in PASS:
    um, side = [float(v) for v in open(f"{D}/{p}.txt").read().split()[:2]]; r = um / 9.6 if um > 9.6 else 1.; h = int(side) // 2
    import glob
    for l in sorted({l for g in glob.glob(f"{D}/{p}/tiles*.tsv") for l in open(g)}):
        if not l[0].isdigit(): continue
        w = l.split(); f = f"{D}/{p}/t{int(w[0]):07d}.bin"; q = (np.array([int(v) for v in w[4:7]]) * r - 64) / 2
        if os.path.exists(f) and (q < np.array(n) - 4).all() and (q + h * r > 4).all(): T.append((f, q, h, r, p, tuple(int(v) for v in w[1:4])))
N = len(T)
def tile(k):   # phase (turns), band, papyrus on the grid's own cells, where they begin
    f, q, h, r = T[k][:4]; b = np.fromfile(f, np.uint8); e = h ** 3; ph = b[:2 * e].view(np.int16).reshape(h, h, h).astype("f4") / 2048; bd = b[2 * e:3 * e].reshape(h, h, h); m = b[3 * e:].reshape(h, h, h) > 0
    if r == 1 and (q == np.rint(q)).all(): return ph, bd, m, q.astype(int)
    a = np.ceil(q).astype(int); g = [(np.arange(int((h - 1) * r - 1)) + a[c] + .5 - q[c]) / r - .5 for c in range(3)]; G = np.meshgrid(*g, indexing="ij"); s = lambda v, o_: map_coordinates(v, G, order=o_, mode="nearest"); return s(ph, 1), s(bd, 0), s(m.astype(np.uint8), 0) > 0, a
wr = lambda d: d - np.rint(d); WIN = {}
def win(s):
    if s not in WIN: x = np.arange(s) + .5; w = np.minimum(np.minimum(x, s - x) / (.2 * s), 1).astype("f4"); WIN[s] = w[:, None, None] * w[None, :, None] * w[None, None] + 1e-3
    return WIN[s]
def cut(q, s): lo, hi = np.maximum(q, 0), np.minimum(q + s, n); return tuple(slice(l, h) for l, h in zip(lo, hi)), tuple(slice(l - v, h - v) for l, h, v in zip(lo, hi, q))
sg = np.ones(N); off = np.zeros(N); worth = np.ones(N); psi = np.zeros(n, "c8"); K = [None] * N; E = [None] * N
first = os.path.exists(D + "/signs.npz") and np.load(D + "/signs.npz")
def put(k, w):   # the tile's share of the common phase, taken out (w < 0) or put in
    global psi; ph, bd, m, q = tile(k); a, e = cut(q, ph.shape[0]); psi[a] += (np.float32(w) * win(ph.shape[0]) * m)[e] * np.exp(np.complex64(2j * np.pi) * (ph[e] * np.float32(sg[k]) + np.float32(off[k])))
def sound(k):   # its band's place on the turn, and how plainly its phase rises outwards
    ph, bd, m, q = tile(k); w = bd.astype("f4") * m; z = (w * np.exp(2j * np.pi * ph)).sum(); s = slice(None, None, 4); g = np.array([(wr(np.diff(ph[s, s, s], axis=a)) * 1.).sum() for a in range(3)]); C = (q + ph.shape[0] / 2) * 2 + o; e = np.clip((C[0] - B[0]) / (B[1] - B[0]), 0, 1); u = C[1:] - (c0 + e * (c1 - c0)); return -np.angle(z) / TAU, float(g[1:] @ u) / (np.linalg.norm(u) * abs(g).sum() + 1e-9)
f0 = [k for k in range(N) if T[k][4] == PASS[0]]; at = {T[k][5]: k for k in f0}; ln = []; V0 = {k: sound(k) for k in f0}
for k in f0:   # the first pass: signs along the surest links between tiles that share a side, the whole then by the outward votes
    gz = T[k][5]
    for d in ((0, 0, 1), (0, 1, 0), (1, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0), (0, 1, -1), (1, 0, -1), (1, -1, 0)):
        j = at.get(tuple(a + b for a, b in zip(gz, d)))
        if j is None: continue
        (pa, _, ma, qa), (pb, _, mb, qb) = tile(k), tile(j); lo, hi = np.maximum(qa, qb), np.minimum(qa + pa.shape[0], qb + pb.shape[0]); ca, cb = (tuple(slice(l - v, h_ - v, 2) for l, h_, v in zip(lo, hi, q)) for q in (qa, qb)); m = ma[ca] & mb[cb]
        if m.sum() < 200: continue
        x, y = pa[ca][m], pb[cb][m]; s, d_ = abs(np.exp(2j * np.pi * (x - y)).mean()), abs(np.exp(2j * np.pi * (x + y)).mean()); ln.append((k, j, 1 if s > d_ else -1, abs(s - d_) * m.sum() ** .5))
ln = np.array(ln); ia, ib = ln[:, 0].astype(int), ln[:, 1].astype(int); mst = minimum_spanning_tree(csr_matrix((1 / (ln[:, 3] + 1e-6), (ia, ib)), (N, N))); _, cm = connected_components(mst, False); mst = (mst + mst.T).tocsr(); S_ = {(a, b): v for a, b, v in zip(ia, ib, ln[:, 2])}
for c in np.unique(cm[f0]):
    w = [k for k in f0 if cm[k] == c]; od, pr = breadth_first_order(mst, w[0], False)
    for v in od[1:]: sg[v] = sg[pr[v]] * S_.get((pr[v], v), S_.get((v, pr[v])))
    sg[w] *= np.sign(sum(sg[k] * V0[k][1] for k in w)) or 1
say(f"first pass: weight of links not met {ln[ln[:, 2] * sg[ia] * sg[ib] < 0, 3].sum() / ln[:, 3].sum():.4f}, against the outward votes {np.mean([sg[k] * V0[k][1] < 0 for k in f0]):.3f}")
for k in range(N):
    if k in V0: z, v = V0[k]
    else:   # a later pass: against what is there
        z, v = sound(k); ph, bd, m, q = tile(k); a, e = cut(q, ph.shape[0]); w = (win(ph.shape[0]) * m)[e]; f = np.exp(np.complex64(2j * np.pi) * ph[e]); s, d = abs((w * psi[a] * f.conj()).sum()), abs((w * psi[a] * f).sum()); sg[k] = 1 if s >= d else -1
    off[k] = sg[k] * z; E[k] = np.exp(1j * TAU * off[k]); worth[k] = .7; put(k, worth[k] ** 2)
say(N, "tiles of", len(PASS), "passes"); hold = .15
for it in range(int(ev("SWEEPS", 3))):
    fl = 0; mv = []; new = np.zeros(N)
    for k in np.random.default_rng(it).permutation(N):
        ph, bd, m, q = tile(k); a, e = cut(q, ph.shape[0]); w = (win(ph.shape[0]) * m)[e]; f = np.exp(np.complex64(2j * np.pi) * ph[e]); own = np.float32(worth[k] ** 2) * w * (f if sg[k] > 0 else f.conj()) * np.complex64(np.exp(1j * TAU * off[k])); r = psi[a] - own; l = abs(r); W = float((w * l).sum()) + 1e-6; s = (w * r * f.conj()).sum() / W; d = (w * r * f).sum() / W
        if W < 1: new[k] = worth[k]; continue
        ns = sg[k] if abs(abs(s) - abs(d)) < .02 else (1 if abs(s) > abs(d) else -1); z = s if ns > 0 else d; base = E[k] if ns == sg[k] else E[k].conj(); E[k] = base; no = np.angle(z + hold * base) / TAU; fl += ns != sg[k]; mv.append(abs(wr(no - off[k]))); nw = float(max(abs(s if ns > 0 else d) - abs(d if ns > 0 else s), .01)); psi[a] = r + np.float32(nw ** 2) * w * (f if ns > 0 else f.conj()) * np.complex64(np.exp(1j * TAU * no)); sg[k], off[k], worth[k] = ns, no, nw
    say(f"sweep {it}: signs turned {fl / N:.3f}, offsets moved, median {np.median(mv):.3f}, worth 5 50 95 %", np.round(np.percentile(worth, [5, 50, 95]), 2))
    if fl / N < .002 and it: break
med = {p: np.median(worth[[t[4] == p for t in T]]) for p in PASS}; keep = np.array([worth[k] >= WMIN * med[T[k][4]] for k in range(N)]); say("median worth a pass:", {p: round(float(v), 2) for p, v in med.items()}, f"tiles left out {1 - keep.mean():.3f}")
psi = np.zeros(n, "c8"); wt = np.zeros(n, "f4"); st = np.zeros((3, *n), "f4"); pap = np.zeros(n, bool)
for k in range(N):
    ph, bd, m, q = tile(k); a, e = cut(q, ph.shape[0]); pap[a] |= m[e]
    if not keep[k]: continue
    f = ph * np.float32(sg[k]) + np.float32(off[k]); w = np.float32(worth[k] ** 2) * win(ph.shape[0]) * m; psi[a] += (w * np.exp(np.complex64(2j * np.pi) * f))[e]; wt[a] += w[e]
    for ax in range(3): st[ax][a] += (w * np.pad(np.diff(f, axis=ax), [(0, 1) if v == ax else (0, 0) for v in range(3)]))[e]
ok = wt > 1e-4; coh = np.where(ok, abs(psi) / np.maximum(wt, 1e-6), 0).astype("f4"); phi = (np.angle(psi) / TAU).astype("f4"); st /= np.maximum(wt, 1e-6); del psi; ok &= coh > .15; say(f"common phase: {ok.sum() / pap.sum():.3f} of the papyrus, median coherence {np.median(coh[ok]):.3f}")
evi = None
if ev("EVID", 1) < 1:   # a link through air weighs EVID of one through papyrus (the scan's mean on a cell: nothing at 60, all at 95), so that a wall of the count that must stand somewhere stands in air
    c_ = np.memmap(D + "/ct.u8", "u1", "r", shape=tuple(int(v) * 2 for v in n)); evi = np.stack([c_[2 * z:2 * z + 2].reshape(2, n[1], 2, n[2], 2).mean((0, 2, 4)) for z in range(n[0])]).astype("f4"); evi = ev("EVID", 1) + (1 - ev("EVID", 1)) * np.clip((evi - 60) / 35, 0, 1)
def pairs(ax):
    A = tuple(slice(0, -1) if v == ax else slice(None) for v in range(3)); C = tuple(slice(1, None) if v == ax else slice(None) for v in range(3)); m = ok[A] & ok[C]; d = phi[C] - phi[A]; s = np.rint(d - st[ax][A]).astype(np.int8); return A, C, m, -s, np.minimum(coh[A], coh[C]) ** 2 * np.maximum(1 - 2 * abs(d - st[ax][A] - s), .02)
idx = np.arange(np.prod(n), dtype=np.int32).reshape(n); bl = np.arange(n[0])[:, None, None] // PB * 1000000 + np.arange(n[1])[None, :, None] // PB * 1000 + np.arange(n[2])[None, None] // PB; R, Cc = [], []
for ax in range(3): A, C, m, s, w = pairs(ax); g = m & (s == 0) & (bl[A] == bl[C]) & (w > .1); R.append(idx[A][g]); Cc.append(idx[C][g])
NC = int(np.prod(n)); R, Cc = np.concatenate(R), np.concatenate(Cc); _, lab = connected_components(csr_matrix((np.ones(len(R), np.int8), (R, Cc)), (NC, NC)), False); lab = lab.reshape(n); lab[~ok] = -1; cnt = np.bincount(lab[ok]); big = cnt >= 24; nw = np.full(len(cnt), -1, np.int32); nw[big] = np.arange(big.sum()); lab = np.where(lab >= 0, nw[np.maximum(lab, 0)], -1); P = int(big.sum()); say(f"{P} patches, {(lab >= 0).sum() / ok.sum():.3f} of the cells"); del R, Cc, idx
key, wgt = [], []
for ax in range(3): A, C, m, s, w = pairs(ax); a, b = lab[A], lab[C]; g = m & (a >= 0) & (b >= 0) & (a != b) & (abs(s) <= 1); u, v, k, ww = a[g].astype("i8"), b[g].astype("i8"), s[g].astype("i8"), (w if evi is None else w * np.minimum(evi[A], evi[C]))[g]; f = u > v; u, v, k = np.where(f, v, u), np.where(f, u, v), np.where(f, -k, k); key.append((u * P + v) * 3 + k + 1); wgt.append(ww)
key, wgt = np.concatenate(key), np.concatenate(wgt); uq, inv = np.unique(key, return_inverse=True); ww = np.bincount(inv, wgt); k = uq % 3 - 1; u, v = uq // 3 // P, uq // 3 % P; del key, wgt, inv, st
bm = np.lexsort((-ww, v, u)); u, v, k, ww = u[bm], v[bm], k[bm], ww[bm]; one = np.r_[True, (u[1:] != u[:-1]) | (v[1:] != v[:-1])]; mst = minimum_spanning_tree(csr_matrix((1 / (ww[one] + 1e-3), (u[one], v[one])), (P, P))); kk = csr_matrix((k[one] + 2., (u[one], v[one])), (P, P)); nc, comp = connected_components(mst, False); c = np.zeros(P, np.int32); t = (mst + mst.T).tocsr()
for r in np.unique(comp, return_index=True)[1]:
    od, pr = breadth_first_order(t, r, False)
    if len(od) < 2: continue
    a, b = pr[od[1:]], od[1:]; fw = np.asarray(kk[a, b]).ravel(); bw = np.asarray(kk[b, a]).ravel()
    for x_, y_, s_ in zip(a, b, np.where(fw > 0, fw - 2, 2 - bw).astype(int)): c[y_] = c[x_] + s_
vt, vp, vk, vw = [], [], [], []
for t_ in range(N):
    if not keep[t_]: continue
    ph, bd, m, q = tile(t_); a, e = cut(q, ph.shape[0]); F = (ph * np.float32(sg[t_]) + np.float32(off[t_]))[e] - phi[a]; l = lab[a]; g = (l >= 0) & m[e]
    if not g.any(): continue
    r = np.rint(F[g]); w = win(ph.shape[0])[e][g] * np.maximum(1 - 2 * abs(F[g] - r), 0) * worth[t_] ** 2; b = int(r.min()); Kk = int(r.max()) - b + 1; q_, j = np.unique(l[g].astype("i8") * Kk + r.astype("i8") - b, return_inverse=True); w = np.bincount(j, w); g = w > 1; vp.append(q_[g] // Kk); vk.append(q_[g] % Kk + b); vw.append(w[g]); vt.append(np.full(g.sum(), t_))
vt, vp, vk, vw = (np.concatenate(q) for q in (vt, vp, vk, vw)); say(len(u), "links,", len(vt), "votes of tiles on patches"); np.savez(OUT[:-4] + "-votes.npz", vt=vt, vp=vp, vk=vk, vw=vw, worth=worth, sg=sg, off=off, keep=keep, pas=np.array([t[4] for t in T]))
x = c[vp] - vk; ct = np.zeros(N, np.int32)
for t_ in np.unique(vt): g = vt == t_; y, j = np.unique(x[g], return_inverse=True); ct[t_] = y[np.bincount(j, vw[g]).argmax()]
G = OUT[:-4]; Q = np.zeros(len(u) + len(vt) * (VOTE > 0), dtype=[("a", "i4"), ("b", "i4"), ("k", "i4"), ("w", "f4")]); L = len(u); Q["a"][:L], Q["b"][:L], Q["k"][:L], Q["w"][:L] = u, v, k, ww * np.where(k == 0, 1, LAM)
if VOTE > 0: Q["a"][L:], Q["b"][L:], Q["k"][L:], Q["w"][L:] = vt + P, vp, vk, VOTE * vw
with open(G + ".g", "wb") as f: f.write(b"uwv1 %d %d\n" % (P + N, len(Q))); f.write(np.r_[c, ct].astype("i4").tobytes()); f.write(Q.tobytes())
say(nc, "parts;", subprocess.run([os.path.abspath(UW), "solve", G + ".g", G + ".n"], capture_output=True, text=True).stdout.strip().splitlines()[-1]); a = np.fromfile(G + ".n", "i4"); c, ct = a[:P], a[P:]; os.remove(G + ".g"); os.remove(G + ".n")
if os.environ.get("KEEPG"): np.savez(G + "-graph.npz", Q=Q, L=L, c=a, P=P, lab=lab.astype(np.int32))   # the links as solved (the first L between patches, then tiles' votes), the numbers, each cell's patch: votemark.py
yes = np.bincount(vp, vw * (c[vp] == ct[vt] + vk), minlength=P); al = np.bincount(vp, vw, minlength=P); conf = np.where(al > 0, yes / np.maximum(al, 1e-9), 0); say(f"votes met {yes.sum() / al.sum():.4f}; patches with under half of theirs {(conf[al > 0] < .5).mean():.4f}")
main = np.bincount(comp, np.bincount(lab[lab >= 0], minlength=P)).argmax(); c = np.where(comp == main, c - np.median(c[comp == main]).astype(int), -32768); num = np.where(lab >= 0, c[np.maximum(lab, 0)], -32768).astype(np.int16)
np.savez(OUT, num=num, phi=np.rint(phi * 254).astype(np.int8), coh=(coh * 255).astype(np.uint8), conf=np.where(lab >= 0, conf[np.maximum(lab, 0)] * 255, 0).astype(np.uint8)); say("done")
