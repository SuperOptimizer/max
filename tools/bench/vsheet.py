"""vsheet.py BOX [--syn]: sheets as level sets of a winding field on an even 3D grid (2 voxels), no rays: docs/wsm.md, "Sheets without horizontal rays". A prototype on one box (tools/bench/p3/bandbox.py's folder, or vsyn.py's).
BOX/t: the tiles. BOX/box.txt: za zb ya yb xa xb, the centre line's y x at za and at zb. Writes BOX/v3.npz: sheet number of every cell (int16, -32768 none), the phase about its sheet (int8: turns x 254), coherence (u8)
UW: a uw binary that knows `solve`"""
import sys, os, time, subprocess, numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree, breadth_first_order
D = sys.argv[1]; UW = os.environ.get("UW", "tmp/uw-v.exe"); B = np.array(open(D + "/box.txt").read().split(), float); o = B[[0, 2, 4]].astype(int); n = (B[[1, 3, 5]].astype(int) - o) // 2; c0, c1 = B[6:8], B[8:10]; PB = int(os.environ.get("PB", 16)); H = 96; t0 = time.time(); TAU = 2 * np.pi
def say(*a): print(f"{time.time() - t0:6.1f}", *a, flush=True)
L = [l.split() for l in open(D + "/t/tiles.tsv") if l[0].isdigit()]; T = list({int(l[0]): (int(l[0]), np.array([int(v) for v in l[4:7]]) - o) for l in L if os.path.exists(f"{D}/t/t{int(l[0]):07d}.bin")}.values())
def tile(i): b = np.fromfile(f"{D}/t/t{i:07d}.bin", np.uint8); q = H ** 3; return b[:2 * q].view(np.int16).reshape(H, H, H).astype("f4") / 2048, b[2 * q:3 * q].reshape(H, H, H), b[3 * q:4 * q].reshape(H, H, H) > 0
wr = lambda d: d - np.rint(d)
LAM = float(os.environ.get("LAM", 1))   # what "the next sheet" weighs against "the same sheet": where numbers cannot agree, a small one lets them part between two sheets rather than across one
VOTE = float(os.environ.get("VOTE", 0))   # what a tile's count weighs, a cell of it against a cell of the borders between patches
UP = float(os.environ.get("UP", 0))   # two sheets with one number cost 1 + UP, a number left out 1 - UP: the net misses sheets more often than it makes them
if "--again" in sys.argv: Q = np.load(D + "/state.npz"); globals().update({q_: Q[q_] for q_ in Q.files}); np_ = int(np_)   # from the links on
else:
    # 1. a tile's phase put to 0 on its papyrus (the band), its mean direction, its outward vote weighted by how upright its sheets stand
    P = {}; G = {}; band0 = np.zeros(len(T)); vote = np.zeros(len(T)); lean = np.zeros(len(T))
    for k, (i, p) in enumerate(T):
        f, b, m = tile(i); w = b.astype("f4") * m; z = (w * np.exp(2j * np.pi * f)).sum(); band0[k] = np.angle(z) / TAU; f = f - band0[k]; P[k] = (f, m, b); s = slice(None, None, 4); g = np.stack([np.pad(wr(np.diff(f, axis=a)), [(0, 1) if c == a else (0, 0) for c in range(3)])[s, s, s] for a in range(3)]); g[:, ~m[s, s, s]] = 0; G[k] = g
        ctr = p + 96 + o; e = (ctr[0] - B[0]) / max(B[1] - B[0], 1); cy, cx = c0 + e * (c1 - c0); u = np.array([ctr[1] - cy, ctr[2] - cx]); u /= np.hypot(*u) + 1e-9; M = np.einsum("aijk,bijk->ab", g, g); ev, V = np.linalg.eigh(M); lean[k] = abs(V[0, 2]); d = g[1] * u[0] + g[2] * u[1]; vote[k] = d.sum() / (abs(g).sum() + 1e-9) * (1 - lean[k] ** 2)
        P[k] = (f, m, b, abs(z) / max(w.sum(), 1))
    say(len(T), "tiles; the band holds the phase, median", round(float(np.median([P[k][3] for k in P])), 3))
    # 2. signs: neighbours' directions where they overlap, and the votes
    E = []
    for a in range(len(T)):
        for b in range(a + 1, len(T)):
            lo, hi = np.maximum(T[a][1], T[b][1]) // 2, np.minimum(T[a][1], T[b][1]) // 2 + H
            if (hi - lo <= 8).any(): continue
            A, C = (P[k][0][tuple(slice(l - q // 2, h - q // 2) for l, h, q in zip(lo, hi, T[k][1]))][::2, ::2, ::2] for k in (a, b)); ma, mc = (P[k][1][tuple(slice(l - q // 2, h - q // 2) for l, h, q in zip(lo, hi, T[k][1]))][::2, ::2, ::2] for k in (a, b)); m = ma & mc
            if m.sum() < 300: continue
            s1 = np.exp(2j * np.pi * (A - C))[m].mean(); d1 = np.exp(2j * np.pi * (A + C))[m].mean(); s, d = abs(s1), abs(d1); E.append((a, b, 1 if s > d else -1, abs(s - d) * m.sum() ** .5, np.angle(s1 if s > d else d1) / TAU, max(s, d), m.sum(), s - d))   # (one sign: the difference of the phases stands still)
    E = np.array(E); sg = np.ones(len(T)); ei, ej = E[:, 0].astype(int), E[:, 1].astype(int); q = coo_matrix((1 / (E[:, 3] + 1e-6), (ei, ej)), (len(T),) * 2).tocsr(); mst = minimum_spanning_tree(q); nc, lab = connected_components(mst, False); S = {}; [S.__setitem__((a, b), s) for a, b, s in zip(ei, ej, E[:, 2])]; mst = mst + mst.T
    for c in range(nc):
        r = int(np.nonzero(lab == c)[0][0]); od, pr = breadth_first_order(mst, r, False)
        for v in od[1:]: u = pr[v]; sg[v] = sg[u] * S.get((u, v), S.get((v, u)))
        w = lab == c; sg[w] *= np.sign((sg * vote)[w].sum()) or 1
    W = csr_matrix((np.r_[E[:, 2] * E[:, 3]] * 1., (ei, ej)), (len(T),) * 2); W = W + W.T; vs = 2 * np.median(E[:, 3])
    for _ in range(50):
        h = W @ sg + vs * vote; bad = np.nonzero(h * sg < 0)[0]
        if not len(bad): break
        k = bad[np.argmax(abs(h[bad]))]; sg[k] *= -1
    say(f"{len(E)} neighbours; weight of links not met {E[E[:, 2] * sg[ei] * sg[ej] < 0, 3].sum() / E[:, 3].sum():.4f}; against the outward vote {(sg * vote < 0).mean():.3f} of the tiles; {nc} parts")
    # offsets: neighbours' phases brought together, each tile held to its band as firmly as its band holds it
    th = np.zeros(len(T), "c16") + 1; hold = np.array([P[k][3] for k in range(len(T))]) * np.median(E[:, 3]); good = E[:, 2] * sg[ei] * sg[ej] > 0; mv = np.exp(2j * np.pi * sg[ei] * E[:, 4]) * E[:, 3] * good; Wo = csr_matrix((np.r_[mv, mv.conj()], (np.r_[ej, ei], np.r_[ei, ej])), (len(T),) * 2); W1 = float(os.environ.get("HOLD", 1))
    r0 = abs(np.angle(th[ej] * th[ei].conj() * np.exp(-2j * np.pi * sg[ei] * E[:, 4])))[good] / TAU
    for _ in range(400): h = Wo @ th + W1 * hold; th = .5 * th + .5 * h / np.maximum(abs(h), 1e-9); th /= abs(th)
    r1 = abs(np.angle(th[ej] * th[ei].conj() * np.exp(-2j * np.pi * sg[ei] * E[:, 4])))[good] / TAU; off = np.angle(th) / TAU; say(f"offsets: neighbours apart by, median and 90 %: {np.median(r0):.3f} {np.percentile(r0, 90):.3f} -> {np.median(r1):.3f} {np.percentile(r1, 90):.3f} of a turn; moved from the band's by {np.median(abs(off)):.3f}, over .25 in {(abs(off) > .25).mean():.3f}")
    # a tile's worth: how well its phase stands still against its neighbours', shares of the overlap (the weights) taken in. One that agrees with nobody is a tile that saw nothing right
    ag = [[] for _ in T]; con = E[:, 7] * sg[ei] * sg[ej]; [(ag[a].append((q_, w_)), ag[b].append((q_, w_))) for a, b, q_, w_ in zip(ei, ej, con, E[:, 6])]; worth = np.array([np.average([v[0] for v in g_], weights=[v[1] for v in g_]) if g_ else 1. for g_ in ag]); WM = float(os.environ.get("WMIN", .4)) * np.median(worth); say("worth of the tiles, 1 5 10 50 90 %:", np.round(np.percentile(worth, [1, 5, 10, 50, 90]), 2), f"dropped {(worth < WM).mean():.3f}")
    # 3. the blend: phase as a circle's mean, the tiles' own steps as their mean
    SEAM = os.environ.get("SEAM", "0") == "1"; best = np.zeros(n if SEAM else 1, "f4"); one = np.zeros(n if SEAM else 1, "c8"); win0 = None; psi = np.zeros(n, "c8"); pap = np.zeros(n, bool); wt = np.zeros(n, "f4"); st = np.zeros((3, *n), "f4"); x = np.arange(H) + .5; w1 = np.minimum(np.minimum(x, H - x) / 19, 1).astype("f4"); win = w1[:, None, None] * w1[None, :, None] * w1[None, None] + 1e-3
    for k, (i, p) in enumerate(T):
        f, m, b, _ = P[k]; f = f * sg[k] + off[k]; q = p // 2; lo, hi = np.maximum(q, 0), np.minimum(q + H, n)
        if (hi <= lo).any(): continue
        a = tuple(slice(l, h) for l, h in zip(lo, hi)); c = tuple(slice(l - s, h - s) for l, h, s in zip(lo, hi, q)); w = win * m * (max(worth[k], .01) ** 2 if WM else 1); w = w if worth[k] >= WM else 0 * w; pap[a] |= m[c]; psi[a] += (w * np.exp(2j * np.pi * f))[c].astype("c8"); wt[a] += w[c]
        if SEAM:   # one tile a cell: the one it lies deepest in, among the tiles kept
            w_ = (win * m * (worth[k] >= WM))[c]; g_ = w_ > best[a]; best[a] = np.where(g_, w_, best[a]); e_ = np.exp(2j * np.pi * f)[c]; one[a] = np.where(g_, e_, one[a])
        for ax in range(3): st[ax][a] += (w * np.pad(wr(np.diff(f, axis=ax)), [(0, 1) if v == ax else (0, 0) for v in range(3)]))[c]
    ok = wt > (1e-3 if WM else .01) * (1 if not WM else np.median(worth) ** 2); coh = np.where(ok, abs(psi) / np.maximum(wt, 1e-6), 0).astype("f4"); phi = (np.angle(one if SEAM else psi) / TAU).astype("f4"); st /= np.maximum(wt, 1e-6); del psi, P; ok &= coh > .15; say(f"blend: {ok.mean():.3f} of the box, median coherence {np.median(coh[ok]):.3f}")
    # 4. cells: neighbours on one sheet's side (no wrap between them) or on the next. The step the tiles say settles which where the blend is vague
    def pairs(ax):
        A = tuple(slice(0, -1) if v == ax else slice(None) for v in range(3)); C = tuple(slice(1, None) if v == ax else slice(None) for v in range(3)); m = ok[A] & ok[C]; d = phi[C] - phi[A]; s = np.rint(d - st[ax][A]).astype(np.int8); w = np.minimum(coh[A], coh[C]) ** 2 * np.maximum(1 - 2 * abs(d - st[ax][A] - s), .02); return A, C, m, -s, w   # number(C) - number(A) = -s: S = number + phase rises by the tiles' step
    idx = np.arange(np.prod(n), dtype=np.int32).reshape(n); bl = np.arange(n[0])[:, None, None] // PB * 1000000 + np.arange(n[1])[None, :, None] // PB * 1000 + np.arange(n[2])[None, None] // PB; R, Cc = [], []
    for ax in range(3):
        A, C, m, s, w = pairs(ax); g = m & (s == 0) & (bl[A] == bl[C]) & (w > .1); R.append(idx[A][g]); Cc.append(idx[C][g])
    N = int(np.prod(n)); R, Cc = np.concatenate(R), np.concatenate(Cc); _, lab = connected_components(csr_matrix((np.ones(len(R), np.int8), (R, Cc)), (N, N)), False); lab = lab.reshape(n); lab[~ok] = -1; cnt = np.bincount(lab[ok]); big = cnt >= 24; new = np.full(len(cnt), -1, np.int32); new[big] = np.arange(big.sum()); lab = np.where(lab >= 0, new[np.maximum(lab, 0)], -1); np_ = int(big.sum()); say(f"{np_} patches, {(lab >= 0).sum() / ok.sum():.3f} of the cells")
    key = []; wgt = []
    for ax in range(3):
        A, C, m, s, w = pairs(ax); a, b = lab[A], lab[C]; g = m & (a >= 0) & (b >= 0) & (a != b) & (abs(s) <= 1); u, v, k, ww = a[g].astype("i8"), b[g].astype("i8"), s[g].astype("i8"), w[g]; f = u > v; u, v, k = np.where(f, v, u), np.where(f, u, v), np.where(f, -k, k); key.append((u * np_ + v) * 3 + k + 1); wgt.append(ww)
    key, wgt = np.concatenate(key), np.concatenate(wgt); uq, inv = np.unique(key, return_inverse=True); ww = np.bincount(inv, wgt); k = uq % 3 - 1; u, v = uq // 3 // np_, uq // 3 % np_; say(len(uq), "links")
    bm = np.lexsort((-ww, v, u)); u, v, k, ww = u[bm], v[bm], k[bm], ww[bm]; first = np.r_[True, (u[1:] != u[:-1]) | (v[1:] != v[:-1])]; q = csr_matrix((1 / (ww[first] + 1e-3), (u[first], v[first])), (np_, np_)); mst = minimum_spanning_tree(q).tocoo(); kk = csr_matrix((k[first] + 2., (u[first], v[first])), (np_, np_)); nc, comp = connected_components(mst, False); c = np.zeros(np_, np.int32); t = (mst + mst.T).tocsr(); K = kk.tolil() if False else kk
    for r in np.unique(comp, return_index=True)[1]:
        od, pr = breadth_first_order(t, r, False)
        if len(od) < 2: continue
        a, b = pr[od[1:]], od[1:]; fw = np.asarray(K[a, b]).ravel(); bw = np.asarray(K[b, a]).ravel(); step = np.where(fw > 0, fw - 2, 2 - bw).astype(int)
        for x_, y_, s_ in zip(a, b, step): c[y_] = c[x_] + s_
    # votes: a tile's own phase is one unbroken count over its whole cube. A node a tile (its unknown whole number), a link to every patch in it: number of the patch - the tile's = its count there; its weight the cells that say so
    vt, vp, vk, vw = [], [], [], []
    for t_, (i, p) in enumerate(T):
        if worth[t_] < WM: continue
        f, _, m = tile(i); q = p // 2; lo, hi = np.maximum(q, 0), np.minimum(q + H, n)
        if (hi <= lo).any(): continue
        a = tuple(slice(l, h) for l, h in zip(lo, hi)); e_ = tuple(slice(l - s_, h - s_) for l, h, s_ in zip(lo, hi, q)); z_ = band0[t_]; F_ = ((f - z_) * sg[t_] + off[t_])[e_] - phi[a]; l_ = lab[a]; g_ = (l_ >= 0) & m[e_]; r_ = np.rint(F_[g_]); w_ = (win[e_][g_] * np.maximum(1 - 2 * abs(F_[g_] - r_), 0) * worth[t_] ** 2).astype("f8"); b_ = int(r_.min()); K_ = int(r_.max()) - b_ + 1; q_, j_ = np.unique(l_[g_].astype("i8") * K_ + r_.astype("i8") - b_, return_inverse=True); w_ = np.bincount(j_, w_); g_ = w_ > 1; vp.append(q_[g_] // K_); vk.append(q_[g_] % K_ + b_); vw.append(w_[g_]); vt.append(np.full(g_.sum(), t_))
    vt, vp, vk, vw = (np.concatenate(q_) for q_ in (vt, vp, vk, vw)); say(len(vt), "votes of tiles on patches")
    np.savez(D + "/state.npz", vt=vt, vp=vp, vk=vk, vw=vw, lab=lab, phi=phi, coh=coh, pap=pap, u=u, v=v, k=k, ww=ww, np_=np_, comp=comp, c=c, ok=ok, off=off, sg=sg, lean=lean, vote=vote, worth=worth, og=np.array([p for _, p in T]), nc=nc); og = np.array([p for _, p in T])
with open(D + "/g.bin", "wb") as f:
    g_ = (k != 0) & (UP > 0); U_ = [np.r_[q_, r_] for q_, r_ in ((u, u[g_]), (v, v[g_]), (k, 2 * k[g_]), (ww * np.where(k == 0, 1, LAM), UP * LAM * ww[g_]))]; 
    c0_ = c; n0_ = np_
    if VOTE > 0:
        nt_ = int(vt.max()) + 1; x_ = c[vp] - vk; ct = np.zeros(nt_, np.int32)
        for t_ in np.unique(vt): g_ = vt == t_; y_, j_ = np.unique(x_[g_], return_inverse=True); ct[t_] = y_[np.bincount(j_, vw[g_]).argmax()]
        c0_ = np.r_[c, ct]; n0_ = np_ + nt_; U_ = [np.r_[q_, r_] for q_, r_ in zip(U_, (vt + np_, vp, vk, VOTE * vw))]
    f.write(b"uwv1 %d %d\n" % (n0_, len(U_[0]))); f.write(c0_.astype("i4").tobytes()); Q = np.zeros(len(U_[0]), dtype=[("a", "i4"), ("b", "i4"), ("k", "i4"), ("w", "f4")]); Q["a"], Q["b"], Q["k"], Q["w"] = U_; f.write(Q.tobytes())
say(nc, "parts;", subprocess.run([os.path.abspath(UW), "solve", D + "/g.bin", D + "/g.num"], capture_output=True, text=True).stdout.strip().splitlines()[-1]); c = np.fromfile(D + "/g.num", "i4")[:np_]; main = np.bincount(comp, np.bincount(lab[lab >= 0], minlength=np_)).argmax(); c = np.where(comp == main, c - np.median(c[comp == main]).astype(int), -32768)
num = np.where(lab >= 0, c[np.maximum(lab, 0)], -32768).astype(np.int16);
# 5. holes in the papyrus (tiles left out, patches without a number): the field about them carried in, coarse to fine, 0 in coh says so
S = np.where(num > -32768, num + phi, 0).astype("f4"); have = (num > -32768).astype("f4"); hole = pap & (have == 0)
if hole.any() and os.environ.get("FILL", "1") == "1":
    from scipy.ndimage import uniform_filter
    q2 = (slice(None, None, 2),) * 3; S2, h2, o2 = S[q2], have[q2], hole[q2]; F = np.zeros(S2.shape, "f4"); done = h2 > 0; F[done] = S2[done]; uf = lambda v_, q: uniform_filter(v_, q, mode="constant")
    for q in (3, 5, 9, 17, 33): w = uf(h2, q); v_ = uf(S2, q); g = o2 & ~done & (w > .12); F[g] = v_[g] / w[g]; done |= g
    for q in (9, 5, 3):   # settle: the mean of what lies about it
        for _ in range(8): w = uf(done.astype("f4"), q); v_ = uf(np.where(done, F, 0), q); g = o2 & done; F[g] = v_[g] / w[g]
    F = np.where(done, F, np.nan); i_ = np.nonzero(hole); j_ = [np.minimum(q_ / 2, F.shape[a_] - 1.001) for a_, q_ in enumerate(i_)]; l_ = [q_.astype(int) for q_ in j_]; vf = 0; vw = 0
    for e_ in np.ndindex(2, 2, 2): x_ = F[tuple(l_[a_] + e_[a_] for a_ in range(3))]; y_ = np.prod([np.where(e_[a_], j_[a_] - l_[a_], 1 - j_[a_] + l_[a_]) for a_ in range(3)], 0) * np.isfinite(x_); vf = vf + np.nan_to_num(x_) * y_; vw = vw + y_
    F = np.zeros(n, "f4"); done = np.zeros(n, bool); y_ = vw > .3; i_ = tuple(q_[y_] for q_ in i_); F[i_] = (vf[y_] / vw[y_]); done[i_] = True
    g = hole & done; num[g] = np.rint(F[g]).astype(np.int16); phi[g] = F[g] - np.rint(F[g]); coh[g] = 0; say(f"holes {hole.sum() / pap.sum():.3f} of the papyrus, filled {g.sum() / max(hole.sum(), 1):.3f} of them")
np.savez_compressed(D + "/v3.npz", num=num, phi=np.rint(phi * 254).astype(np.int8), coh=(coh * 255).astype(np.uint8)); np.savez(D + "/tiles.npz", o=og, sg=sg, off=off, lean=lean, vote=vote, worth=worth); say("cells numbered", round(float((num > -32768).sum() / ok.sum()), 3))
