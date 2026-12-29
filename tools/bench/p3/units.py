"""units.py J OUT K K ... | joins J OUT K K ... (OUT-joins.txt: pairs of large units, the least sure first): one number for each patch of all slabs, solved at once over few large units (docs/wsm.md, "The complete unwrap").
Several solves have seen each slab: alone (J/K.n) and in up to three blocks (J/B.num.npz, rollpieces.py). A unit is a bit of one sheet of a slab, hung together by links all of them meet, on which they differ by constants only, inside one cube of CUBE (256) cells: without the cubes a whole side of a slab was one unit where its solves happened to agree, and a sector that slips in the next slab had nothing to slip with (.076 asked for in vain on five slabs against .016). Between units everything counts: each link between two of them, and each patch shared by two slabs, asks for one difference of their offsets, with its weight; summed over their common border.
Least sum of weight x turns off, over whole offsets, one a unit (steps of one turn for any set of units, by the least cut, up and down, until none gains: the cost is convex, so that is the least there is). OUT.n (i4, all slabs' patches in turn), OUT-units.npz: unit of each patch, offset, votes between units.
Prints how much is asked for in vain before and after, and the margins of the heaviest units: the extra cost of moving one by a turn, up and down, all else as it is.
VOTES="FILE[:K0] .." (fibvotes.py's OUT-votes.npz, its first slab, here the first of all): the fibres' votes count too, LAM (1e5) times their log odds as weight.
TIES=FILE [TIEW=1]: so do the pairs of patches that offties.py found a sheet apart under one turn, each with TIEW times the weight of a clear link to the next sheet that every solve meets.
units.py test J "FILE[:K0] .." K K ...: is that any good? Votes of the even turns taken in at several LAM, judged on those of the odd turns, which no solve sees, and the other way round; KEEP: where the numbers go"""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); AV, sys.argv = sys.argv, sys.argv[:1]
import joinslabs as J
from scipy.sparse import csr_matrix, coo_matrix
from scipy.sparse.csgraph import connected_components, maximum_flow, breadth_first_order
say = J.say; CUBE = int(os.environ.get("CUBE", 256))
def solutions(D, k, n):
    r = []
    for j in (k, k - 1, k + 1):
        f = f"{D}/{j}.num.npz"
        if os.path.exists(f):
            z = np.load(f); s = z["slabs"].tolist()
            if k in s: i = s.index(k); r.append(z["num"][z["at"][i]:z["at"][i + 1]])
    if os.path.exists(f"{D}/{k}.n"): r.append(np.fromfile(f"{D}/{k}.n", "i4"))
    assert r and all(len(v) == n for v in r); return r
SHAREW = float(os.environ.get("SHAREW", 8))   # what two slabs share weighs so much more: at little weight a cut falls along the border of the slabs, both keeping their own count. This and the two below stood at 1 until 2026-12-27; on 13 slabs of PHerc0358 the count at 1 still slips along the cubes' faces
FACEW = float(os.environ.get("FACEW", 1))   # links along a sheet whose open face is seen to run on (facelinks.py) weigh so much more
AGREEW = float(os.environ.get("AGREEW", 8))   # links along or between sheets that every solve meets, but for the cubes one unit, weigh so much more: else a slip of the count is laid flat through sound papyrus along the cubes' faces, the shortest way, and not where the count was lost
ALONGW = float(os.environ.get("ALONGW", 8))   # of those, the links along one sheet (count the same, the middles within 2.5 cells of each other's sheet; the next sheet is 7 away) so much more again: a sheet that runs on is surer than the count of sheets across a crushed place
SHEETS = int(os.environ.get("SHEETS", 1))   # a unit is a bit of one sheet; 0: of all sheets in a cube that every solve links alike, as it was until 2026-12-27: where the solves of one slab all count a crushed place wrong, the count could then only be put right by a cut through every sheet along a cube's face (tests/units.py)
NEXTW = float(os.environ.get("NEXTW", 1))   # links to the next sheet that not every solve meets weigh so much more. At 1 such a link weighs an eighth (AGREEW) of one they all meet: what each solve lost by itself stays lost (the bend of PHerc0358, z 9,000: v3's links ask for six turns over seven sheets, the count gave three, one step of it by two turns the wrong way)
ONESIDE = float(os.environ.get("ONESIDE", 0))   # 0 .. 1: a link to the next sheet given fewer turns than it asks costs 1 + ONESIDE a turn, given more 1 - ONESIDE: v3 lays two pressed sheets into one far oftener than it sees a sheet that is not there. As a second bond FAR turns off, so that the least cut and uw solve stay as they are
FAR = 24
def along(D, k, e): z = np.load(f"{D}/{k}.geo.npz"); m = len(z["c"]); v = z["v"] / np.maximum(np.linalg.norm(z["v"], axis=1, keepdims=True), 1e-6); a, b = e["a"], e["b"]; g = (e["k"] == 0) & (a < m) & (b < m); g[g] = (z["faces"][a[g]] > 0) & (z["faces"][b[g]] > 0); d = z["c"][b[g]] - z["c"][a[g]]; h = np.maximum(abs((d * v[a[g]]).sum(1)), abs((d * v[b[g]]).sum(1))) < 2.5; g[g] = h; return g
SHIFT = float(os.environ.get("SHIFT", 0)); SPLIT = os.environ.get("SPLIT")   # a count solved before (all slabs of this run in turn): units part where it steps, too, the weights stay as they are; with the cubes shifted by SHIFT cells (128) its slips at the cubes' old faces can then move or close. The sum missed can only fall, since that count is one of those looked at
def before(D, k, n): at = sum(int(open(f"{D}/{j}.g", "rb").readline().split()[1]) for j in KS if j < k); return np.fromfile(SPLIT, "i4", n, offset=4 * at)
PURE = float(os.environ.get("PURE", 1))   # links of patches that hold more than one sheet weigh so much: a patch lies in a block of 16^3 cells, so the shadow of one sheet on a side is at most 256 cells; more is two sheets, a surface far larger than its shadows a fold. They are 1 to 2 % of the ground, and the shortest way round a link that the count breaks goes through one of them four to six times as often as chance
FITW = float(os.environ.get("FITW", 1))   # links that do not fit their own length: along a sheet, but .3 of the sheets' distance and more off it; to the next, but under .6 or over 1.5 distances away (unhop.py fit)
APART = int(os.environ.get("APART", 0))   # 1: a unit with a link to the next sheet inside it is no bit of one sheet: it is taken apart into its patches; 2: so is one that lies on itself, a patch of it .7 to 1.4 of the sheets' distance straight over another. One false link is enough to hang two sheets into one unit, and no weight can part them then (14 to 21 % of what the count breaks lay inside units)
LINKW = os.environ.get("LINKW")   # a folder of factors, K.npy, one a link: linkscan.py. Under 0: weighs so much without the sign, and hangs no unit together
def onitself(D, k, l):   # units that lie over themselves
    from scipy.spatial import cKDTree
    z = np.load(f"{D}/{k}.geo.npz"); C, v, f = z["c"].astype("f4"), z["v"].astype("f4"), z["faces"]; s = np.load(f"{D}/{k}.spc.npy")[:len(C)] / 8.; v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6); q = np.nonzero((f > 40) & (s > 2) & (s < 20))[0]; T = cKDTree(C[q]); bad = np.zeros(l.max() + 1, bool)
    for i in range(0, len(q), 200000):
        a = q[i:i + 200000]; _, j = T.query(C[a] + v[a] * s[a, None], 6, distance_upper_bound=6); ok = j < len(q); b = q[np.minimum(j, len(q) - 1)]; d = C[b] - C[a][:, None]; h = (d * v[a][:, None]).sum(2); lat = np.sqrt(np.maximum((d ** 2).sum(2) - h ** 2, 0)); ok &= (l[b] == l[a][:, None]) & (h > .7 * s[a, None]) & (h < 1.4 * s[a, None]) & (lat < 4) & ((v[b] * v[a][:, None]).sum(2) > .8); bad[l[a[ok.any(1)]]] = True
    return bad
def trust(D, k, e):   # -> weight of each link by the patches at its ends
    z = np.load(f"{D}/{k}.geo.npz"); m = len(z["c"]); a, b = e["a"], e["b"]; i = (a < m) & (b < m); w = np.ones(len(e)); v, f = z["v"], z["faces"]
    if PURE != 1: x = np.zeros(max(m, int(max(a.max(), b.max())) + 1), bool); x[:m] = (abs(v).max(1) > 262) | (f > 1.25 * abs(v).sum(1) + 20); w[x[a] | x[b]] = PURE
    if FITW != 1:
        s = np.load(f"{D}/{k}.spc.npy")[:m] / 8.; n = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6); i[i] = (f[a[i]] > 0) & (f[b[i]] > 0) & (s[a[i]] > 0) & (s[b[i]] > 0); d = z["c"][b[i]] - z["c"][a[i]]; h = (abs((d * n[a[i]]).sum(1)) / s[a[i]] + abs((d * n[b[i]]).sum(1)) / s[b[i]]) / 2; y = e["k"][i] == 0; w[np.nonzero(i)[0][np.where(y, h > .3, (h < .6) | (h > 1.5))]] *= FITW
    return w
def face(D, k, e): return np.zeros(len(e), bool) if FACEW == 1 else (np.load(f"{D}/{k}.face.npy") >= int(os.environ.get("FACE", 16))) & (e["k"] == 0)
def merge(A, B, m, w):   # votes o_B - o_A = m summed by pair and value, A < B
    f = A > B; A, B, m = np.where(f, B, A), np.where(f, A, B), np.where(f, -m, m); o = np.lexsort((m, B, A)); A, B, m, w = A[o], B[o], m[o], w[o]; c = np.r_[True, (A[1:] != A[:-1]) | (B[1:] != B[:-1]) | (m[1:] != m[:-1])]; i = np.nonzero(c)[0]; return A[i], B[i], m[i], np.add.reduceat(w, i)
def one(q):   # a slab's part of build(): offsets of its patches, unit of each, count, votes between its units, what it shares with the next slab
    D, k, last = q; n, _, e, s = J.graph(D, k); e["w"][face(D, k, e)] *= FACEW; S = solutions(D, k, n); r = S[0]; a, b = e["a"], e["b"]
    tr = trust(D, k, e) if PURE != 1 or FITW != 1 else None; whole = None if tr is None else tr >= 1
    if LINKW: x = np.load(f"{LINKW}/{k}.npy"); whole = x > 0 if tr is None else whole & (x > 0); tr = abs(x) if tr is None else tr * abs(x)
    if tr is not None: e["w"] *= tr
    g = r[b] - r[a] == e["k"]
    for v in S[1:]: x = v - r; g &= x[a] == x[b]
    e["w"][g] *= AGREEW
    if NEXTW != 1 or ONESIDE: t = J.net(e, s); t = np.sign(t) * (abs(t) == 1); e["w"][(t != 0) & ~g] *= NEXTW
    if ALONGW != 1 or SHEETS: h = g & along(D, k, e); e["w"][h] *= ALONGW; g = h if SHEETS else g
    if tr is not None: g &= whole   # and they hang no unit together
    if CUBE: x = np.zeros((n, 3), "f4"); q = np.load(f"{D}/{k}.geo.npz")["c"]; x[:len(q)] = q; q = ((x + SHIFT) // CUBE).astype("i8"); q = (q[:, 0] * 4096 + q[:, 1]) * 4096 + q[:, 2]; g &= q[a] == q[b]
    if SPLIT: x = before(D, k, n) - r; g &= x[a] == x[b]
    nc, l = connected_components(csr_matrix((np.ones(g.sum(), "i1"), (a[g], b[g])), (n, n)), False); apart = 0
    if APART: x = (abs(J.net(e, s)) == 1) & (l[a] == l[b]) & (True if tr is None else whole); bad = np.zeros(nc, bool); bad[l[a[x]]] = True; bad |= onitself(D, k, l) if APART > 1 else False; apart = bad[l].mean(); g &= ~bad[l[a]]; nc, l = connected_components(csr_matrix((np.ones(g.sum(), "i1"), (a[g], b[g])), (n, n)), False)
    c = l[a] != l[b]; q = [l[a][c].astype("i8"), l[b][c].astype("i8"), (e["k"] - (r[b] - r[a]))[c].astype("i4"), e["w"][c].astype("f8")]
    if ONESIDE: t = t[c]; f = t != 0; q = [np.r_[u, v] for u, v in zip(q, (q[0][f], q[1][f], q[2][f] + FAR * t[f].astype("i4"), ONESIDE * q[3][f]))]
    V = merge(*q); z = np.bincount(l); t = f"slab {k}: {len(S)} solves, {nc} units, the largest have {np.round(np.sort(z)[::-1][:6] / n, 3)} of the patches; links of weight between units {e['w'][c].sum() / e['w'].sum():.4f}" + (f"; taken apart {apart:.4f} of the patches" if APART else "")
    if last: return r, l, nc, V, t, None
    z = np.load(f"{D}/{k}.npz"); g = z["oc"] >= 8; return r, l, nc, V, t, tuple(z[i][g] for i in ("oa", "ob", "ok", "oc"))
def build(D, ks):   # NP slabs at once (6)
    import multiprocessing as mp; Q = [(D, k, k == ks[-1]) for k in ks]; ref, unit, V, O, at, nu = [], [], [], [], [0], 0
    with (mp.get_context("fork").Pool(min(len(ks), int(os.environ.get("NP", 6)))) if hasattr(os, "fork") else __import__("multiprocessing.pool").pool.ThreadPool(1)) as p:
        for r, l, nc, (a, b, m, w), t, o in p.imap(one, Q): say(t); V.append((a + nu, b + nu, m, w)); ref.append(r); unit.append(l + nu); at.append(at[-1] + len(r)); nu += nc; O.append(o)
    for i, (a, b, d, c) in enumerate(O[:-1]): V.append(merge(unit[i][a].astype("i8"), unit[i + 1][b].astype("i8"), (ref[i][a] + d - ref[i + 1][b]).astype("i4"), c.astype("f8") * SHAREW))
    return np.concatenate(ref), np.concatenate(unit), at, merge(*map(np.concatenate, zip(*V))), nu
def pack(f, **arrays):   # np.savez_compressed with little compression: some four times faster, a fifth larger
    import zipfile
    with zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for k, v in arrays.items():
            with z.open(k + ".npy", "w", force_zip64=True) as h: np.lib.format.write_array(h, np.asanyarray(v))
def cost(o, V): A, B, m, w = V; return (w * abs(o[B] - o[A] - m)).sum()
def cut(o, V, n, d, Q=None, stay=None, go=None):   # the best set of units to move by d: least cut; stay, go: one that must not, one that must
    A, B, m, w = V; r = o[B] - o[A] - m; c0 = abs(r); ca, cb = abs(r - d) - c0, abs(r + d) - c0   # only A moves, only B moves: ca + cb >= 0
    # E(x) = ca x_A (1 - x_B) + cb x_B (1 - x_A) = ca x_A - ca x_B + (ca + cb) x_B (1 - x_A): alone, and a price where B moves (source side) and A does not: an edge B -> A
    un = np.bincount(A, w * ca, n) - np.bincount(B, w * ca, n); pair = w * (ca + cb); Q = 2 ** 29 / max(np.abs(un).max(), pair.max(), 1.); q = lambda v: np.minimum(np.rint(v * Q), 2 ** 30).astype("i4"); p = pair > 0; s, t = n, n + 1; neg, pos = un < 0, un > 0; R = np.r_[np.full(neg.sum(), s), np.nonzero(pos)[0], B[p]]; Cc = np.r_[np.nonzero(neg)[0], np.full(pos.sum(), t), A[p]]; W = np.r_[-un[neg], un[pos], pair[p]]
    if go is not None: R = np.r_[R, s, stay]; Cc = np.r_[Cc, go, t]; W = np.r_[W, 2 ** 30 / Q, 2 ** 30 / Q]
    G = coo_matrix((q(W), (R, Cc)), (n + 2, n + 2)).tocsr(); G.sum_duplicates(); f = maximum_flow(G, s, t); res = G - f.flow; res.data = np.maximum(res.data, 0); res.eliminate_zeros(); od = breadth_first_order(res, s, directed=True, return_predecessors=False); x = np.zeros(n + 2, bool); x[od] = True; return x[:n]
def near(V, n, x, hops):   # the units within so many bonds of x
    A, B = V[:2]; x = x.copy()
    for _ in range(hops): a, b = x[A], x[B]; x[B[a & ~b]] = True; x[A[b & ~a]] = True
    return x
def local(o, V, n, d, ball):   # cut() with all but the units of ball held still
    e = ball[V[0]] | ball[V[1]]; A, B, m, w = (v[e] for v in V); k = np.nonzero(ball)[0]; N = len(k); at = np.full(n, N, "i8"); at[k] = np.arange(N); r = o[B] - o[A] - m; c0 = abs(r); ca, cb = w * (abs(r - d) - c0), w * (abs(r + d) - c0); A, B = at[A], at[B]; i = (A < N) & (B < N); a, b = (A < N) & ~i, (B < N) & ~i; ca, cb = np.where(b, 0, ca), np.where(a, 0, cb)
    un = np.bincount(A[i], ca[i], N) - np.bincount(B[i], ca[i], N) + np.bincount(A[a], ca[a], N) + np.bincount(B[b], cb[b], N); p = i & (ca + cb > 0); pair = (ca + cb)[p]; Q = 2 ** 29 / max(np.abs(un).max(), pair.max() if len(pair) else 1., 1.); neg, pos = un < 0, un > 0
    G = coo_matrix((np.minimum(np.rint(np.r_[-un[neg], un[pos], pair] * Q), 2 ** 30).astype("i4"), (np.r_[np.full(neg.sum(), N), np.nonzero(pos)[0], B[p]], np.r_[np.nonzero(neg)[0], np.full(pos.sum(), N + 1), A[p]])), (N + 2, N + 2)).tocsr(); G.sum_duplicates(); f = maximum_flow(G, N, N + 1); res = G - f.flow; res.data = np.maximum(res.data, 0); res.eliminate_zeros(); y = np.zeros(N + 2, bool); y[breadth_first_order(res, N, directed=True, return_predecessors=False)] = True; x = np.zeros(n, bool); x[k] = y[:N]; return x
def _cut(d): return np.packbits(cut(*SV, d))
UW = next((os.path.abspath(p) for p in (os.environ.get("UW", ""), "bin/uwk", "bin/uw") if p and os.path.exists(p)), None); TMP = None; WIDE = bool(UW) and b"--wide" in open(UW, "rb").read()   # a uw of before 27 Dec 2026, 08 UTC, knows no --wide: the same least sum, but more slowly, and it wants start()
def by_uw(V, n, o):   # the same least sum by max's `uw solve` (tools/uw/uwsheets.c): a unit with a bond that weighs as much as all its others together is joined to that neighbour first, over and over, which leaves a third to a fifth of the units and the least sum as it is; and a cut goes on from the flow of the last one
    import tempfile, subprocess
    A, B, m, w = V; E = np.empty(len(A), [("a", "i4"), ("b", "i4"), ("k", "i4"), ("w", "f4")]); E["a"], E["b"], E["k"], E["w"] = A, B, m, w * (1e6 / w.max())   # it takes no more than 1e6 a bond, and counts in 64ths
    with tempfile.TemporaryDirectory(dir=TMP) as d:
        with open(d + "/g", "wb") as f: f.write(b"uwv1 %d %d\n" % (n, len(A)) + o.astype("i4").tobytes() + E.tobytes())
        del E; r = subprocess.run([UW, "solve", d + "/g", d + "/n", "--wide", "1"], capture_output=True, text=True)
        if r.returncode: say("uw solve did not end well:", r.stderr[-300:]); return None
        x = np.fromfile(d + "/n", "i4").astype("i8")
    l = connected_components(csr_matrix((np.ones(len(A), "i1"), (A, B)), (n, n)), False)[1].astype("i8"); d = x - o; lo = d.min(); K = int(d.max() - lo + 1); u, c = np.unique(l * K + d - lo, return_counts=True); i = np.lexsort((-c, u // K)); v = u[i] // K; i = i[np.r_[True, v[1:] != v[:-1]]]; return x - (u[i] % K + lo)[l]   # units that hang together keep a number all may be moved by: the one that leaves most of them where they began
def solve(V, n, o, quiet=False):   # over all units, up and down side by side; then only round what has just moved, until nothing gains there; and over all again, until that gains nothing either
    global SV; import multiprocessing as mp
    c = cost(o, V); W = V[3].sum(); few = lambda x: x if 2 * x.sum() < n else ~x
    def tell(what, k): quiet or say(f"  {what}: {k} units, asked for in vain {c / W:.7f}")
    if UW and len(V[0]):
        x = by_uw(V, n, o); c2 = np.inf if x is None else cost(x, V)
        if c2 <= c:
            k = (x != o).sum(); o, c = x, c2; tell("uw solve", k)
            if not os.environ.get("CHECK"): return o   # CHECK=1: the cuts below look whether anything still gains
    def go(x, d):   # that set moved by d, and on by twice as much as long as it gains: the cost is convex along the way
        nonlocal o, c
        g = False; e = x[V[0]] != x[V[1]]; E = tuple(v[e] for v in V); k = 1; b = c - cost(o, E)
        while True:
            o2 = o + k * d * x; c2 = b + cost(o2, E)
            if c2 >= c - (0 if g else 1e-7 * W): break
            o, c, g = o2, c2, True; k *= 2
        return g
    for i in range(200):
        SV = (o, V, n); got = False; ch = np.zeros(n, bool)
        if n > 300000:
            with (mp.get_context("fork").Pool(2) if hasattr(os, "fork") else __import__("multiprocessing.pool").pool.ThreadPool(2)) as p: X = [np.unpackbits(v, count=n).astype(bool) for v in p.map(_cut, (1, -1), 1)]
        else: X = [cut(o, V, n, 1), None]
        for d, x in zip((1, -1), X):
            if x is None: x = cut(o, V, n, -1)
            if go(x, d): got = True; ch |= few(x); tell(f"step {i} by {d:+d}", few(x).sum())
            elif 0 < few(x).sum() < n // 10: ch |= few(x)   # its gain was lost to the other step taken first: looked at again below
        if not got: break
        while n > 300000 and 0 < ch.sum() < n // 3:   # round the last moves
            ball = near(V, n, ch, 6); new = np.zeros(n, bool)
            for d in (1, -1):
                x = local(o, V, n, d, ball)
                if go(x, d): new |= x
            tell(f"  near by, {ball.sum()} looked at", new.sum()); ch = new
    return o
def start(V, nu, sz):
    # start: slabs side by side by the commonest difference, then loose units by their neighbours: a tree over the heaviest bonds
    from scipy.sparse.csgraph import minimum_spanning_tree
    A, B, m, w = V; k = np.lexsort((-w, B, A)); f = np.r_[True, (A[k][1:] != A[k][:-1]) | (B[k][1:] != B[k][:-1])]; b = k[f]; T = minimum_spanning_tree(csr_matrix((1. / (1 + w[b]), (A[b], B[b])), (nu, nu))).tocoo(); key = A[b] * nu + B[b]; s = np.argsort(key); look = lambda p, q: m[b][s][np.searchsorted(key[s], np.minimum(p, q) * nu + np.maximum(p, q))] * np.where(p < q, 1, -1); nc, l = connected_components(T, False); G = csr_matrix((np.ones(len(T.row)), (T.row, T.col)), (nu, nu)); big = np.lexsort((-sz, l)); roots = big[np.r_[True, l[big][1:] != l[big][:-1]]]
    F = csr_matrix((np.ones(len(T.row) + len(roots)), (np.r_[T.row, np.full(len(roots), nu)], np.r_[T.col, roots])), (nu + 1, nu + 1)); od, pr = breadth_first_order(F, nu, directed=False); od = od[1:]; p = pr[od].astype("i8"); st = np.zeros(len(od), "i8"); g = p < nu; st[g] = look(p[g], od[g].astype("i8")); pos = np.empty(nu + 1, "i8"); pos[od] = np.arange(len(od)); pp = np.where(g, pos[p], -1); oo = np.zeros(nu + 1, "i8"); x, y = 0, int((~g).sum()); lv = []
    while x < len(od): oo[od[x:y]] = oo[p[x:y]] + st[x:y]; x, y = y, max(int(np.searchsorted(pp, y)), y + 1) if y < len(od) else y
    return oo[:nu]
def warm(o, ref, unit, at, ks, files, V):   # FROM="FILE.n:K0:K1 ..": start from numbers solved before, of slabs K0 .. K1 (in turn): each unit takes the commonest of its patches there, each file the one shift that meets most of its bonds with the files before it. The end is the same least sum, only sooner
    o = o.copy(); done = np.zeros(len(o), bool); A, B, bm, w = V
    for q in sorted(files.split(), key=lambda q: int(q.rsplit(":", 2)[1])):
        f, a, b = q.rsplit(":", 2); s = slice(at[ks.index(int(a))], at[ks.index(int(b)) + 1]); c = np.fromfile(f, "i4"); assert len(c) == s.stop - s.start, (f, len(c), s); d = c.astype("i8") - ref[s]; lo = d.min(); K = int(d.max() - lo + 1); u, m = np.unique(unit[s].astype("i8") * K + d - lo, return_counts=True); i = np.lexsort((-m, u // K)); v = u[i] // K; i = i[np.r_[True, v[1:] != v[:-1]]]; z, v, m = u[i] // K, u[i] % K + lo, m[i]; o[z] = v; new = np.zeros(len(o), bool); new[z] = True; fit = 1.
        if done.any():
            x, y = done[A] & new[B], new[A] & done[B]; r, j = np.unique(np.r_[bm[x] - o[B[x]] + o[A[x]], o[B[y]] - o[A[y]] - bm[y]], return_inverse=True); n = np.bincount(j, np.r_[w[x], w[y]]); o[z] += r[n.argmax()]; fit = n.max() / n.sum()
        done |= new; say(f"  {f}: {len(z)} units, {m.sum() / len(d):.5f} of the patches on their unit's own; one shift meets {fit:.3f} of the bonds with the slabs before")
    return o
def joins(V, n, o, sz, least=5000):   # pairs of large units with a border: the least extra cost of moving one side by a turn, all between them and beside them free
    A, B, m, w = V; Q = 2 ** 30 / w.max() / 8; big = sz >= least; c0 = cost(o, V); key = A.astype("i8") * n + B; g = big[A] & big[B]; u, i = np.unique(key[g], return_inverse=True); tot = np.bincount(i, w[g]); out = []
    for k, W in zip(u, tot):
        a, b = int(k // n), int(k % n); c = [cost(o + d * cut(o, V, n, d, Q, a, b), V) - c0 for d in (1, -1)]; out.append((min(c), a, b, (1, -1)[int(np.argmin(c))], W))
    return sorted(out)
def show(O, D, ks):   # units that share ground fused through the slabs; the list of the borders between those, the least sure first, and where each lies
    Z = np.load(O + "-units.npz"); A, B, m, w = (Z[k].astype(t) for k, t in zip("ABmw", ("i8", "i8", "i8", "f8"))); o, sz, at, unit = Z["off"].astype("i8"), Z["size"], Z["at"], Z["unit"]; n = len(o); sl = np.zeros(n, "i4"); [np.maximum.at(sl, np.unique(unit[at[i]:at[i + 1]]), i) for i in range(len(ks))]; r = o[B] - o[A] - m; g = (sl[A] != sl[B]) & (r == 0) & (w >= 2000); _, f = connected_components(csr_matrix((np.ones(g.sum(), "i1"), (A[g], B[g])), (n, n)), False); nf = f.max() + 1; fs = np.bincount(f, sz, nf); c = f[A] != f[B]; V = merge(f[A[c]].astype("i8"), f[B[c]].astype("i8"), r[c] * -1, w[c]); V = (V[0], V[1], V[2], V[3]); z = np.zeros(nf, "i8")   # offsets taken in: 0 everywhere now
    q = np.argsort(-fs)[:12]; say(f"{nf} fused units; the largest hold {np.round(fs[q] / fs.sum(), 4)} of the patches, over slabs {[(ks[sl[f == u].min()], ks[sl[f == u].max()]) for u in q[:8]]}"); L = joins(V, nf, z, fs, 20000); x = np.concatenate([(lambda v: np.concatenate([v, np.zeros((at[i + 1] - at[i] - len(v), 3), "f4")]))(np.load(f"{D}/{k}.geo.npz")["c"]) for i, k in enumerate(ks)]); fu = f[unit]; out = [f"{'extra cost':>10} {'share of border':>15}  move  unit A (patches) | unit B (patches) | votes for this, for others"]
    for c, a, b, d, W in L: i = ((V[0] == a) & (V[1] == b)) | ((V[0] == b) & (V[1] == a)); yes = V[3][i & (V[2] == 0)].sum(); out.append(f"{c:10.0f} {c / max(W, 1):15.3f}  {d:+d}  {a} ({fs[a]:.0f}) | {b} ({fs[b]:.0f}) | {yes:.0f}, {W - yes:.0f}")
    open(O + "-joins.txt", "w").write("\n".join(out) + "\n"); np.savez_compressed(O + "-fused.npz", fused=fu.astype("i4"), size=fs, list=np.array([(c, a, b, d, W) for c, a, b, d, W in L])); print("\n".join(out[:26]))
def votes(names, ks, at):   # files of votes, each with its first slab, as one
    Z = []
    for q in names.split():
        f, _, k = q.partition(":"); z = np.load(f); o = at[ks.index(int(k or ks[0]))]; Z.append(dict(a=z["a"] + o, b=z["b"] + o, b3=np.where(z["b3"] < 0, -1, z["b3"] + o), src=np.full(len(z["a"]), len(Z), "i1"), **{n: z[n] for n in ("m", "m3", "la", "s", "odds", "T", "ax", "u", "v")}))
    return {k: np.concatenate([z[k] for z in Z]) for k in Z[0]}
def fibres(z, ref, unit, keep=None):   # -> votes between units, weight = log odds of the best over the next
    a, b, m, w = z["a"], z["b"], z["m"], z["odds"].astype("f8"); g = w > 0; g &= True if keep is None else keep; a, b, m, w = a[g], b[g], m[g], w[g]; A, B = unit[a].astype("i8"), unit[b].astype("i8"); c = A != B; return A[c], B[c], (m - (ref[b] - ref[a]))[c].astype("i4"), w[c]
def judged(z, num, keep, H=200):   # numbers judged by the fibres of the places in keep, by lots of 1.5 cm x 1.5 cm on one turn: log odds of what the numbers say over the best of the rest, summed -> shares of the lots of 20 bundles and over that are confirmed (3 and over), against, silent
    r = []
    for i in range(z["src"].max() + 1):
        k = keep & (z["src"] == i); b3, m3, s = z["b3"][k], z["m3"][k], z["s"][k]; t = (b3 >= 0) & (s > -8); y = t & (num[b3] - num[z["a"][k]][:, None] == m3); ok = y.sum(1) == 1; j = y.argmax(1); L = np.zeros((len(ok), 3, 3)); L[:, 0, 1], L[:, 0, 2], L[:, 1, 2] = z["la"][k].T; L = L - L.transpose(0, 2, 1); L[~np.broadcast_to(t[:, None], L.shape)] = 99; q = L[np.arange(len(j)), j]; q[np.arange(len(j)), j] = 99; e = q.min(1); e = np.where(ok & (e < 90), e, np.where(ok, 0, -abs(z["odds"][k])))
        _, l, n = np.unique(z["u"][k].astype("i8") // H * 100000 + z["v"][k] // H, return_inverse=True, return_counts=True); S = np.bincount(l, e)[n >= 20]; r.append(f"{len(S)} lots: confirmed {np.mean(S >= 3):.4f}, against {np.mean(S <= -3):.4f}, silent {np.mean(abs(S) < 3):.4f}; mean odds of a bundle {e.mean():+.4f}, on none of the three {np.mean(~ok):.4f}")
    return " | ".join(r)
def test(D, f, ks):
    ref, unit, at, V, nu = build(D, ks); o0 = start(V, nu, np.bincount(unit, minlength=nu)); o0 = solve(V, nu, o0, True); z = votes(f, ks, at); assert z["b3"].max() < at[-1]; odd = np.floor(z["T"]).astype(int) % 2; num = lambda o: ref + o[unit]; every = np.ones(len(odd), bool)
    say("links alone, all turns:", judged(z, num(o0), every)); C0 = cost(o0, V) / V[3].sum()
    for nm, use in (("even turns vote, odd judge", odd == 0), ("odd vote, even judge", odd == 1)):
        say(nm + ": links alone", judged(z, num(o0), ~use)); o = o0
        for lam in map(float, os.environ.get("LAMS", "3e4 1e5 3e5 1e6 3e6").split()):
            A, B, m, w = fibres(z, ref, unit, use); W = merge(np.r_[V[0], A], np.r_[V[1], B], np.r_[V[2], m], np.r_[V[3], lam * w]); o = solve(W, nu, o.copy(), quiet=True); d = (o - o0)[unit]; d = d - np.median(d); say(f"  {lam:.0e}: {judged(z, num(o), ~use)}; links missed {cost(o, V) / V[3].sum():.5f} for {C0:.5f}; moved {np.mean(d != 0):.4f} of the patches")
            np.save(f"{os.environ.get('KEEP', '/tmp/ut')}-{'eo'[int(use is not None and nm[0] == 'o')]}-{lam:.0e}.npy", num(o).astype("i4"))
if __name__ == "__main__" and AV[1] == "joins": show(AV[3], AV[2], sorted(map(int, AV[4:]))); raise SystemExit
if __name__ == "__main__" and AV[1] == "test": test(AV[2], AV[3], sorted(map(int, AV[4:]))); raise SystemExit
if __name__ == "__main__":
    D, O = AV[1:3]; ks = KS = sorted(map(int, AV[3:])); ref, unit, at, V, nu = build(D, ks); n = len(ref); say(f"{nu} units, {len(V[0])} votes between them of weight {V[3].sum():.0f}"); sz = np.bincount(unit, minlength=nu)
    if "VOTES" in os.environ: A, B, m, w = fibres(votes(os.environ["VOTES"], ks, at), ref, unit); say(f"{len(A)} votes of fibres between units, odds {w.sum():.0f}"); LV = V; V = merge(np.r_[V[0], A], np.r_[V[1], B], np.r_[V[2], m], np.r_[V[3], float(os.environ.get("LAM", 1e5)) * w])
    if "TIES" in os.environ: z = np.load(os.environ["TIES"]); a, b = z["a"], z["b"]; A, B = unit[a].astype("i8"), unit[b].astype("i8"); g = A != B; A, B = A[g], B[g]; m = (z["m"].astype("i4") - (ref[b] - ref[a]))[g]; q = float(os.environ.get("TIEW", 1)) * AGREEW * float(z["w"]); say(f"{len(a)} pairs a sheet apart under one turn (offties.py), {1 - g.mean():.4f} inside one unit, weight {q:.0f} each, {q * g.sum() / V[3].sum():.4f} of all votes"); LV = V; V = merge(np.r_[V[0], A], np.r_[V[1], B], np.r_[V[2], m], np.r_[V[3], np.full(len(A), q)])
    TMP = os.path.dirname(O) or "."; A, B, m, w = V; bare = WIDE and not os.environ.get("FROM"); o = np.zeros(nu, "i8") if bare else start(V, nu, sz); bare or say(f"start: asked for in vain {cost(o, V) / w.sum():.5f}")
    if os.environ.get("FROM"): o = warm(o, ref, unit, at, ks, os.environ["FROM"], V); say(f"from numbers solved before: asked for in vain {cost(o, V) / w.sum():.5f}")
    o = solve(V, nu, o); say(f"weight missed {cost(o, V):.0f}"); ("VOTES" in os.environ or "TIES" in os.environ) and say(f"the links alone: asked for in vain {cost(o, LV) / LV[3].sum():.5f}"); c = ref + o[unit]; c.astype("i4").tofile(O + ".n"); pack(O + "-units.npz", unit=unit.astype("i4"), off=o.astype("i4"), size=sz, A=A.astype("i4"), B=B.astype("i4"), m=m, w=w.astype("f4"), at=np.array(at), slabs=np.array(ks)); r = o[B] - o[A] - m
    for u in np.argsort(-sz)[:12]: i, j = A == u, B == u; q = [(w[i] * (abs(r[i] - d) - abs(r[i]))).sum() + (w[j] * (abs(r[j] + d) - abs(r[j]))).sum() for d in (1, -1)]; say(f"  unit {u} ({sz[u]} patches, slab {ks[np.searchsorted(at, np.nonzero(unit == u)[0][0], side='right') - 1]}): bonds {w[i].sum() + w[j].sum():.0f}, in vain {(w[i] * abs(r[i])).sum() + (w[j] * abs(r[j])).sum():.0f}, a turn up costs {q[0]:+.0f}, down {q[1]:+.0f}")
