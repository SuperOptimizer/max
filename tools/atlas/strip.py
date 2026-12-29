"""strip.py PREFIX DIR SCROLL SCAN UM [--core +n|-n (+n)] [--bar Z | --reserved [--above Z] | --judge A:B] [--late] [--hold A:B,A:B] [--holdbox FILE.json] [--blank FILE.u8] [--nolabels] [--leave A:B,A:B] [--grade 2] [--box 1536] [--chunk 64] [--seed 2026] [--pick N] [--part K/M]: a laid strip (tools/bench/p3/surfmap.py, mappack.py unpack) as work for ink.py (docs/labels.md): DIR/strip.json and DIR/plan.json; the places themselves are read from PREFIX when a piece's turn comes (class Strip).
PREFIX.xyz.f4 [h][w] z y x in cells of 2 voxels of the scan's level SCAN (a voxel's middle at its whole number: index = 2 cell - .5), a node every 8 voxels; .g.u8: 3 trusted, 2 likely, 1 bridged, 0 nothing; .grit.u8: 255 where nothing can be read (if there). UM: the level's voxel.
A piece: 92 nodes a side (736 pixels of 9.362 um: 9 windows of the 384-pixel nets), one every 80 nodes, so that neighbours share 96 pixels. Bridged ground gives the nets context; answers are kept on ground of grade GRADE or more off the grit, and only windows with such ground are read.
Pieces lie together in boxes of BOX voxels (their middles), so that turns that touch share the scan's pieces and a finished box is whole for training; the boxes come in an order drawn by SEED: at any time what is done lies spread over the whole scroll. A plan's chunk: up to CHUNK pieces of one box.
--core: which side of the strip faces the core, n = d_row x d_col in x y z (patch.py's normal); checked here against the scroll's middle (--known: not checked, for a small piece cut out of a strip that was). The mean on that side becomes the label's face. --hold: columns that must stay unknown in the labels (inked and published like the rest). --holdbox: boxes of the scan, [[z0, y0, x0, z1, y1, x1], ..] in voxels of the level, whose ground stays unknown in the labels in the same way (what nets are judged on: tools/forbid.py). --blank: [h][w] u8 of the strip's nodes, not 0 where labels stay unknown though the answers count (2 mm round a jump of the count); in a piece's grades: 4 added. --nolabels: read and kept, no volumes of labels at all (scrolls that nets are judged on). --bar: the first z no reading may touch (data/reserved.tsv): a piece that comes within 8 voxels of it, its carried-on rim and depth included, is dropped, and ink.py asks again before it fetches. --late: that is left to ink.py alone (it takes a fit of every piece, half an hour of 8 cores for 20,000). --leave: columns whose ground is not read, only shown to the nets as context (doubtful turns). --reserved: the strip lies in the part held back for the Grand Prize: its maps may be made and shown, but nobody trains on it: every box and piece is called SCROLL-RESERVED-.., no piece is meant for labels, and ink.py makes no volume of labels from such a strip whatever else it is told. --judge: of a whole strip (reserved part and all) only the ground at A <= z < B counts, right below the bar B; what lies round it is context, above the bar too. Its pieces are called SCROLL-JUDGE-.., its labels come out as BOX.HELDOUT-TOP.tar alone and are for judging nets, never for teaching. A prize papyrus with neither --bar nor --reserved is refused. --above Z: of a strip that holds the whole scroll only the pieces with counted ground at z >= Z (the lower part has been read below its bar already). --pick N: N pieces drawn by ground alone, one box, for a look. --part K/M: only every M-th box from the K-th"""
import json, os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy import ndimage as ndi
PRIZE = {"PHerc" + n for n in "0125 0191 0211 0257 0268 0358 0800 0813 0826 1203 1218 1447 1545".split()}   # the 13 of the Grand Prize
def held(J):
    """is this strip.json a reserved part's? One of a prize papyrus must say so or have a bar"""
    r = bool(J.get("reserved"))
    if J.get("judge"):   # (only ground right below the bar counts, all else is context: labels for judging, none for teaching)
        if r or J.get("bar"): raise SystemExit("--judge stands alone: neither --bar nor --reserved")
        return False
    if r == bool(J.get("bar")) and (r or J["scroll"] in PRIZE): raise SystemExit(J["scroll"] + ": a prize papyrus needs a bar (below it) or must be called reserved (never both)")
    return r
N, ST, Q = 92, 80, 4   # nodes of a piece, from one to the next, vertices (2 voxels) a node
class Strip:
    def __init__(s, d):
        J = s.J = json.load(open(d + "/strip.json")) if isinstance(d, str) else d; s.h, s.w = J["h"], J["w"]; s.X = None
        if J.get("pieces"): s.P = os.path.join(d, J["pieces"]); return   # (only the pieces of the boxes at hand: files ROW.npz from box())
        P = J["prefix"]; f = lambda e: np.memmap(f"{P}.{e}.u8", "u1", "r", shape=(s.h, s.w)) if os.path.exists(f"{P}.{e}.u8") else None; s.X = np.memmap(P + ".xyz.f4", "f4", "r", shape=(s.h, s.w, 3)); s.G = f("g"); s.T = f("grit"); s.B = np.memmap(J["blank"], "u1", "r", shape=(s.h, s.w)) if J.get("blank") else None
    def cut(s, r, c):
        """a piece's nodes as stored: places f4 [N, N, 3] in cells, grade, grit"""
        if s.X is None: z = np.load(f"{s.P}/{r * 1000000 + c}.npz"); return z["x"], z["g"], z["t"]
        q = np.s_[r:r + N, c:c + N]; g = s.only(s.left(np.array(s.G[q]), c), s.X[q]); g[(g >= s.J["grade"]) & (s.B[q] > 0 if s.B is not None else False)] |= 4; return np.array(s.X[q]), g, np.array(s.T[q]) if s.T is not None else np.zeros_like(g)
    def left(s, g, c):
        """grades [rows, columns from c on], the columns to leave made context (1)"""
        for p, q in s.J.get("leave", []): v = g[:, max(0, p - c):max(0, q - c)]; np.minimum(v, 1, out=v)
        return g
    def only(s, g, x):
        """with "judge": [A, B] in strip.json: ground outside A <= z < B made context (1)"""
        if s.J.get("judge"): z = np.nan_to_num(np.array(x[..., 0]), nan=-1.) * 2 - .5; np.minimum(g, 1, out=g, where=(z < s.J["judge"][0]) | (z >= s.J["judge"][1]))
        return g
    def good(s, g, t): return (g >= s.J["grade"]) & (t == 0)
    def __call__(s, f, i):
        """vertices of the piece at node row, column = divmod(i, 10^6): z y x in voxels every 2 voxels, nan where the strip has nothing (as patch.Store's)"""
        r, c = divmod(i, 1000000); x, g, t = s.cut(r, c); x = x * 2. - .5; k = np.isfinite(x[..., 0]) & (g > 0); k = s.whole(x, k, s.good(g, t)); k = ndi.binary_opening(k, np.ones((2, 2))); j = ndi.distance_transform_edt(~k, return_distances=False, return_indices=True); return s.fine(x[tuple(j)], k)
    def whole(s, x, k, g, far=24.):
        """nodes [N, N] of k that hang together in space: the two ends of an edge longer than FAR voxels (8 are right) go, for the strip jumps to another turn there; of the parts that leaves, the one with the most counted ground stays, and others only where they lie as near it in the scan as on the strip"""
        k = k.copy()
        for a in (0, 1):
            p, q = [np.s_[:-1], np.s_[1:]] if a == 0 else [np.s_[:, :-1], np.s_[:, 1:]]; d = np.linalg.norm(np.nan_to_num(x[q] - x[p], nan=1e9), axis=-1) > far; b = np.zeros_like(k); b[p] |= d & k[p] & k[q]; b[q] |= d & k[p] & k[q]; k &= ~b
        l, n = ndi.label(k)
        if n < 2: return k
        w = np.bincount(l.ravel(), (k & g).ravel() + 1e-3 * k.ravel(), n + 1); m = int(np.argmax(w[1:])) + 1; M = l == m; d, j = ndi.distance_transform_edt(~M, return_indices=True); e = np.linalg.norm(np.nan_to_num(x - x[tuple(j)], nan=1e9), axis=-1)
        for i in range(1, n + 1):
            if i != m: q = l == i; M |= q if np.median(e[q]) < 12 * np.median(d[q]) + 16 else False
        return M
    def fine(s, y, k):
        t = np.arange((N - 1) * Q + 1) / Q; c = np.meshgrid(t, t, indexing="ij"); v = np.stack([ndi.map_coordinates(y[..., j], c, order=1) for j in range(3)], -1); v[ndi.map_coordinates(k.astype(np.float32), c, order=1) < .999] = np.nan; return v.astype(np.float32)
    def pixels(s, i, H, W, px):
        """[H, W] of the piece's raster: ground whose answers count; and of it what labels may use (BLANK=0: the ground that --blank marked too; the readers agree there nearly as well, docs/labels.md)"""
        r, c = divmod(i, 1000000); P, *g = s.cut(r, c); m = (g[0] >= 4) & (os.environ.get("BLANK") != "0"); g = s.good(*g); y, x = np.meshgrid(np.arange(H) / px / Q, np.arange(W) / px / Q, indexing="ij"); f = lambda k: ndi.map_coordinates(k.astype(np.float32), [y, x], order=1, mode="nearest") > .999; a = f(g); l = g & ~m; l[:, [any(p <= c + j <= q for p, q in s.J["hold"]) for j in range(N)]] = False
        for b in s.J.get("holdbox", []): l &= ~((P * 2. - .5 >= b[:3]) & (P * 2. - .5 < b[3:])).all(-1)
        return a, f(l)
    def own(s, i):
        """the piece's own ground, in nodes from its corner: r0, r1, c0, c1 (half of what it shares with a neighbour goes to each)"""
        r, c = divmod(i, 1000000); a = (N - ST) // 2; f = lambda b, n: (0 if b == 0 else a, N if b == n - N else a + ST); return *f(r, s.h), *f(c, s.w)
def box(s, L, air=None):
    """the chunks L of one box as one file (bytes): the plan's lines, strip.json, and each piece's nodes: all that ink.py needs of the strip (tools/atlas/serve.py). air: the scroll's threshold between papyrus and air {SCROLL: T}, one for all machines"""
    import io
    I = [t["row"] for c in L for t in c["t"]]; X, G, T = zip(*[s.cut(*divmod(i, 1000000)) for i in I]); X = np.stack(X); q = np.where(np.isfinite(X), np.rint(np.nan_to_num(X) * 256), -(1 << 30)).astype("<i4"); q = np.diff(q, axis=2, prepend=np.zeros_like(q[:, :, :1])); f = io.BytesIO()
    J = {**s.J, "prefix": None, "blank": None, "pieces": "pieces", **({"air": air} if air else {})}; np.savez_compressed(f, x=q.reshape(-1).view("u1").reshape(-1, 4).T, g=np.stack(G), t=np.stack(T), rows=np.array(I), plan=np.frombuffer(json.dumps(L).encode(), "u1"), strip=np.frombuffer(json.dumps(J).encode(), "u1")); return f.getvalue()
def unbox(b, d):
    """box()'s file into d/pieces; returns the plan's lines and strip.json. SCAN: another copy of the same scan is read (PHerc0826's boxes name our q 8 one)"""
    import io
    z = np.load(io.BytesIO(b), allow_pickle=False); I = z["rows"]; q = np.cumsum(np.ascontiguousarray(z["x"].T).reshape(-1).view("<i4").reshape(len(I), N, N, 3), axis=2, dtype="i4"); X = np.where(q == -(1 << 30), np.nan, q / 256.).astype("f4"); os.makedirs(d + "/pieces", exist_ok=True)
    for i, x, g, t in zip(I, X, z["g"], z["t"]): f = f"{d}/pieces/{i}.npz"; np.savez(f + ".t.npz", x=x, g=g, t=t); os.replace(f + ".t.npz", f)
    P, J = json.loads(z["plan"].tobytes()), json.loads(z["strip"].tobytes()); u = os.environ.get("SCAN")
    if u:
        g = lambda v: v.rstrip("/").split("/volumes/")[1]; assert g(u) == g(J["scan"]), "SCAN names another scan"; J["scan"] = u
        for c in P:
            for t in c["t"]: t["scan"] = u
    return P, J
def reach(a):
    import patch
    J, i, um = a; return float(patch.Patch(Strip(J)(0, i), um).places()[:, 0].max())
def main():
    from concurrent.futures import ProcessPoolExecutor
    A = sys.argv; P, D, SC, SCAN, UM = A[1:6]; UM = float(UM); opt = lambda k, d: A[A.index(k) + 1] if k in A else d; h, w = map(int, open(P + ".txt").read().split()[:2]); hold, leave = ([[int(v) for v in q.split(":")] for q in opt(k, "").split(",") if q] for k in ("--hold", "--leave")); bar = float(opt("--bar", "nan")); core = opt("--core", "+n"); above = float(opt("--above", "nan")); B = int(opt("--box", "1536")); C = int(opt("--chunk", "64")); cm = (8 * UM * 1e-4) ** 2
    J = dict(prefix=os.path.abspath(P), h=h, w=w, grade=int(opt("--grade", "2")), hold=hold, bar=None if np.isnan(bar) else bar, core=core, scroll=SC, scan=SCAN, um=UM, **({"holdbox": json.load(open(opt("--holdbox", "")))} if "--holdbox" in A else {}), **({"leave": leave} if leave else {}), **({"reserved": True} if "--reserved" in A else {}), **({"judge": [int(v) for v in opt("--judge", "").split(":")]} if "--judge" in A else {}), **({"blank": os.path.abspath(opt("--blank", ""))} if "--blank" in A else {}), **({"nolabels": True} if "--nolabels" in A else {})); lab = not held(J)
    if above == above and lab: raise SystemExit("--above is for reserved parts")
    SC += "-JUDGE" if J.get("judge") else "" if lab else "-RESERVED"; os.makedirs(D, exist_ok=True); json.dump(J, open(D + "/strip.json", "w")); s = Strip(J); g = np.zeros((h, w), bool)
    for a in range(0, w, 8192): q = np.s_[:, a:a + 8192]; g[q] = (s.only(s.left(np.array(s.G[q]), a), s.X[q]) >= J["grade"]) & ((np.array(s.T[q]) == 0) if s.T is not None else True)
    step = lambda n: sorted({*range(0, n - N, ST), n - N}); I = np.pad(g, ((1, 0), (1, 0))).cumsum(0, dtype=np.int64).cumsum(1); T = []; X = np.array(s.X[::8, ::8]); mid = {}; dot = []
    for z in range(0, int(np.nanmax(X[..., 0])) + 1, 256): v = X[(X[..., 0] >= z) & (X[..., 0] < z + 256)]; mid[z // 256] = (v[:, 1:].min(0) + v[:, 1:].max(0)) / 2 if len(v) else None
    for r in step(h):
        for c in step(w):
            n = int(I[r + N, c + N] - I[r, c + N] - I[r + N, c] + I[r, c])
            if n < N * N / 50: continue
            if above == above and not (g[r:r + N:2, c:c + N:2] & (np.nan_to_num(np.array(s.X[r:r + N:2, c:c + N:2, 0]), nan=-1) * 2 >= above)).any(): continue
            v = np.array(s.X[r:r + N:7, c:c + N:7]); m = np.nanmedian(v[np.isfinite(v[..., 0])], 0); o = mid[int(m[0]) // 256]
            if np.isfinite(v).all() and o is not None: t = np.cross((v[-1] - v[0]).mean(0)[::-1], (v[:, -1] - v[:, 0]).mean(0)[::-1])[::-1]; dot.append(float(((o - m[1:]) * t[1:]).sum()) > 0)
            T.append(dict(id="%s-r%04d-c%06d" % (SC, r, c), scroll=J["scroll"], scan=SCAN, voxel_um=UM, file=0, row=r * 1000000 + c, z=int(m[0] * 2), a=round(n * cm, 4), why="", lab=lab and not J.get("nolabels"), box="z%05d-y%05d-x%05d" % tuple(int(q * 2) // B * B for q in m), top=float(np.nanmax(v[..., 0]) * 2)))
    f = np.mean(dot); print(f"{SC}: strip {h} x {w} nodes, {len(T)} pieces; n points to the scroll's middle on {f:.3f} of them, --core {core}")
    if "--known" not in A and ((f > .5) != (core == "+n") or .2 < f < .8): raise SystemExit("the side of the core does not fit")
    if J["bar"] and "--late" not in A:
        n = len(T); near = [t for t in T if t["top"] > bar - 2500]   # (not only the next ones: small bent ground is carried on far beyond its rim. Three times a piece's own size and more below the bar nothing is asked here; ink.py asks of every piece before it fetches)
        with ProcessPoolExecutor(int(opt("--jobs", "8"))) as e: top = dict(zip([t["id"] for t in near], e.map(reach, [(J, t["row"], UM) for t in near], chunksize=4)))
        T = [t for t in T if top.get(t["id"], 0) < bar - 8]; print(n - len(T), "pieces dropped at the bar", bar, "; highest place the others read", max([top[t["id"]] for t in T if t["id"] in top], default=0))
    E = {}
    for t in T: E.setdefault(t["box"], []).append(t)
    G = np.random.default_rng(int(opt("--seed", "2026"))); O = G.permutation(sorted(E)).tolist(); k, m = map(int, opt("--part", "0/1").split("/")); O = O[k::m]
    if "--pick" in A: q = [t for t in T if t["a"] > .25 * N * N * cm]; q = [q[i] for i in G.permutation(len(q))[:int(opt("--pick", "20"))]]; [t.update(box="pick") for t in q]; O, E = ["pick"], {"pick": q}
    L = []
    for b in O: v = sorted(E[b], key=lambda t: (t["row"] % 1000000, t["row"])); n = -(-len(v) // C); L += [dict(name=f"{SC}-{b}-{i:02d}", box=f"{SC}-{b}", t=[v[j] for j in q.tolist()]) for i, q in enumerate(np.array_split(np.arange(len(v)), n))]
    json.dump(L, open(D + "/plan.json", "w")); print(len(O), "boxes,", len(L), "chunks,", sum(len(c["t"]) for c in L), "pieces; ground of grade", J["grade"], "and more off the grit: %.0f cm2 in the strip" % (g.sum(dtype=np.int64) * cm))
if __name__ == "__main__": sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); main()
