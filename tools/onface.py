"""onface.py IN OUT SCAN CENTRE [WORK]: a whole laid strip on to its written face (docs/fibre.md, 15): every node equally deep behind it, small holes closed where one sheet runs on, nothing left worse than geocheck found it. Runs on a rented machine; IN is only read.
IN      a laid strip's files: IN.txt (H W ..), IN.xyz.f4 (cells of 2 voxels), IN.g.u8, IN.ct.u8; IN.rim.u8 (over 0: the turn's number steps by one here: no pull across it), IN.imp.u8 (over 0: impossible before), IN.kind.u8 (2 to 4: no patch of the reading lay here), IN.air.u8 (1: the surface passes where the scan holds nothing), IN.pre.u8 or GRADES (the grades as they were before geocheck marked them: it is asked again after the first round, and what it still calls impossible is laid anew from its rims where the hole is small), IN.thick.f4 or THICK (geocheck's thickness of the sheets: saves reading the scan once more for each stretch), where they are there
OUT     a folder: s.xyz.f4, s.g.u8 (0 where the node went, 1 where geocheck calls it impossible now, 2 at most where one was put), s.moved.u8 (1/16 voxel from IN, 254: further, 255: a new node), s.state.u8 (0 as it was, 1 moved, 2 laid anew in a small hole, 4 laid anew where an island lay on a neighbour's sheet), s.ct.u8 (the scan on the surface, five depths' mean), s.txt, s.rim.u8; s.air.u8, s.air.json (airdown.py), s.imp.u8 (geocheck's kinds after), geo-table.json, marks.json, pictures/ (three places by lot, before and after), rays.npz, figures.json, log.txt
SCAN    the scan's level 0 (an address; its pieces are fetched stretch by stretch and dropped again); CENTRE: the scroll's middle, z y x a line
Needs beside it face.py, airdown.py (bench/contest), bench/fib/tight.py, uw/geocheck (geocheck, scan.so built), atlas/ct.py; MEND: src/mend.c's program. THREADS (24), JOBS (12), DEEP (1.8: how deep under the face, voxels), STRETCH (20480), RIM (3072), SCANDIR (a folder for the scan that others share: nothing is taken out of it; else the pieces lie in WORK and go after each stretch), GB (16: the scan's unpacked pieces kept), ROOM (60: under so many GB free no stretch's scan is fetched ahead), LINKS (2) and NET (24): so many programs of the machine fetch at once, with so many connections each, NAME, UM, PUBLIC (the strip as it was public before, on rows and columns of its own: a third picture).
SECOND (the strip as it was before the first run; IN is what that run made): a second pass that moves nothing but the small places still graded low and up to 6 nodes round them. All of them go on trial, whatever geocheck called them, but none on the scan's case or where the turn's number steps in it or on its rim; s.moved and s.state are told from SECOND. LIKE: a folder of geocheck's words on the strip before (scan.json, thick.json, slant.json, case.json): the finished strip is judged by the same bounds.
HELP: a second program on the same strip, on the same machine, with the same arguments: it computes stretches too, and the first puts all into the whole. It may come and go at any time.
Goes on where it stopped: WORK/kNNN.done."""
import contextlib, sys, os, json, time, resource, shutil, subprocess, threading, numpy as np
H_ = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H_, H_ + "/bench/fib", H_ + "/atlas"]
E = os.environ; TH, JOBS, DEEP, ST, RIM = E.get("THREADS", "24"), E.get("JOBS", "12"), E.get("DEEP", "1.8"), int(E.get("STRETCH", 20480)), int(E.get("RIM", 3072)); MEND = E.get("MEND", H_ + "/mend"); GEO = E.get("GEO", H_ + "/uw/geocheck"); PY = sys.executable; T0 = time.time()
I, O, U, CEN = sys.argv[1:5]; W = sys.argv[5] if len(sys.argv) > 5 else O + "/work"; os.makedirs(W, exist_ok=True); os.makedirs(O, exist_ok=True); h, w = (int(v) for v in open(I + ".txt").read().split()[:2]); LOG = open(O + "/log.txt", "a"); NOTE = 1024 | 8192 | 1 << 14
def say(*a): t = "%5.0f s  " % (time.time() - T0) + " ".join(str(v) for v in a); print(t, flush=True); print(t, file=LOG, flush=True)
def run(*c, **e):
    for t in range(4):
        p = subprocess.run([str(v) for v in c], env={**E, "JOBS": JOBS, "OMP_NUM_THREADS": "1", **{k: str(v) for k, v in e.items()}}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if p.returncode != -9 or t == 3: break
        say("killed, most likely for want of memory; once more in a while:", *c[:3]); time.sleep(90)
    p.returncode and (say(p.stdout[-3000:]), sys.exit(f"onface: failed ({p.returncode}): " + " ".join(str(v) for v in c))); return p.stdout.strip()
def mm(p, t="u1", c=(), m="r"): return np.memmap(p, t, m, shape=(h, w, *c))
def there(p): return os.path.exists(p)
def link(a, b): os.path.lexists(b) and os.remove(b); os.symlink(os.path.abspath(a), b)   # (a run that was stopped may have left one)
X = mm(I + ".xyz.f4", "f4", (3,)); L = {e: mm(f"{I}.{e}.u8") for e in ("g", "ct", "rim", "imp", "kind", "air") if there(f"{I}.{e}.u8")}; CASE = 20; SEC = E.get("SECOND"); PRE = E.get("GRADES") or I + ".pre.u8"
if there(PRE) and "imp" in L:   # a grade comes back only where geocheck's mark took it: what was graded down for another reason stays down
    if not there(W + "/g.u8"): G_ = mm(f"{W}/g.{os.getpid()}", "u1", (), "w+"); G_[:] = np.where((mm(PRE) > L["g"]) & (L["imp"][:] > 0) & (L["imp"][:] != CASE), mm(PRE), L["g"]); G_.flush(); del G_; os.rename(f"{W}/g.{os.getpid()}", W + "/g.u8")
    L["g"] = mm(W + "/g.u8")
K = list(range(0, w, ST)); K = K[:-1] if len(K) > 1 and w - K[-1] < ST // 4 else K; ends = lambda i: (K[i], K[i + 1] if i + 1 < len(K) else w); CT = E.get("SCANDIR") or W + "/scan"
def gaps(q, ax, N=16):   # where the surface would run across the gaps of up to N places in a grid of places, along one axis
    q = np.moveaxis(q, ax, 0); n = len(q); k = np.arange(n)[:, None]; ok = np.isfinite(q[..., 0]); u = np.maximum.accumulate(np.where(ok, k, -1), 0); v = np.minimum.accumulate(np.where(ok, k, 1 << 20)[::-1], 0)[::-1]
    y, x = np.nonzero(~ok & (u >= 0) & (v < n) & (v - u <= N + 1)); u, v = u[y, x], v[y, x]; t = ((y - u) / np.maximum(v - u, 1)).astype("f4")[:, None]; return q[u, x] * (1 - t) + q[v, x] * t
def wanted(i):   # the scan's pieces within 64 voxels of a stretch (its nodes move, and look again from where they are), and of where its small holes and marked places would be closed: a patch's middle lies far from every node there is, and without its piece of the scan it would be put on nothing
    import ct
    a, b = ends(i); m = ct.meta(U, CT)[1]; S = []; lo, hi = max(a - RIM, 0), min(b + RIM, w); M = int(E.get("ASIDE", 64))
    for c in range(lo, hi, 1024):
        s = np.s_[::4, max(c - 128, lo):min(c + 1152, hi):4]; p = np.asarray(X[s]); bad = np.zeros(p.shape[:2], bool)
        for e, f in (("imp", lambda v: v > 0), ("kind", lambda v: (v >= 2) & (v <= 4)), ("air", lambda v: v == 1)): bad |= f(np.asarray(L[e][s])) if e in L else False
        p = np.concatenate([p.reshape(-1, 3), *(gaps(q, ax) for q in (p, np.where(bad[..., None], np.nan, p)) for ax in (0, 1))]); p = p[np.isfinite(p[:, 0])] * 2 - .5
        T = np.stack([np.floor((p + d) / m).astype("i8") for d in (-M, 0, M)], 1); _, j = np.unique((T[:, 0] @ np.array([1 << 40, 1 << 20, 1])) * 4096 + (T[:, 1] - T[:, 0]) @ np.array([1024, 256, 64]) + (T[:, 2] - T[:, 1]) @ np.array([16, 4, 1]), return_index=True); T = T[j]   # places that ask for the same pieces, once
        S += [T[:, x, 0] << 40 | T[:, y, 1] << 20 | T[:, z, 2] for x in range(3) for y in range(3) for z in range(3)]
    return set(np.unique(np.concatenate(S)).tolist()) if S else set()
PID = str(os.getpid()); note = lambda i, e: f"{W}/k{i:03d}.{e}"; through = lambda i: there(note(i, "done")) or there(note(i, "ready"))
def locked():   # one program at a time, among all that work on this strip
    import fcntl; f = open(W + "/lock", "w"); fcntl.flock(f, fcntl.LOCK_EX); return f
def alive(f):   # does the program still run that took this?
    try: return O in open(f"/proc/{int(open(f).read())}/cmdline").read().split("\0")
    except (OSError, ValueError): return False
def take(i, e):   # a stretch to fetch or to compute, for this program alone; what a program held that is no more is free again
    f = note(i, e); t = f"{f}.{PID}"; open(t, "w").write(PID)
    try:
        for _ in range(2):
            try: os.link(t, f); return True
            except FileExistsError: pass
            if alive(f): return False
            with locked(): alive(f) or there(f) and os.remove(f)
        return False
    finally: os.remove(t)
LINKS, NET = int(E.get("LINKS", 2)), int(E.get("NET", 24))
class Line:   # a place on the line: LINKS programs of this machine fetch at once, NET connections each
    def __enter__(s):
        import fcntl
        while True:
            for i in range(LINKS):
                s.f = open(f"/tmp/onface.line{i}", "w")
                try: fcntl.flock(s.f, fcntl.LOCK_EX | fcntl.LOCK_NB); return
                except OSError: s.f.close()
            time.sleep(2)
    def __exit__(s, *_): s.f.close()
def fetch(i):
    import ct
    k = np.array(sorted(wanted(i)), "i8"); np.save(note(i, f"want.{PID}.npy"), k); os.rename(note(i, f"want.{PID}.npy"), note(i, "want.npy")); locked().close()   # (whoever drops pieces has either seen this list or is through with it)
    q = np.stack([k >> 40, k >> 20 & 1048575, k & 1048575], 1); g = 0
    for j in range(0, len(q), 6000):
        with Line(): g += ct.get(U, CT, q[j:j + 6000], NET)[1]
    open(note(i, "here"), "w").close(); say(f"stretch {i}: {len(q)} pieces of the scan wanted, {g} fetched")
ROOM = float(E.get("ROOM", 60)) * 1e9
def fetcher(box):   # the scan of one stretch ahead of the work
    try:
        while True:
            left = [i for i in range(len(K)) if not through(i) and not there(note(i, "here"))]
            if not left: return
            if any(there(note(i, "here")) and not through(i) and not alive(note(i, "run")) for i in range(len(K))): time.sleep(2); continue
            if shutil.disk_usage(W).free - 30e9 * sum(alive(note(i, "get")) and not there(note(i, "here")) for i in left) < ROOM and any(alive(note(i, "run")) and not through(i) for i in range(len(K))): time.sleep(5); continue   # (a stretch may hold 30 GB of the scan: none ahead on a disk that is nearly full, as long as another is computed and will give its own back)
            i = next((i for i in left if take(i, "get")), None)
            if i is None: time.sleep(2)
            else: fetch(i)
    except BaseException as e: box["error"] = e
def drop(i):   # the scan's pieces that no stretch still to be computed has asked for
    if there(note(i, "want.npy")) and "SCANDIR" not in E:
        with locked():
            old = set(np.load(note(i, "want.npy")).tolist())
            for j in range(len(K)):
                if j != i and not through(j) and there(note(j, "want.npy")): old -= set(np.load(note(j, "want.npy")).tolist())
            for k in old:
                try: os.remove(f"{CT}/c/{k >> 40}/{k >> 20 & 1048575}/{k & 1048575}")
                except FileNotFoundError: pass
    [os.remove(note(i, e)) for e in ("want.npy", "here", "get", "run") if there(note(i, e))]
def cut(i, D):   # the stretch with its rims
    a, b = ends(i); s = np.s_[:, max(a - RIM, 0):min(b + RIM, w)]; os.makedirs(D, exist_ok=True); x = np.ascontiguousarray(X[s]); x.tofile(D + "/q.xyz.f4"); n = x.shape[1]; g = np.ascontiguousarray(L["g"][s]); g.tofile(D + "/q.g.u8")
    c = np.where(np.asarray(L["rim"][s]) > 0, 3, 0).astype("u1") if "rim" in L else np.zeros_like(g)
    c.tofile(D + "/cut.u8"); np.ascontiguousarray(L["rim"][s] if "rim" in L else c).tofile(D + "/1.rim.u8"); [(open(f"{D}/{k}.txt", "w").write(f"{h} {n} 0 0 4.0\n"), shutil.copy(CEN, f"{D}/{k}.centre.txt")) for k in ("q", "f", "g", "1", "s", "i", "p", "2", "3", "4")]; return n, s
GB = E.get("GB", "16"); FACE = dict(MEND_SENSE=-1, MEND_GB=GB, MEND_P2=8, MEND_P1=.3, MEND_SOFT=1.5)
def rays(D, k, n): run(MEND, "tight", f"{D}/{k}", CT, f"{D}/{k}.f4", TH, 12, 1, MEND_SENSE=-1, MEND_GB=GB); import tight; t = tight.load(f"{D}/{k}.f4"); os.remove(f"{D}/{k}.f4"); return t
def greys(D, t):   # the scan's air (its peak on the rays) and papyrus (the middle of trusted ground): from where on papyrus is papyrus, and what is air on a ray
    from scipy import ndimage as ndi
    if not there(W + "/grey.json"):
        c, g = np.asarray(L["ct"][::5, ::5]), np.asarray(L["g"][::5, ::5]); p = float(np.median(c[g == 3])); q = ndi.gaussian_filter1d(np.bincount(np.clip(t[:, 5:], 0, 255).astype("u1").ravel(), minlength=256).astype(float) * (np.arange(256) > 2), 1.5); top = [i for i in range(8, int(.75 * p)) if q[i] >= q[i - 3:i + 4].max() and q[i] > 0]; a = max(top, key=lambda i: q[i])
        json.dump(dict(air=a, papyrus=p, mark=a + .66 * (p - a), low=a + .286 * (p - a)), open(W + "/grey.json", "w")); say("greys", open(W + "/grey.json").read())
    return json.load(open(W + "/grey.json"))
def faces(t, low, D):
    import tight; from concurrent.futures import ProcessPoolExecutor; tight.LOW = low
    with ProcessPoolExecutor(int(JOBS)) as e: return np.concatenate(list(e.map(tight.face, np.array_split(t[:, 5:], 64))))
def near(f): f = f[np.isfinite(f)]; m = np.median(f); return [round(float(v), 3) for v in (m, (abs(f - m) <= 1).mean(), (abs(f - m) <= 2).mean(), (abs(f - m) <= 4).mean())]
MANY = float(E.get("MANY", ".1")); GEOS = dict(NT=TH, NET=NET, GEOTIDY=1)
def geocheck(D, k, n, s):   # what no papyrus does, on the stretch: bits a node
    G = f"{D}/geo"; os.makedirs(G, exist_ok=True); x = np.fromfile(f"{D}/{k}.xyz.f4", "f4").reshape(h, n, 3); m = np.isfinite(x[..., 0]); np.where(m[..., None], np.rint(x * 32 - 8), 0).astype("<i4").tofile(G + "/xyz.i4"); g = np.fromfile(f"{D}/{k}.g.u8", "u1").reshape(h, n); g[~m] = 0; g[g == 5] = 1; g.tofile(G + "/g.u8"); np.ascontiguousarray(L["ct"][s]).tofile(G + "/ct.u8"); open(G + "/dim.txt", "w").write(f"{h} {n} 0\n")
    c = np.loadtxt(CEN, comments="#", ndmin=2); c = c[np.argsort(c[:, 0])]; z = np.arange(int(np.nanmax(x[..., 0]) * 2) + 400); np.stack([np.interp(z, c[:, 0], c[:, j]) for j in (1, 2)], 1).astype("<f4").tofile(G + "/core.f4"); json.dump(dict(scan=U, um=UM), open(G + "/strip.json", "w")); shutil.copy(CEN, G + "/centre-line-z-y-x.txt")
    t = E.get("THICK") or I + ".thick.f4"   # the sheets' thickness geocheck measured on the strip before: with it the stretch is judged by its shape alone (what cannot be by the scan's word is looked for once, on the finished strip)
    if there(t) and s[1].start % 64 == 0: H, V = -(-h // 64), -(-w // 64); np.ascontiguousarray(np.fromfile(t, "<f4").reshape(H, V, 2)[:, s[1].start // 64:-(-s[1].stop // 64)]).tofile(G + "/thick.f4"); C = ("geo",)
    else: C = ("scan", "thick", "geo")
    for c in C: run(PY, GEO + "/geocheck.py", c, G, **GEOS)
    F = np.fromfile(G + "/imp.u32", "<u4").reshape(h, n) & ~np.uint32(NOTE); shutil.rmtree(G); return F
def small():   # holes of 4 to 900 nodes in ground that is known over .93 of 41 x 41 nodes, as a share of it, before (IN's grades with geocheck's marks) and after
    from scipy import ndimage as ndi; o = []
    for v in (mm(I + ".g.u8"), mm(O + "/s.g.u8")):
        n = np.zeros(2)
        for a in range(0, w, 8192): lo, hi = max(a - 200, 0), min(a + 8392, w); g = np.asarray(v[:, lo:hi]); L, _ = ndi.label(g < 2); z = np.bincount(L.ravel()); z[0] = 0; H = ((z >= 4) & (z <= 900))[L]; K = ndi.uniform_filter(((g > 1) | H).astype("f4"), 41) > .93; q = np.s_[:, a - lo:min(a + 8192, w) - lo]; n += [(H & K)[q].sum(), (((g > 1) | H) & K)[q].sum()]
        o.append(float(n[0] / max(n[1], 1)))
    return o
def whole():   # the finished strip looked through once more in one piece: its marks and table go on with it; what it finds is called bridged
    G = W + "/geo"; os.makedirs(G, exist_ok=True); Y, g = mm(O + "/s.xyz.f4", "f4", (3,)), mm(O + "/s.g.u8", "u1", (), "r+"); Z = np.memmap(G + "/xyz.i4", "<i4", "w+", shape=(h, w, 3)); top = 0
    for r in range(0, h, 64): x = np.asarray(Y[r:r + 64]); m = np.isfinite(x[..., 0]); Z[r:r + 64] = np.where(m[..., None], np.rint(x * 32 - 8), 0); top = max(top, float(np.nanmax(x[..., 0])) if m.any() else 0)
    Z.flush(); del Z; [os.path.lexists(f"{G}/{e}.u8") or os.symlink(os.path.abspath(f"{O}/s.{e}.u8"), f"{G}/{e}.u8") for e in ("g", "ct")]; open(G + "/dim.txt", "w").write(f"{h} {w} 0\n"); c = np.loadtxt(CEN, comments="#", ndmin=2); c = c[np.argsort(c[:, 0])]; z = np.arange(int(top * 2) + 400); np.stack([np.interp(z, c[:, 0], c[:, j]) for j in (1, 2)], 1).astype("<f4").tofile(G + "/core.f4"); json.dump(dict(scan=U, um=UM), open(G + "/strip.json", "w")); shutil.copy(CEN, G + "/centre-line-z-y-x.txt"); o = ""
    if "LIKE" in E: open(G + "/like.txt", "w").write(os.path.abspath(E["LIKE"]))
    if there(W + "/g.last"): g[:] = np.memmap(W + "/g.last", "u1", "r", shape=(h, w))   # (looked through again: from the grades before the last look)
    else: np.asarray(g).tofile(W + "/g.tmp"); os.rename(W + "/g.tmp", W + "/g.last")
    for c in ("scan", "thick", "match", "points", "geo", "left", "table", "totals"):
        with Line() if c == "scan" else contextlib.nullcontext(): o = run(PY, GEO + "/geocheck.py", c, G, **GEOS)
        c == "table" and say("the finished strip:\n" + o)
    import zstandard; k = np.frombuffer(zstandard.ZstdDecompressor().decompress(open(G + "/marks/impossible.u8.zst", "rb").read(), max_output_size=h * w), "u1").reshape(h, w); k.tofile(O + "/s.imp.u8"); [shutil.copy(G + "/" + e, O + "/" + n) for e, n in (("table.json", "geo-table.json"), ("marks/marks.json", "marks.json"))]
    if "imp" in L: k = np.where((L["imp"][:] == CASE) & (g[:] > 0), CASE, k).astype("u1"); k.tofile(O + "/s.imp.u8")
    for r in range(0, h, 256): q = np.asarray(g[r:r + 256]); q = np.where((k[r:r + 256] > 0) & (q > 1), 1, q); g[r:r + 256] = q
    g.flush(); shutil.rmtree(G)
def lot():   # three windows of 3 x 3 cm with papyrus on seven tenths, drawn by lot over the whole strip (the lot is the strip's name): their pictures are made as their stretch is done
    import zlib; g = np.random.default_rng(zlib.crc32(NAME.encode())); N = round(30000 / UM / 8); ok = np.isfinite((np.memmap(SEC + ".xyz.f4", "f4", "r", shape=(h, w, 3)) if SEC else X)[::16, ::16, 0]); R = []
    for _ in range(100000):
        r, c = int(g.integers(20, max(21, h - N - 20))), int(g.integers(60, max(61, w - N - 60)))
        if len(R) < 3 and ok[r // 16:(r + N) // 16, c // 16:(c + N) // 16].mean() >= .7 and any(a <= c and c + N <= b for a, b in map(ends, range(len(K)))): R.append((r, c))
    return R
def old(r, c):   # the same papyrus in the strip as it was public before (PUBLIC, laid afresh since): so many rows and columns further on
    P = np.memmap(E["PUBLIC"] + ".xyz.f4", "f4", "r"); H, V = (int(v) for v in open(E["PUBLIC"] + ".txt").read().split()[:2]); P = P.reshape(H, V, 3); N = round(15000 / UM / 8); q = np.asarray(X[r:r + 2 * N, c:c + 2 * N]).reshape(-1, 3); q = q[np.isfinite(q[:, 0])]; q = q[np.random.default_rng(1).permutation(len(q))[:200]]; from scipy.spatial import cKDTree; t = cKDTree(q); D = np.full(len(q), 1e9); B = np.zeros((len(q), 2)); k0 = np.argwhere(np.isfinite(X[r:r + 2 * N, c:c + 2 * N, 0])); k0 = k0[np.random.default_rng(1).permutation(len(k0))[:200]] + (r, c)
    for a in range(0, V, 4096):
        x = np.asarray(P[:, a:a + 4096]); y = np.argwhere(np.isfinite(x[..., 0]) & (np.abs(x - np.nanmedian(q, 0)).max(-1) < 2500)); d, i = t.query(x[y[:, 0], y[:, 1]], distance_upper_bound=4) if len(y) else (np.zeros(0), np.zeros(0, int)); o = np.argsort(-d); o = o[np.isfinite(d[o])]; m = d[o] < D[i[o]]; o = o[m]; D[i[o]] = d[o]; B[i[o]] = y[o] + (0, a)
    m = D < 4; return [int(v) for v in np.median(B[m] - k0[m], 0)] if m.sum() > 40 else None
def picture(i, D, A, g, mid, M1, M2, s):
    if any(ends(i)[0] <= c < ends(i)[1] for _, c in lot()):   # what is shown is what the strip stands by: as it came, and with geocheck's word after each step
        for k, (o, G) in enumerate((("q", np.asarray(mm(I + ".g.u8")[s])), ("s", np.where(M1, 1, np.fromfile(D + "/s.g.u8", "u1").reshape(M1.shape))), ("4", np.where(M2, 1, np.fromfile(D + "/4.g.u8", "u1").reshape(M1.shape))))): link(f"{D}/{o}.xyz.f4", f"{D}/P{k}.xyz.f4"); np.ascontiguousarray(G).astype("u1").tofile(f"{D}/P{k}.g.u8"); shutil.copy(f"{D}/{o}.txt", f"{D}/P{k}.txt")
    for j, (r, c) in enumerate(lot()):
        if not (ends(i)[0] <= c < ends(i)[1]): continue
        L3 = [[E.get("BEFORE", "before"), D + "/P0", 0, 0], ["moved on to the written face", D + "/P1", 0, 0], ["moved, small holes closed", D + "/P2", 0, 0]]
        if SEC: L3 = [["public now", SEC, 0, A], ["moved, first pass", *L3[0][1:]], ["after the second pass", *L3[2][1:]]]
        if "PUBLIC" in E and (o := old(r, c)): L3 = [["as public before", E["PUBLIC"], o[0], o[1] + A], ["laid afresh, steps cured", *L3[0][1:]], ["moved, small holes closed", *L3[2][1:]]]
        json.dump(dict(scroll=NAME, um=UM, surfaces=L3, middle=mid, low=g["low"], ct=CT, centre=CEN, deep=float(DEEP), mend=MEND, sense=-1, out=O + "/pictures", known=1, note="Reserved ground is among it." if E.get("RESERVED") else "", c0=A, windows=[[f"place{j + 1}", f"Surface repair, place {j + 1} of 3, drawn by lot", r, c - A]]), open(D + "/pic.json", "w")); say(run(PY, H_ + "/bench/fib/sheet.py", D + "/pic.json"))
def figures(g, m):   # cm2: known and all ground; of the known: moved by more than 1, 2, 4 voxels, and by more than half a sheet (another sheet, or a hand's breadth beside papyrus before)
    t = E.get("THICK") or I + ".thick.f4"; H, V = -(-h // 64), -(-w // 64); T = np.fromfile(t, "<f4").reshape(H, V, 2)[..., 1] if there(t) else np.full((H, V), 16., "f4"); n = np.zeros(7)
    for r in range(0, h, 64): q, v = np.asarray(g[r:r + 64]), np.asarray(m[r:r + 64]).astype("f4") / 16; k = (q >= 2) & (v < 15.9); n += [(q >= 2).sum(), (q >= 1).sum(), *((k & (v > u)).sum() for u in (1, 2, 4)), (k & (v > np.repeat(T[r // 64], 64)[:w] / 2)).sum(), (v > 15.9).sum()]
    return dict(zip(("known", "all", "moved_over_1", "moved_over_2", "moved_over_4", "over_half_a_sheet", "new_nodes"), (n * CM2).tolist()))
NAME = E.get("NAME", os.path.basename(I)); UM = float(E.get("UM", 9.362)); CM2 = (8 * UM * 1e-4) ** 2
def holes(D, i, A, a, b):   # the holes that stayed open, for whoever cures the ground round them: what each fails by, and whether the turn's number steps in it or within 2 nodes
    import glob; r = [np.load(f) for f in sorted(glob.glob(D + "/2.holes.*.npy"))]; r = np.concatenate(r) if r else np.zeros((0, 13)); r[:, [1, 3, 4]] += A; r = r[(r[:, 1] >= a) & (r[:, 1] < b)]; R = L.get("rim")
    with open(f"{W}/holes{i:03d}.tsv", "w") as f:
        for v in r: q = np.s_[max(int(v[2]) - 2, 0):int(v[2] + v[5]) + 2, max(int(v[3]) - 2, 0):int(v[4]) + 2]; print(int(v[0]), int(v[1]), int(v[6]), *("%.1f" % u for u in v[9:12]), *("%.2f" % u for u in (v[7], v[8], v[12])), int(R is not None and (np.asarray(R[q]) > 0).any()), sep="\t", file=f)
def early(i, D, a, b, A, n, s, c):   # all that moves nodes; what the rest needs of it is kept in late.npz, so that a stop after this point costs minutes
    t = rays(D, "q", n); g = greys(D, t); os.makedirs(O + "/raw3", exist_ok=True); np.clip(t[:, 5:], 0, 255).astype("u1").tofile(f"{O}/raw3/{i:03d}"); own = (t[:, 1] >= a - A) & (t[:, 1] < b - A); f0 = faces(t[own], g["low"], D); R = [np.c_[t[own][:, 0], t[own][:, 1] + A, f0]]; say(f"stretch {i}: columns {a} to {b}; before: middle, within 1, 2, 4 voxels {near(f0)}")
    def around(u, v):   # gaps closed on trial, every node on to the face, what found none out again
        say(f"stretch {i}:", run(PY, H_ + "/face.py", "fill", f"{D}/{u}", D + "/f")); k = np.fromfile(D + "/cut.u8", "u1")
        if there(f"{D}/{u}.isl.u8"): k[np.fromfile(f"{D}/{u}.isl.u8", "u1") > 0] = 0   # (what is laid anew belongs to the ground round it)
        k.tofile(D + "/f.cut.u8"); say(f"stretch {i}:", run(MEND, "face", D + "/f", CT, D + "/g", TH, DEEP, MEND_AIR=g["mark"], **FACE)); say(f"stretch {i}:", run(PY, H_ + "/face.py", "done", f"{D}/{u}", D + "/g", f"{D}/{v}", D + "/f"))
    lay = lambda u, y, v, *back: say(f"stretch {i}:", run(PY, H_ + "/face.py", "lay", f"{D}/{u}", f"{D}/{y}", D + "/g", f"{D}/{v}", 0, *back)); u1 = lambda p, m="r+": np.memmap(p, "u1", m, shape=(h, n)); f4 = lambda p: np.memmap(p, "f4", "r+", shape=(h, n, 3))
    from scipy import ndimage as ndi; wall = np.asarray(L["imp"][s]) == CASE if "imp" in L else np.zeros((h, n), bool)   # (the scan's case, smooth and no papyrus: a surface lies on it perfectly, so its mark is the last word)
    def free(low): l, k = ndi.label(low); no = np.zeros(k + 1, bool); no[np.unique(l[ndi.binary_dilation((np.asarray(L["rim"][s]) > 0 if "rim" in L else False) | wall, np.ones((3, 3)), iterations=2)])] = True; return low & ~no[l]   # places with neither the case nor a step of the turn's number in them or on their rims
    if SEC:
        for e in ("xyz.f4", "g.u8"): link(f"{D}/q.{e}", f"{D}/1.{e}")
        shutil.copy(D + "/q.xyz.f4", D + "/s.xyz.f4"), shutil.copy(D + "/q.g.u8", D + "/s.g.u8"); M1 = np.asarray(L["imp"][s]) > 0; mark = free(np.fromfile(D + "/q.g.u8", "u1").reshape(h, n) < 2)
    else:
        around("q", "1"); lay("q", "1", "s"); M1 = geocheck(D, "s", n, s) > 0; kd = np.asarray(L["kind"][s]) if "kind" in L else np.zeros_like(M1, "u1"); mark = (M1 | (kd >= 2) & (kd <= 4) | (np.asarray(L["air"][s]) == 1 if "air" in L else False)) & ~wall
        if "imp" in L: x1 = np.memmap(D + "/1.xyz.f4", "f4", "r", shape=(h, n, 3)); mark |= free(mark | (np.asarray(L["imp"][s]) > 0) | ~np.isfinite(x1[..., 0])) & np.isfinite(x1[..., 0])   # (what the scan's word alone condemns, slants above all, is not asked again after the first round: on trial too, where no step of the turn runs beside it)
    mark.astype("u1").tofile(D + "/1.mark.u8"); say(f"stretch {i}:", run(PY, H_ + "/face.py", "spots", D + "/1", D + "/i")); around("i", "2"); holes(D, i, A, a, b)
    # what was laid anew counts from nothing: it has no old place. The strip without it (p) is what the last step moves from
    isl, st, q, y2, g2, y1, g1 = u1(D + "/i.isl.u8"), u1(D + "/2.state.u8"), f4(D + "/q.xyz.f4"), f4(D + "/2.xyz.f4"), u1(D + "/2.g.u8"), f4(D + "/1.xyz.f4"), u1(D + "/1.g.u8"); new = np.array(st) == 2; P = np.array(q); P[new] = np.nan; P.tofile(D + "/p.xyz.f4"); bk = ()
    if SEC: far = ~ndi.binary_dilation(new, np.ones((3, 3)), iterations=8); keep = far & np.isfinite(q[..., 0]); y2[keep] = q[keep]; g2[keep] = np.asarray(L["g"][s])[keep]; y2.flush(), g2.flush(); far.astype("u1").tofile(D + "/far.u8"); bk = (D + "/far.u8",)
    lay("p", "2", "3", *bk); M = geocheck(D, "3", n, s) > 0; was = np.asarray(L["imp"][s]) > 0 if "imp" in L else np.zeros(M.shape, bool); B = M & ~was & ~new
    # geocheck judges it after the smoothing: a place with more than a tenth of its nodes marked or lost, or beside ground that goes back, is given up whole; what was there before comes back (of fewer, only those nodes fall: the marked are bridged at most)
    N, k = ndi.label(new, np.ones((3, 3))); gone = ~np.isfinite(np.fromfile(D + "/3.xyz.f4", "f4").reshape(h, n, 3)[..., 0]); z = np.bincount(N.ravel(), minlength=k + 1); no = (np.bincount(N[new & (M | gone)], minlength=k + 1) > MANY * z) | (np.bincount(N[new & ndi.binary_dilation(B | wall, iterations=3)], minlength=k + 1) > 0); no[0] = False; no = no[N]
    y2[no], g2[no], P[no] = y1[no], g1[no], q[no]; m = no & ~np.isfinite(y2[..., 0]); g2[m] = 0; P[m] = np.nan; y2.flush(), g2.flush(); P.tofile(D + "/p.xyz.f4"); del P; (B | far if SEC else B).astype("u1").tofile(D + "/back.u8"); on = c; tried = np.fromfile(D + "/f.new.u8", "u1").reshape(h, n) > 0
    say(f"stretch {i}: impossible {was[on].sum() * CM2:.1f} cm2 before, {M1[on].sum() * CM2:.1f} after the first round, {M[on].sum() * CM2:.1f} after the second; new {B[on].sum() * CM2:.1f}: taken back there. On trial {tried[on].sum() * CM2:.1f}: closed {new[on].sum() * CM2:.1f}, of it given up after the smoothing {no[on].sum() * CM2:.1f}"); lay("p", "2", "4", D + "/back.u8"); st4 = u1(D + "/4.state.u8"); st4[(st4 == 2) & (isl == 1)] = 4; st4.flush()
    np.savez(D + "/late.tmp.npz", before=R[0], mid=float(np.nanmedian(f0)), M1=np.packbits(M1), M2=np.packbits(np.where(no, M1, M & ~B))); os.rename(D + "/late.tmp.npz", D + "/late.npz")
def compute(i):
    D = f"{W}/k{i:03d}"; a, b = ends(i); A = max(a - RIM, 0); late = there(D + "/late.npz"); s = np.s_[:, A:min(b + RIM, w)]; n = s[1].stop - A; c = np.s_[:, a - A:b - A]
    if not late: cut(i, D); early(i, D, a, b, A, n, s, c)
    Z = np.load(D + "/late.npz"); R = [Z["before"]]; mid = float(Z["mid"]); M1, M2 = (np.unpackbits(Z[k], count=h * n).reshape(h, n) > 0 for k in ("M1", "M2")); g = json.load(open(W + "/grey.json"))
    t = rays(D, "4", n); own = (t[:, 1] >= a - A) & (t[:, 1] < b - A); f1 = faces(t[own], g["low"], D); R.append(np.c_[t[own][:, 0], t[own][:, 1] + A, f1]); say(f"stretch {i}: after: middle, within 1, 2, 4 voxels {near(f1)}"); np.savez(f"{W}/rays{i:03d}.npz", before=R[0], after=R[1]); picture(i, D, A, g, mid, M1, M2, s)
    run(MEND, "draw", D + "/4", CT, D + "/pic", TH, MEND_SENSE=-1, MEND_GB=GB); P = np.memmap(D + "/pic", "u1", "r", shape=(2 * h, 2 * n)); np.ascontiguousarray(P[::2, ::2]).tofile(D + "/4.ct.u8"); del P; [os.remove(f"{D}/{f}") for f in os.listdir(D) if f[:2] != "4."]; open(note(i, "ready"), "w").close(); drop(i); say(f"stretch {i} computed")
def merge(i):   # (in order, by one program)
    D = f"{W}/k{i:03d}"; a, b = ends(i); A = max(a - RIM, 0); n = min(b + RIM, w) - A
    # into the whole: from its left border on, laid over the last stretch's end within 48 nodes to either side
    y = np.fromfile(D + "/4.xyz.f4", "f4").reshape(h, n, 3); e = min(b + 48, w); Y = mm(O + "/s.xyz.f4", "f4", (3,), "r+"); Q = {k: mm(f"{O}/s.{k}.u8", "u1", (), "r+") for k in ("g", "moved", "state", "ct")}; N = {k: np.fromfile(f"{D}/4.{k}.u8", "u1").reshape(h, n) for k in Q}; lo = a
    if i:
        lo = a + 48; z = np.s_[:, a - 48:lo]; o, m = np.asarray(Y[z]), y[:, a - 48 - A:lo - A]; r = ((np.arange(96) + .5) / 96)[None, :, None]; left = np.arange(96) < 48; both = np.isfinite(o[..., 0]) & np.isfinite(m[..., 0]); Y[z] = np.where(both[..., None], (1 - r) * o + r * m, np.where(left[None, :, None], o, m))
        for k in Q: Q[k][:, a:lo] = N[k][:, a - A:lo - A]
    Y[:, lo:e] = y[:, lo - A:e - A]
    for k in Q: Q[k][:, lo:e] = N[k][:, lo - A:e - A]
    if i: z = np.s_[:, a - 48:lo]; d = 32 * np.linalg.norm(np.asarray(Y[z]) - np.asarray(X[z]), axis=-1); v = np.asarray(Q["moved"][z]); Q["moved"][z] = np.where(np.isfinite(d) & (v < 255), np.minimum(np.rint(np.nan_to_num(d)), 254), v).astype("u1")   # (between two stretches a node lies between what both made of it)
    Y.flush(); open(note(i, "done"), "w").close(); os.remove(note(i, "ready")); shutil.rmtree(D); say(f"stretch {i} done")
if __name__ == "__main__":
    for e, z in (("xyz.f4", 12), ("g.u8", 1), ("moved.u8", 1), ("state.u8", 1), ("ct.u8", 1)):
        if "HELP" not in E and not there(f"{O}/s.{e}"): open(f"{O}/s.{e}", "wb").truncate(h * w * z)
    HELP = "HELP" in E; open(O + "/s.txt", "w").write(open(I + ".txt").read())
    if not HELP:   # one program puts the stretches into the whole, never two
        import fcntl; only = open(W + "/first", "w")
        try: fcntl.flock(only, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError: sys.exit("onface: this strip is in work already")
    say(f"{I}: {h} x {w}, {len(K)} stretches, to do {[i for i in range(len(K)) if not there(note(i, 'done'))]}" + (" (helper)" if HELP else "")); box = {}; threading.Thread(target=fetcher, args=(box,), daemon=True).start()
    try:
        while True:
            m = next((i for i in range(len(K)) if not there(note(i, "done"))), None)
            if not HELP and m is not None and there(note(m, "ready")): merge(m); continue
            left = [i for i in range(len(K)) if not through(i)]
            if m is None or HELP and all(alive(note(i, "run")) for i in left): break
            i = next((i for i in left if there(note(i, "here")) and (not HELP or there(W + "/grey.json")) and take(i, "run") and not through(i)), None)   # (the scan's greys are the first stretch's word)
            if i is not None: compute(i); continue
            if "error" in box: raise box["error"]
            time.sleep(2)
        say("nothing left to take" if HELP else "all stretches through")
    except BaseException as e: import traceback; traceback.print_exc(); say("failed:", repr(e)[:300]); os._exit(1)
    if HELP: os._exit(0)
    Z = [np.load(f"{W}/rays{i:03d}.npz") for i in range(len(K))]; Z = {k: np.concatenate([z[k] for z in Z]) for k in ("before", "after")}; np.savez_compressed(O + "/rays.npz", **Z); g, m = mm(O + "/s.g.u8", "u1", (), "r+"), mm(O + "/s.moved.u8")
    if "rim" in L: shutil.copy(I + ".rim.u8", O + "/s.rim.u8")
    if not there(O + "/s.air.json"): say(run(PY, next(q for q in (H_ + "/airdown.py", H_ + "/bench/contest/airdown.py") if there(q)), O + "/s", JOBS, UM=UM)); shutil.rmtree(O + "/raw3")
    if SEC and not there(W + "/told"):   # how far each node went, and what was done to it, from the strip before the first pass
        X0, Y, st0, mv0, S1 = np.memmap(SEC + ".xyz.f4", "f4", "r", shape=(h, w, 3)), mm(O + "/s.xyz.f4", "f4", (3,)), mm(I + ".state.u8"), mm(I + ".moved.u8"), mm(O + "/s.state.u8", "u1", (), "r+")
        for r in range(0, h, 64): a, b = np.asarray(X0[r:r + 64]), np.asarray(Y[r:r + 64]); u = 2 * np.linalg.norm(b - a, axis=-1); there_ = np.isfinite(b[..., 0]); n2 = S1[r:r + 64] == 2; o2 = (mv0[r:r + 64] == 255) | ~np.isfinite(u); q = np.minimum(np.rint(np.nan_to_num(u) * 16), 254); M_ = np.where(~there_, 0, np.where(n2 | o2, 255, q)).astype("u1"); S1[r:r + 64] = np.where(~there_, 0, np.where(n2, 2, np.where(st0[r:r + 64] > 1, st0[r:r + 64], q >= 8))); np.memmap(O + "/s.moved.u8", "u1", "r+", shape=(h, w))[r:r + 64] = M_
        S1.flush(); open(W + "/told", "w").close(); m = mm(O + "/s.moved.u8")
    if not there(O + "/marks.json"): whole()
    open(O + "/holes-left.tsv", "w").write("row\tcolumn\tnodes\trim_off_one_sheet\tfilling_off_it\tlargest_step\tnear\ttorn\tpapyrus\tturn_steps_beside\n" + "".join(open(f"{W}/holes{i:03d}.tsv").read() for i in range(len(K)) if there(f"{W}/holes{i:03d}.tsv")))
    a = figures(g, m)
    T_ = json.load(open(O + "/geo-table.json")); T_["moved_over_2_voxels"] = round(a["moved_over_2"] / max(a["known"], 1e-9), 4); json.dump(T_, open(O + "/geo-table.json", "w"), indent=1)   # (share of the followed ground: where it hardly moved, ink read before still holds)
    S_ = mm(O + "/s.state.u8"); J = dict(small_holes=small(), closed_cm2=float((S_ == 2).sum() * CM2), islands_cm2=float((S_ == 4).sum() * CM2), before=near(Z["before"][:, 2]), after=near(Z["after"][:, 2]), cm2=a, grey=json.load(open(W + "/grey.json")), seconds=time.time() - T0, processor_seconds=sum(sum(resource.getrusage(v)[:2]) for v in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)), load=os.getloadavg()[2]); json.dump(J, open(O + "/figures.json", "w"), indent=1); say("ALL DONE", json.dumps(J))
