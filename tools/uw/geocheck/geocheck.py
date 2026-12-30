"""geocheck.py: what in an unwrapped strip no papyrus could do (geocheck.c: the surface by itself; scan.c: against the scan). It mends nothing.
  prep DIR URL     a strip's folder on dl.ash2txt.org (.../segments/NAME), a local copy, or X.map CENTRE [BEFORE: the folder of the strip it was mended from, whose bounds are used]: its map and centre line as plain files in DIR
  scan DIR [KEEP]  the scan of strip.json, level 1 (18.7 um), a layer of chunks at a time, along the surface: grey, direction, thickness
  geo DIR          the surface against itself (twice: once with a guessed thickness for `scan`'s rays, then with the measured one)
  flat DIR UV       a flattening (nodes' places on the flat sheet): folds and overlaps; before `table`
  table DIR        imp.u32 whole, table.json, boxes.tsv, pictures
  again DIR OLD     after `prep`: judged anew by a newer geocheck, what came from the scan taken from the old result's folder; then geo, left, table
  versus A B [CM2]  two folders with a table.json, before and after a mend; CM2: what was cut out on purpose
NT: threads (12); GEOSHM: files in memory whose names begin so for the largest layers, 4.9 GB at most; GEOTIDY=1: layers are deleted once they are used"""
import http.client, sys, os, json, re, subprocess, threading, time, urllib.parse, urllib.request, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); NT = int(os.environ.get("NT", 12)); UA = {"User-Agent": "Mozilla/5.0"}
# kind: bit, impossible (1) or only noted (0), what it says
KINDS = dict(OUT=(0, 1, "no number, or outside the scan"), LONG=(1, 1, "two neighbours over 16 voxels apart (8 on the flat side)"), SHORT=(2, 1, "two neighbours under 2 voxels apart"), NEEDLE=(3, 1, "a triangle under 8.5 degrees"), DOUBLE=(4, 1, "laid back on itself: neighbours folded by over 150 degrees, a flipped triangle, or the same turn twice in one sheet's thickness"),
    CREASE=(5, 1, "the normal turns by over 90 degrees from one node to the next"), RADIUS=(6, 1, "bent round its back tighter than a sheet folded flat"), ZIGZAG=(7, 1, "four nodes and more, each over 1.5 voxels to the other side"), CUT=(8, 1, "cuts through another bit of the surface"), CLOSE=(9, 1, "nearer to another turn than the thinnest sheets here are thick"),
    PRESSED=(10, 0, "too close, pressed: another turn between the thinnest and the middling thickness away"), ORDER=(11, 1, "turns out of their order along a ray from the core"), SIDE=(12, 1, "lies with its written face away from the core, without a fold"), LEFT=(13, 0, "beside a place where turns are left out and the scan shows sheets"), CORE=(14, 0, "a loop of nodes that goes round the core and does not close"),
    NOPAP=(15, 1, "called trusted or likely, and the scan shows no papyrus within 37 um over a patch of .5 mm and more"), TILT=(16, 1, "stands at over 45 degrees to a clear sheet of the scan"), SLANT=(17, 1, "runs slantwise from one sheet to the next within 1.2 mm"), FLIP=(18, 1, "folded over on the flat side"), CASE=(19, 1, "on the scroll's case, no papyrus"))
GRAVE = ("OUT", "CASE", "NOPAP", "CUT", "ORDER", "SIDE", "DOUBLE", "CREASE", "TILT", "SLANT", "CLOSE", "RADIUS", "LONG", "ZIGZAG", "SHORT", "NEEDLE", "FLIP")
TL = threading.local()
def ask(u, h):   # each thread keeps its connection open: far from the store a new one for each piece costs five times the piece
    x = urllib.parse.urlsplit(u); c = getattr(TL, "c", None); old = c is not None and TL.h == x[:2]
    if not old: c = TL.c = (http.client.HTTPSConnection if x.scheme == "https" else http.client.HTTPConnection)(x.netloc, timeout=15); TL.h = x[:2]
    try: c.request("GET", x.path + ("?" + x.query if x.query else ""), headers=h); q = c.getresponse(); return q.status, q.read()
    except BaseException as e:
        c.close(); TL.c = None
        if old and isinstance(e, (OSError, http.client.HTTPException)): return ask(u, h)   # (one that had lain idle: once more, on a new one)
        raise
def pace(n):   # at most as many MB a second as the file LINE_FILE (/root/line.mbs) says, a number that may change while we run, for all programs of this machine that ask together, over ten seconds' mean: whoever has got n bytes waits here for its turn. No file: no bound (as tools/atlas/ct.py's)
    try: r = max(.1, float(open(os.environ.get("LINE_FILE", "/root/line.mbs")).read())) * 1e6
    except (OSError, ValueError): return
    import fcntl
    with open("/tmp/line.pace", "a+") as f: fcntl.flock(f, fcntl.LOCK_EX); f.seek(0); now = time.time(); t = max(float(f.read() or 0), now - 10) + n / r; f.seek(0); f.truncate(); f.write(repr(t))
    if t > now: time.sleep(t - now)
def get(u, r=None, n=8):
    for k in range(n):
        try:
            if "://" not in u: return open(u, "rb").read()
            c, b = ask(u, {**UA, **({"Range": r} if r else {})}); pace(len(b))
            if c in (200, 206): return b
            if c in (403, 404): return None
            if c in (301, 302, 303, 307, 308): return urllib.request.urlopen(urllib.request.Request(u, headers={**UA, **({"Range": r} if r else {})}), timeout=60).read()
        except (OSError, http.client.HTTPException): pass   # an answer broken off half way is no OSError
        time.sleep(1 + 2 * k)
    raise SystemExit("geocheck: cannot read " + u)
def dims(D): h, w, *_ = open(D + "/dim.txt").read().split(); return int(h), int(w)
def layer(D, e, t="u1", c=(), m="r"): return np.memmap(f"{D}/{e}", t, m, shape=(*dims(D), *c))
def before(D, e):   # a mended map is judged by the bounds of the map it was mended from: greys, thickness, noise, evenness
    q = D + "/like.txt"; q = open(q).read().strip() + "/" + e if os.path.exists(q) else None; assert not q or os.path.exists(q), q; return q
def prep(D, U, centre=None, like=None):   # U ends with .map: a map on this machine, U.json beside it names its scan
    import zstandard; from concurrent.futures import ThreadPoolExecutor; os.makedirs(D, exist_ok=True); m = D + "/unroll.map"; t = time.time(); own = U.endswith(".map")
    if own: m = U; i = json.load(open(U + ".json"))["scan"].rstrip("/"); i += "" if re.search(r"/\d$", i) else "/0"; json.dump(dict(scan=i, um=float(re.search(r"([\d.]+)um", i)[1]) * 2 ** int(i[-1])), open(D + "/strip.json", "w")); open(D + "/centre-line-z-y-x.txt", "wb").write(open(centre, "rb").read())
    if not os.path.exists(m):
        with open(m + ".t", "wb") as f:
            k = 0
            while (b := get(f"{U}/map/unroll.map.{k:02d}")) is not None: f.write(b); k += 1
        assert k, "no map there"; os.rename(m + ".t", m)
    for e in () if own else ("strip.json", "centre-line-z-y-x.txt"): open(f"{D}/{e}", "wb").write(get(f"{U}/{e}"))
    if like: open(D + "/like.txt", "w").write(os.path.abspath(like))
    f = open(m, "rb"); J = json.loads(f.readline()); h, w, B, S = J["h"], J["w"], J["block"], J["scale"]; assert S == 32; open(D + "/dim.txt", "w").write(f"{h} {w} 0\n"); hm = os.environ.get("GEOSHM"); [hm and h * w * n < 4.9e9 and (os.path.lexists(f"{D}/{e}") or os.symlink(f"{hm}-{e}", f"{D}/{e}")) for e, n in (("xyz.i4", 12), ("imp.u32", 16), ("turn.f4", 20))]; X = np.memmap(D + "/xyz.i4", "<i4", "w+", shape=(h, w, 3)); Z = [f.read(n) for n in J["xyz"]]; un = lambda b: np.frombuffer(zstandard.ZstdDecompressor().decompress(b, max_output_size=1 << 31), "u1")
    def one(i): q = un(Z[i]).reshape(4, -1).T.copy().view("<i4").reshape(h, -1, 3); q = np.cumsum(np.cumsum(q, 0, dtype="i4"), 1, dtype="i4"); k = (q != 0).any(2); q[k] -= 8; X[:, i * B:i * B + q.shape[1]] = q   # sixteenths of a voxel: cell x 2 - .5
    with ThreadPoolExecutor(min(NT, 6)) as p: list(p.map(one, range(len(Z))))
    X.flush(); del Z
    for e, n in J["maps"].items():
        b = f.read(n)
        if e in ("g", "ct"): un(b).tofile(f"{D}/{e}.u8")
    c = np.loadtxt(D + "/centre-line-z-y-x.txt", comments="#", ndmin=2); z = np.arange(int(X[..., 0].max() / 16) + 400); np.stack([np.interp(z, c[:, 0], c[:, k]) for k in (1, 2)], 1).astype("<f4").tofile(D + "/core.f4"); print(f"PREP {h} x {w}, {len(c)} points of the centre line, {time.time() - t:.0f} s", flush=True)
def guess(D, a=8., b=12.): h, w = dims(D); np.tile(np.float32([a, b]), (-(-h // 64) * -(-w // 64), 1)).tofile(D + "/thick.f4")
def geo(D):
    if not os.path.exists(D + "/thick.f4"): guess(D); print("GEO with a guessed thickness")
    subprocess.run([os.environ.get("GEOBIN", H + "/geocheck"), D, str(NT)], check=True); tidy(D, "cuts.u32")
class Scan:   # a level of a scan on dl.ash2txt.org: shards of 1024^3, chunks of 128^3, volcomp
    def __init__(s, U, lib): s.U = U; s.J = json.loads(get(U + "/zarr.json")); s.shape = s.J["shape"]; s.I = {}; s.got = 0; s.here = 0; s.lib = lib; r = os.environ.get("GEORAW", "").split("|"); s.raw = r[1] if len(r) == 2 and r[0].rstrip("/") == U.rstrip("/") else None; s.K = os.environ.get("SCANKEEP") and os.environ["SCANKEEP"] + "/" + re.sub(r"\W+", "-", U.split("//")[-1])   # SCANKEEP: a folder where pieces may lie already, packed (tools/bench/contest/ahead.py); an empty file: none there. GEORAW="address of a level|folder": that level's pieces that lie on this machine unpacked, z_y_x (the laying's lay/raw3); only the others are asked for
    def index(s, k):
        if k not in s.I: b = get(s.U + "/c/" + "/".join(map(str, k)), "bytes=-8196"); s.I[k] = None if b is None else np.frombuffer(b[:-4], "<u8").reshape(8, 8, 8, 2); s.got += 8196
        return s.I[k]
    def run(s, z, y, xs, stash=False):   # neighbouring chunks of one row in one request; stash: only laid down in the folder, packed as they are
        o = {}; left = xs if not s.K else []; P = lambda x: f"{s.K}/{z}/{y}/{x}"
        def put(x, c): t = f"{P(x)}.{os.getpid()}.t"; open(t, "wb").write(c); os.replace(t, P(x))
        def open_(x, c): v = np.empty(1 << 21, "u1"); assert not s.lib.sc_decode(c, len(c), v.ctypes.data), (z, y, x); o[z, y, x] = v
        for x in xs if s.K else ():
            try: c = open(P(x), "rb").read()
            except FileNotFoundError: left.append(x); continue
            c and not stash and open_(x, c)
        if not left: return o
        if stash: os.makedirs(f"{s.K}/{z}/{y}", exist_ok=True)
        k = (z // 8, y // 8, left[0] // 8); I = s.index(k); e = [] if I is None else [(x, *map(int, I[z % 8, y % 8, x % 8])) for x in left if I[z % 8, y % 8, x % 8, 0] != 2 ** 64 - 1]; stash and [put(x, b"") for x in set(left) - {q[0] for q in e}]; e.sort(key=lambda q: q[1]); g = []
        for q in e:
            if g and q[1] - (g[-1][-1][1] + g[-1][-1][2]) < 65536 and q[1] >= g[-1][-1][1]: g[-1].append(q)
            else: g.append([q])
        for q in g:
            lo, hi = q[0][1], q[-1][1] + q[-1][2]; b = get(s.U + "/c/" + "/".join(map(str, k)), f"bytes={lo}-{hi - 1}"); assert b is not None and len(b) == hi - lo; s.got += len(b)
            for x, a, n in q: (put if stash else open_)(x, b[a - lo:a - lo + n])
        return o
    def layer(s, z, need, ex, stash=False):   # need: y, x of the chunks wanted
        J = {}; o = {}
        if s.raw:
            def own(q): p = f"{s.raw}/{z}_{q[0]}_{q[1]}"; return q, np.fromfile(p, "u1") if os.path.exists(p) and os.path.getsize(p) == 1 << 21 else None
            for q, v in ex.map(own, need):
                if v is not None: o[(z, *q)] = v
            s.here += len(o); need = [q for q in need if (z, *q) not in o]
        [J.setdefault((y, x // 8), []).append(x) for y, x in sorted(need)]
        for r in ex.map(lambda q: s.run(z, q[0][0], q[1], stash), J.items()): o.update(r)
        return o
def lib():
    import ctypes; L = ctypes.CDLL(os.environ.get("SCANLIB", H + "/scan.so")); p, i, f = ctypes.c_void_p, ctypes.c_int64, ctypes.c_float; L.sc_decode.argtypes = [ctypes.c_char_p, i, p]; L.sc_init.argtypes = [i, i] + [p] * 11; L.sc_grey.argtypes = [f, f, p, i, i, p, i]; L.sc_layer.argtypes = [p, i, ctypes.c_int, p]; return L
SC = dict(sct="u1", coh="u1", tilt="u1", sthick="u1", smax="u1", su="i1", sv="i1")
def rims(D):   # the outermost radius of the strip, every 32 voxels of z and 1/512 turn, voxels; 0: no strip there
    h, w = dims(D); X, G, C = layer(D, "xyz.i4", "<i4", (3,)), layer(D, "g.u8"), np.fromfile(D + "/core.f4", "<f4").reshape(-1, 2); R = np.zeros((len(C) // 32 + 1, 512), "f4")
    for a in range(0, w, 4096):
        p = np.asarray(X[:, a:a + 4096]) / 16.; k = np.asarray(G[:, a:a + 4096]) > 0; k &= (p != 0).any(-1); p = p[k]; z = p[:, 0].astype(int).clip(0, len(C) - 1); y, x = p[:, 1] - C[z, 0], p[:, 2] - C[z, 1]; t = (np.arctan2(y, x) / 2 / np.pi % 1 * 512).astype(int) % 512; np.maximum.at(R, (z // 32, t), np.hypot(y, x))
    return R
def level(D, n): b, l = json.load(open(D + "/strip.json"))["scan"].rsplit("/", 1); return f"{b}/{int(l) + n}"   # the scan n levels coarser than the map's voxels (a 2.4 um scan's map counts voxels of level 2)
def scan(D):
    from concurrent.futures import ThreadPoolExecutor; from scipy import ndimage as nd; h, w = dims(D); L = lib(); U = level(D, 1); s = Scan(U, L); n = [-(-a // 128) for a in s.shape]; X, G = layer(D, "xyz.i4", "<i4", (3,)), layer(D, "g.u8"); O = {e: layer(D, e + "." + ("i8" if t == "i1" else "u8"), t, (), "w+") for e, t in SC.items()}
    cnt = np.zeros(n, "i8"); sh = np.array(s.shape, "i8"); t0 = time.time(); q = lambda a: a.ctypes.data; L.sc_init(h, w, q(X), q(G), q(sh), *(q(O[e]) for e in ("sct", "coh", "tilt", "sthick", "smax", "su", "sv")), q(cnt)); print(f"SCAN {s.shape}, {int((cnt > 0).sum())} chunks hold nodes, {int(cnt.sum())} nodes inside it, {time.time() - t0:.0f} s", flush=True)
    ex = ThreadPoolExecutor(int(os.environ.get("NET", 24))); full = np.argwhere(cnt > np.median(cnt[cnt > 0])); full = full[np.random.default_rng(0).choice(len(full), min(48, len(full)), False)]; B = [v for c in full for v in s.layer(int(c[0]), [(int(c[1]), int(c[2]))], ex).values()]   # greys: air's peak, papyrus' middle under trusted ground
    ct, g = np.asarray(layer(D, "ct.u8")[::5, ::5]) if os.path.exists(D + "/ct.u8") else np.zeros((1, 1)), np.asarray(G[::5, ::5]); p = float(np.median(ct[g == 3])) if ct.shape == g.shape else 0.; H_ = nd.gaussian_filter1d(np.bincount(np.concatenate([v[::7] for v in B]), minlength=256).astype(float) * (np.arange(256) > 2), 1.5); top = [i for i in range(8, int(.75 * p)) if H_[i] >= H_[i - 3:i + 4].max() and H_[i] > 0]; a = max(top, key=lambda i: H_[i]) if top else .3 * p; TA, TH_ = a + .35 * (p - a), a + .5 * (p - a)
    if q_ := before(D, "scan.json"): q_ = json.load(open(q_)); a, p, TA, TH_ = (q_[k] for k in ("air", "papyrus", "nothing", "half"))
    if not (a > 0 and p > a + 10): raise SystemExit(f"GREY air {a}, papyrus {p}: the map keeps no grey of the scan; name the strip it was mended from")
    R = rims(D); C = np.fromfile(D + "/core.f4", "<f4").reshape(-1, 2); np.save(D + "/rims.npy", R); L.sc_grey(TA, TH_, q(R), R.shape[0], 512, q(C), len(C)); print(f"GREY air {a}, papyrus {p}, nothing under {TA:.1f}, half {TH_:.1f}", flush=True); near = nd.binary_dilation(cnt > 0, np.ones((3, 3, 3))); Z = np.flatnonzero((cnt > 0).any((1, 2))); keep = {}; tot = np.zeros(2, "i8"); inside = np.zeros(n[1:], bool)
    import ctypes; fut = {}; io = ThreadPoolExecutor(3); tw = tc = 0.; ask = lambda z: s.layer(z, [tuple(map(int, v)) for v in np.argwhere(near[z])], ex) if 0 <= z < n[0] else {}
    for z in range(int(Z[0]), int(Z[-1]) + 1):
        for k in range(z - 1, z + 5):
            if k not in fut: fut[k] = io.submit(ask, k)
        t1 = time.time()
        for k in (z - 1, z, z + 1):
            if k not in keep: keep[k] = fut[k].result()
        t2 = time.time(); tw += t2 - t1
        T = (ctypes.c_void_p * (3 * n[1] * n[2]))()
        for j, k in enumerate((z - 1, z, z + 1)):
            for (_, y, x), v in keep[k].items(): T[(j * n[1] + y) * n[2] + x] = v.ctypes.data
        o = np.zeros(2, "i8"); L.sc_layer(T, z, NT, q(o)); tot += o; tc += time.time() - t2; keep.pop(z - 1); fut[z - 1] = None
        if z % 8 == 0: print(f"  layer {z} of {Z[0]} to {Z[-1]}, {s.got / 1e9:.2f} GB, {time.time() - t0:.0f} s, waited {tw:.0f}, reckoned {tc:.0f}" + (f", {s.here} pieces from here" if s.raw else ""), flush=True)
    json.dump(dict(air=a, papyrus=p, nothing=TA, half=TH_, papyrus_voxels=int(tot[0]) * 64, inside_voxels=int(tot[1]) * 64, gb=s.got / 1e9, seconds=time.time() - t0), open(D + "/scan.json", "w")); [v.flush() for v in O.values()]; print(f"SCANDONE {s.got / 1e9:.2f} GB, {time.time() - t0:.0f} s", flush=True)
def bits(k): return np.uint32(1 << KINDS[k][0])
def thick(D):   # the scan's own thicknesses, tiles of 64 x 64 nodes: where 5 % of the free places within 5 mm lie under, and their middle; too few there: the whole strip's
    if q := before(D, "thick.f4"): assert os.path.getsize(q) == -(-dims(D)[0] // 64) * -(-dims(D)[1] // 64) * 8, "another grid"; open(D + "/thick.f4", "wb").write(open(q, "rb").read()); open(D + "/thick.json", "w").write(open(before(D, "thick.json")).read()); return print("THICK as", q, flush=True)
    from scipy import ndimage as nd; h, w = dims(D); q = layer(D, "sthick.u8"); g = layer(D, "g.u8"); th, tw = -(-h // 64), -(-w // 64); H_ = np.zeros((th, tw, 128), "f4")
    for a in range(0, tw, 64):
        v = np.asarray(q[:, a * 64:(a + 64) * 64]); k = (v > 0) & (np.asarray(g[:, a * 64:(a + 64) * 64]) >= 2); y, x = np.nonzero(k); np.add.at(H_, (y // 64, a + x // 64, v[k] // 2), 1)
    A = H_.sum((0, 1)); S = nd.gaussian_filter(H_, (1.04, 1.04, 0), truncate=3) * 6.8; n = S.sum(-1); qu = lambda S, f: (np.cumsum(S, -1) < f * S.sum(-1, keepdims=True)).sum(-1) / 2. + .25; T = np.stack([qu(S, .05), qu(S, .5)], -1); all_ = np.array([qu(A, .05), qu(A, .5)]); T[n < 400] = all_
    T[..., 1] = np.maximum(T[..., 1], T[..., 0]); T.astype("<f4").tofile(D + "/thick.f4"); r = dict(bound=float(all_[0]), middle=float(all_[1]), free_nodes=int(A.sum()), own_tiles=float((n >= 400).mean()), bounds=[float(v) for v in np.quantile(T[..., 0], (.05, .5, .95))], middles=[float(v) for v in np.quantile(T[..., 1], (.05, .5, .95))]); json.dump(r, open(D + "/thick.json", "w")); print("THICK voxels", r, flush=True); return r
def matter(D):   # NOPAP, TILT, SLANT
    from scipy import ndimage as nd; from concurrent.futures import ThreadPoolExecutor; h, w = dims(D); J = json.load(open(D + "/scan.json")); F = np.zeros((h, w), "u4"); L = {e: layer(D, e + "." + ("i8" if t == "i1" else "u8"), t) for e, t in SC.items()}; G = layer(D, "g.u8"); tm = np.fromfile(D + "/thick.f4", "<f4").reshape(-(-h // 64), -(-w // 64), 2)[..., 1]
    noise = {}   # how far 16 steps wander by the measure's own noise, by the mean clearness of the sheets there (tenths from .4): half of the width of the middle 68 % on the strip's likely and trusted ground
    for e, ax in (("su", 1), ("sv", 0)):
        o = [[] for _ in range(6)]
        for a in np.linspace(0, max(w - 2048, 0), 12).astype(int): s = slice(a, min(a + 2048, w)); g = np.asarray(G[:, s]); c = np.asarray(L["coh"][:, s]).astype("f4") / 255; ok = (c > .4) & (g > 1) & (np.asarray(L["tilt"][:, s]) > 0); n = nd.uniform_filter1d(ok.astype("f4"), 16, ax, mode="constant"); v = nd.uniform_filter1d(np.where(ok, np.asarray(L[e][:, s]).astype("f4") / 8, 0), 16, ax, mode="constant") * 16; q = nd.uniform_filter1d(np.where(ok, c, 0), 16, ax, mode="constant") / np.maximum(n, .01); k = n > .85; b = np.clip((q[k] * 10).astype(int) - 4, 0, 5); [o[i].append(v[k][b == i][::5]) for i in range(6)]
        z = [np.concatenate(i) for i in o]; f = [float(np.diff(np.quantile(i, (.16, .84)))[0] / 2) if len(i) > 500 else None for i in z]; f = [next((x for x in f[i::-1] + f[i:] if x is not None), 99.) for i in range(6)]; noise[e] = f
    if q := before(D, "slant.json"): noise = json.load(open(q))
    print("SLANT noise of 16 steps, voxels, by clearness .4 to .9:", {k: [round(x, 1) for x in v] for k, v in noise.items()}, flush=True); json.dump(noise, open(D + "/slant.json", "w"))
    yy, xx = np.mgrid[-3:4, -3:4]; disc = yy ** 2 + xx ** 2 <= 10; W = 4096; E = 40
    def part(a):
        s = slice(max(a - E, 0), min(a + W + E, w)); g = np.asarray(G[:, s]); m = np.asarray(L["smax"][:, s]); low = (m > 0) & (m < J["nothing"]) & (g > 0); no = nd.binary_dilation(nd.binary_erosion(low, disc), disc) & low & (g >= 2); f = no * bits("NOPAP"); co = np.asarray(L["coh"][:, s]).astype("f4") / 255; t = np.asarray(L["tilt"][:, s]); bad = (t > 46) & (co > .5) & ~no; bad &= nd.uniform_filter(bad.astype("f4"), 3) > .5; f |= bad * bits("TILT"); T = np.repeat(np.repeat(tm, 64, 0)[:h], 64, 1)[:, s]
        for e, ax in (("su", 1), ("sv", 0)):   # the way out of the sheets summed over 16 steps, where the scan's sheets are clear; over a sheet's middling thickness, and over four times what noise does here: it has changed sheets
            v = np.asarray(L[e][:, s]).astype("f4") / 8; ok = (co > .4) & (g > 0) & (t > 0); run = lambda q: nd.uniform_filter1d(q.astype("f4"), 16, ax, mode="constant") * 16; q = run(np.where(ok, co, 0)) / np.maximum(run(ok), .1); b = (np.abs(run(np.where(ok, v, 0))) > np.maximum(T, 4 * np.array(noise[e], "f4")[np.clip((q * 10).astype(int) - 4, 0, 5)])) & (run(ok) > 13.5); b = nd.binary_opening(b, np.ones((1, 3) if ax else (3, 1))); f |= nd.maximum_filter1d(b, 16, ax, mode="constant", origin=-1) * bits("SLANT") * (g > 0)
        F[:, a:min(a + W, w)] = f[:, a - s.start:a - s.start + W]
    with ThreadPoolExecutor(min(NT, 8)) as p: list(p.map(part, range(0, w, W)))
    return F
def left(D):   # where turns are left out along a ray (left.f4), does the scan show a sheet there? level 3 (75 um) between the back of the sheet inside and the face of the one outside: papyrus over half a sheet's thickness; both sides are marked
    from concurrent.futures import ThreadPoolExecutor; h, w = dims(D); J = json.load(open(D + "/scan.json")); U = level(D, 3); s = Scan(U, lib()); L = np.fromfile(D + "/left.f4", "<f4").reshape(-1, 7); m = layer(D, "left.u8", "u1", (), "w+"); C = np.fromfile(D + "/core.f4", "<f4").reshape(-1, 2); tm = np.fromfile(D + "/thick.f4", "<f4").reshape(-(-h // 64), -(-w // 64), 2)[..., 1]; r = dict(places=len(L), seen=0, turns=0)
    if len(L):
        ij = L[:, 5:7].copy().view("<u4").astype("i8"); T = tm[ij[:, 0] // w // 64, ij[:, 0] % w // 64]; ex = ThreadPoolExecutor(16); V = {}; n = [-(-a // 128) for a in s.shape]; zs = np.unique((L[:, 0] // 8 // 128).astype(int)); pap = np.zeros(len(L), "f4")
        for zc in zs:
            V = s.layer(int(zc), [(y, x) for y in range(n[1]) for x in range(n[2])], ex); A = np.zeros((128, n[1] * 128, n[2] * 128), "u1"); [A.__setitem__((slice(None), slice(y * 128, y * 128 + 128), slice(x * 128, x * 128 + 128)), v.reshape(128, 128, 128)) for (_, y, x), v in V.items()]; q = np.flatnonzero((L[:, 0] // 8 // 128).astype(int) == zc)
            for c in range(0, len(q), 200000):
                k = q[c:c + 200000]; z = L[k, 0]; r0, r1 = L[k, 2] + T[k], L[k, 3]; e = np.arange(64)[None] * 4. + r0[:, None] + 2; ok = e < r1[:, None]; an = L[k, 1] * 2 * np.pi; zi = z.astype(int).clip(0, len(C) - 1); y = (C[zi, 0][:, None] + e * np.sin(an)[:, None]) / 8; x = (C[zi, 1][:, None] + e * np.cos(an)[:, None]) / 8; y, x = [np.clip(np.floor(a).astype(int), 0, b - 1) for a, b in ((y, A.shape[1]), (x, A.shape[2]))]; pap[k] = ((A[(z / 8).astype(int)[:, None] % 128, y, x] > J["half"]) & ok).sum(1) * 4
        see = pap > .5 * T; r.update(seen=int(see.sum()), turns=float(L[see, 4].sum()), gb=s.got / 1e9)
        for i in (ij[see, 0], ij[see, 1]):
            for d in (0, 1, w, w + 1): m.reshape(-1)[np.minimum(i + d, h * w - 1)] = 1
    m.flush(); json.dump(r, open(D + "/left.json", "w")); print("LEFT", r, flush=True)
def totals(D):   # 7: the strip's length against the way in the scan, and its papyrus against the scan's
    h, w = dims(D); J = json.load(open(D + "/scan.json")); X, G = layer(D, "xyz.i4", "<i4", (3,)), layer(D, "g.u8"); T = layer(D, "turn.f4", "<f4"); um = json.load(open(D + "/strip.json"))["um"]; TH = json.load(open(D + "/thick.json")); S = {}; n = {g: 0 for g in (1, 2, 3)}; A = {g: 0. for g in (1, 2, 3)}
    for a in range(0, w - 1, 4096):
        s = slice(a, min(a + 4097, w)); p = np.asarray(X[:, s]) / 16.; g = np.asarray(G[:, s]); k = g > 0; e = np.linalg.norm(np.diff(p, axis=1), axis=-1); ok = k[:, 1:] & k[:, :-1] & (e < 16); f = np.linalg.norm(np.diff(p, axis=0), axis=-1); o2 = k[1:] & k[:-1] & (f < 16); t = np.floor(np.asarray(T[:, s])[:, :-1][ok]).astype(int)
        for i in np.unique(t): q = S.setdefault(int(i), [0., 0, 0]); q[0] += float(e[ok][t == i].sum()); q[1] += int((t == i).sum())
        c = np.linalg.norm(np.cross(np.diff(p, axis=1)[:-1], np.diff(p, axis=0)[:, :-1]), axis=-1); m = ok[:-1] & o2[:, :-1]
        for i in (1, 2, 3): A[i] += float(c[m & (g[:-1, :-1] == i)].sum()); n[i] += int((m & (g[:-1, :-1] == i)).sum())
    st = np.array([[q[0] / q[1] / 8] for i, q in sorted(S.items()) if q[1] > 1000])[:, 0]; vol = J["papyrus_voxels"]; c3 = (um * 1e-4) ** 3; r = dict(turns=len(S), step_mean=float(np.average(st)), step_least=float(st.min()), step_most=float(st.max()), papyrus_cm3=vol * c3, strip_cm3={i: A[i] * TH["middle"] * c3 for i in A}, inside_cm3=J["inside_voxels"] * c3, area_ratio={i: A[i] / max(n[i], 1) / 64 for i in A}); r["strip_share"] = sum(r["strip_cm3"].values()) / r["papyrus_cm3"]; json.dump(r, open(D + "/totals.json", "w"), indent=1); print("TOTALS", r, flush=True)
def points(D, N=2000):   # 6: points by lot on trusted and likely ground: their place in the scan looked up among all nodes again (another bit of the surface nearer than a node's own neighbours: not to be told apart), and the kept grey against the scan's
    from scipy.spatial import cKDTree; from concurrent.futures import ThreadPoolExecutor; h, w = dims(D); X, G = layer(D, "xyz.i4", "<i4", (3,)), layer(D, "g.u8"); rng = np.random.default_rng(29); v, u = rng.integers(0, h, 40 * N), rng.integers(0, w, 40 * N); k = np.asarray(G[v, u]) >= 2; v, u = v[k][:N], u[k][:N]; p = np.asarray(X[v, u]) / 16.; dv, du = rng.random(len(v)) - .5, rng.random(len(v)) - .5; B = np.full(len(v), 1e9); own = np.full(len(v), 1e9); tr = cKDTree(p)
    def part(a):
        x = np.asarray(X[:, a:a + 4096]); y, c = np.nonzero(np.asarray(G[:, a:a + 4096]) > 0); q = x[y, c] / 16.; d, i = tr.query(q, distance_upper_bound=12); m = np.isfinite(d); d, i, y, c = d[m], i[m], y[m], c[m] + a; near = np.maximum(abs(y - v[i]), abs(c - u[i])) <= 3; o, b = np.full(len(v), 1e9), np.full(len(v), 1e9); np.minimum.at(o, i[near], d[near]); np.minimum.at(b, i[~near], d[~near]); return o, b
    with ThreadPoolExecutor(min(NT, 8)) as P_:
        for o, b in P_.map(part, range(0, w, 4096)): own, B = np.minimum(own, o), np.minimum(B, b)
    if not os.path.exists(D + "/ct.u8"): np.zeros(h * w, "u1").tofile(D + "/ct.u8")   # (no grey kept: r is nan)
    a, b = np.asarray(layer(D, "ct.u8")[v, u]).astype(float), np.asarray(layer(D, "sct.u8")[v, u]).astype(float); r = dict(points=len(v), back_on_itself=float((own < 1e-6).mean()), another_bit_within_4_voxels=float((B < 4).mean()), within_12=float((B < 12).mean()), grey_middle_difference=float(np.median(abs(a - b))), grey_95=float(np.quantile(abs(a - b), .95)), grey_r=float(np.corrcoef(a, b)[0, 1])); json.dump(r, open(D + "/points.json", "w"), indent=1); print("POINTS", r, flush=True); tidy(D, "ct.u8", "sct.u8")
def flat(D, uv):   # a flattening: float32, h x w x 2, each node's column and row on the flat sheet, in nodes of 8 voxels, nan where there is none. FLIP: a square that goes round the other way, or lies on another one. Stretch: a step on the flat sheet over the same step in the scan
    h, w = dims(D); U = np.memmap(uv, "<f4", "r", shape=(h, w, 2)); G = layer(D, "g.u8"); X = layer(D, "xyz.i4", "<i4", (3,)); m = layer(D, "flip.u8", "u1", (), "w+"); W = 4096; lo, hi = np.full(2, np.inf), np.full(2, -np.inf); cr = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]; big = 0; st = [np.zeros(400, "i8") for _ in range(2)]
    for a in range(0, w, W): q = np.asarray(U[:, a:a + W]).reshape(-1, 2); q = q[np.isfinite(q).all(1)]; lo, hi = (np.minimum(lo, q.min(0)), np.maximum(hi, q.max(0))) if len(q) else (lo, hi)
    o = np.floor(lo).astype("i8") - 1; n = (np.ceil(hi).astype("i8") - o + 2); R = np.zeros(int(n[0] * n[1]), "u1"); C = np.array([.4137, .3719])   # places a node apart, off the grid; how many squares lie on each
    def squares(a): q = np.asarray(U[:, a:a + W + 1]).astype("f8") - o; g = np.isfinite(q).all(-1) & (np.asarray(G[:, a:a + W + 1]) > 0); k = g[:-1, :-1] & g[1:, :-1] & g[:-1, 1:] & g[1:, 1:]; y, x = np.nonzero(k); return q, g, y, x, np.stack([q[y, x], q[y, x + 1], q[y + 1, x + 1], q[y + 1, x]], 1)
    def on(T):   # triangles: which, and the places on them
        b0, b1 = np.ceil(T.min(1) - C).astype("i8"), np.floor(T.max(1) - C).astype("i8"); s_ = (b1 - b0 + 1).max(1); ok = (s_ > 0) & (s_ <= 12); I = np.flatnonzero(ok); out = []
        for i in range(int(s_[ok].max()) if len(I) else 0):
            for j in range(int(s_[ok].max())): p = b0[I] + (i, j); z = p + C; t = T[I]; e = [cr(t[:, (k + 1) % 3] - t[:, k], z - t[:, k]) for k in range(3)]; k = (p <= b1[I]).all(1) & (((e[0] > 0) & (e[1] > 0) & (e[2] > 0)) | ((e[0] < 0) & (e[1] < 0) & (e[2] < 0))); out.append((I[k], p[k, 1] * n[0] + p[k, 0]))
        return (*map(np.concatenate, zip(*out)), int((s_ > 12).sum())) if out else (np.zeros(0, "i8"), np.zeros(0, "i8"), int((s_ > 12).sum()))
    for turn in (0, 1):
        for a in range(0, w - 1, W):
            q, g, y, x, S = squares(a); f = np.zeros(len(y), bool)
            for T in (S[:, [0, 1, 2]], S[:, [0, 2, 3]]):
                i, p, b = on(T)
                if not turn: v, c = np.unique(p, return_counts=True); R[v] = np.minimum(R[v].astype(int) + c, 255); big += b
                else: f |= cr(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]) <= 0; f[i[R[p] > 1]] = True
            if turn:
                x3 = np.asarray(X[:, a:a + W + 1]) / 128.
                for d in (0, 1): u = np.linalg.norm(np.diff(q, axis=1 - d), axis=-1); r3 = np.linalg.norm(np.diff(x3, axis=1 - d), axis=-1); ok = np.isfinite(u) & (np.minimum(g[:, 1:], g[:, :-1]) if d == 0 else np.minimum(g[1:], g[:-1])) & (r3 > 0) & (r3 < 2); st[d] += np.bincount((100 * u[ok] / r3[ok]).astype(int).clip(0, 399), minlength=400)
                for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)): m[y[f] + i, x[f] + a + j] = 1
    qs = lambda H_: [round(float((np.cumsum(H_) < v * H_.sum()).sum() / 100), 2) for v in (.01, .05, .5, .95, .99)]; r_ = dict(places_covered=int((R > 0).sum()), covered_twice=int((R > 1).sum()), marked_nodes=int(np.asarray(m).sum()), triangles_over_12=big, stretch_along=qs(st[0]), stretch_up=qs(st[1])); json.dump(r_, open(D + "/flat.json", "w")); print("FLAT", r_, flush=True)
def pictures(D, n=10, seed=29, only=()):   # ten places by lot a kind (trusted and likely ground first), 3 mm wide, all bits of the surface drawn in, the called ones red: the scan across the scroll there; for SLANT and TILT every second one along its height
    from PIL import Image, ImageDraw; from concurrent.futures import ThreadPoolExecutor; h, w = dims(D); F = np.memmap(D + "/impossible.u32", "<u4", "r", shape=(h, w)); X, G = layer(D, "xyz.i4", "<i4", (3,)), layer(D, "g.u8"); g = np.asarray(G); rng = np.random.default_rng(seed); Q = []
    for k, (b, i, _) in KINDS.items():
        if only and k not in only: continue
        m = (np.asarray(F) & bits(k)) != 0; f = np.flatnonzero(m & (g >= 2)); f = f if len(f) >= n else np.flatnonzero(m)
        if len(f): Q += [(k, int(j)) for j in rng.choice(f, min(n, len(f)), False)]
    s = Scan(level(D, 1), lib()); ex = ThreadPoolExecutor(16); R = 80; Z = 4; P = np.array([X[j // w, j % w] for _, j in Q]) / 16.; cell = {}; M = np.tile(np.eye(3), (len(Q), 1, 1)); up = np.zeros(len(Q), bool)
    for q, (k, j) in enumerate(Q):   # rows of M: across the picture's plane, down it, along it
        if k in ("SLANT", "TILT") and q % 2:
            v, u = j // w, j % w; d = lambda a, b: (np.asarray(X[a]) - np.asarray(X[b])).astype(float); e = np.cross(d((v, min(u + 3, w - 1)), (v, max(u - 3, 0))), d((min(v + 3, h - 1), u), (max(v - 3, 0), u))); e[0] = 0; e /= max(np.linalg.norm(e), 1e-9)
            if np.linalg.norm(e) > .5: up[q] = True; M[q] = np.stack([np.cross(e, (1., 0, 0)), (1., 0, 0), e])
        r = 9 + abs(M[q, 1]) * 2 * R + abs(M[q, 2]) * 2 * R; lo, hi = ((P[q] - r) // 256).astype(int), ((P[q] + r) // 256).astype(int) + 1; [cell.setdefault((a, b, c), []).append(q) for a in range(lo[0], hi[0]) for b in range(lo[1], hi[1]) for c in range(lo[2], hi[2])]
    top = np.asarray(X).reshape(-1, 3)[::97].max(0) // 4096 + 3; has = np.zeros(top, bool); [has.__setitem__(c, True) for c in cell if all(0 <= x < t for x, t in zip(c, top))]; seg = {q: [] for q in range(len(Q))}; far = 2 * R + 9
    def part(a):
        x = np.asarray(X[:, a:a + 4097]); c = np.clip(x >> 12, 0, top - 1); ok = has[c[..., 0], c[..., 1], c[..., 2]] & (g[:, a:a + 4097] > 0); y, u = np.nonzero(ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:] & ok[1:, 1:]); o = []; t = x[y, u] / 16.
        for q in range(len(Q)):
            if not len(y): break
            e = np.flatnonzero((abs(t - P[q]) < far * 1.5).all(1)); e = e[(abs((t[e] - P[q]) @ M[q].T) < (17, far, far)).all(1)]
            for j in e:
                c4 = [(y[j], u[j]), (y[j], u[j] + 1), (y[j] + 1, u[j] + 1), (y[j] + 1, u[j])]; v = [M[q] @ (x[i] / 16. - P[q]) for i in c4]; z = .031; cr = [v[i] + (z - v[i][0]) / (v[(i + 1) % 4][0] - v[i][0]) * (v[(i + 1) % 4] - v[i]) for i in range(4) if (v[i][0] < z) != (v[(i + 1) % 4][0] < z)]
                if len(cr) >= 2: o.append((q, cr[0][1:], cr[1][1:], min(g[i[0], i[1] + a] for i in c4), int(np.bitwise_or.reduce([F[i[0], i[1] + a] for i in c4]))))
        return o
    with ThreadPoolExecutor(min(NT, 6)) as p:
        for o in p.map(part, range(0, w - 1, 4096)): [seg[q[0]].append(q[1:]) for q in o]
    os.makedirs(D + "/pic", exist_ok=True); rows = {}; e = (np.arange(2 * R) - R) * 2.
    for q, (k, j) in enumerate(Q):
        I = np.rint((P[q] + e[:, None, None] * M[q, 1] + e[None, :, None] * M[q, 2] + .5) / 2 - .5).astype(int); A = np.zeros((2 * R, 2 * R), "u1"); ch = I // 128; ok = (I >= 0).all(-1) & (I < s.shape).all(-1)
        for z in np.unique(ch[ok][:, 0]):
            for (_, b, c), v in s.layer(int(z), {(int(b), int(c)) for a, b, c in np.unique(ch[ok], axis=0) if a == z}, ex).items(): m = ok & (ch == (z, b, c)).all(-1); r = I[m] % 128; A[m] = v.reshape(128, 128, 128)[r[:, 0], r[:, 1], r[:, 2]]
        im = Image.fromarray(A).resize((2 * R * Z, 2 * R * Z), 1).convert("RGB"); d = ImageDraw.Draw(im); f = lambda p: (float((p[1] / 2 + R + .5) * Z), float((p[0] / 2 + R + .5) * Z))
        for a, b, gr, bt in sorted(seg[q], key=lambda e: bool(e[3] & int(bits(k)))): d.line([f(a), f(b)], (255, 40, 40) if bt & int(bits(k)) else {3: (60, 220, 90), 2: (240, 200, 40), 1: (80, 140, 255)}[int(gr)], 2)
        d.ellipse([R * Z - 14, R * Z - 14, R * Z + 14, R * Z + 14], outline=(255, 255, 255)); d.text((6, 6), f"{k} {'along the height, ' if up[q] else ''}row {j // w} column {j % w}  z {int(P[q][0])} y {int(P[q][1])} x {int(P[q][2])}  grade {g[j // w, j % w]}", (255, 255, 255)); rows.setdefault(k, []).append(im)
    for k, I in rows.items():
        c = min(5, len(I)); S_ = 2 * R * Z + 6; o = Image.new("RGB", (c * S_, -(-len(I) // c) * S_)); [o.paste(i, (n_ % c * S_, n_ // c * S_)) for n_, i in enumerate(I)]; o.save(f"{D}/pic/{k}.jpg", quality=80)
    print("PICTURES", {k: len(v) for k, v in rows.items()}, f"{s.got / 1e9:.3f} GB", flush=True)
def case(D):   # the case is even, papyrus a weave: the grey's spread over 13 x 13 nodes (1 mm) under half of what 99 % of the strip's inner three quarters exceed, over .5 cm2 and more
    from scipy import ndimage as nd; from concurrent.futures import ThreadPoolExecutor; h, w = dims(D); J = json.load(open(D + "/scan.json")); c, m, G = layer(D, "sct.u8"), layer(D, "smax.u8"), layer(D, "g.u8"); W = 4096
    def rough(a):
        s = slice(max(a - 8, 0), min(a + W + 8, w)); x = np.asarray(c[:, s]).astype("f4"); k = (np.asarray(G[:, s]) > 0) & (np.asarray(m[:, s]) > 0); u = lambda q: nd.uniform_filter(q.astype("f4"), 13); n = np.maximum(u(k), .02); b = u(x * k) / n; q = np.sqrt(np.maximum(u(x * x * k) / n - b * b, 0)); q[~k | (n < .4)] = np.nan; e = slice(a - s.start, a - s.start + min(W, w - a)); return q[:, e], b[:, e]
    I = range(0, max(3 * w // 4 - W, 1), W); pap = []
    for a in np.random.default_rng(3).choice(I, min(12, len(I)), False): q, b = (e[:, :max(3 * w // 4 - int(a), 1)] for e in rough(int(a))); pap.append(q[np.isfinite(q) & (b > J["half"])][::7])
    pap = np.concatenate(pap); q = before(D, "case.json"); T = json.load(open(q))["bound"] if q else .5 * float(np.quantile(pap, .01))
    def even(a): q, b = rough(a); e = np.isfinite(q) & (q < T) & (b > J["half"]); return a, nd.binary_opening(e, iterations=6)
    with ThreadPoolExecutor(min(NT, 8)) as p: E = np.concatenate([e for _, e in p.map(even, range(0, w, W))], 1)
    n4 = np.zeros((-(-h // 4), -(-w // 4)), bool); y, x = np.nonzero(E); n4[y // 4, x // 4] = True; l, k = nd.label(n4, np.ones((3, 3))); z = np.bincount(l[y // 4, x // 4], minlength=k + 1); um = json.load(open(D + "/strip.json"))["um"]; ok = z * (8 * um * 1e-4) ** 2 > .5; ok[0] = False; ke = ok[l[y // 4, x // 4]]; y, x = y[ke], x[ke]
    F = np.zeros((h, w), bool); F[y, x] = True; r = dict(papyrus_middle=float(np.median(pap)), bound=T, even_nodes=len(y)); n4[:] = False; n4[y // 4, x // 4] = True
    if len(y):   # from these on, joined ground whose spread stays under what 99 % of the papyrus exceeds, and all of every such 1 mm square: the case's rim, where a square reaches over an edge or a tear
        def loose(a): q, b = rough(a); return np.isfinite(q) & (q < 2 * T) & (b > J["half"])
        L = np.zeros_like(n4)
        def cells(a): e = loose(a).astype("f4"); e = np.pad(e, ((0, -h % 4), (0, -e.shape[1] % 4))); L[:, a // 4:(a + W) // 4] = e.reshape(e.shape[0] // 4, 4, -1, 4).mean((1, 3)) > .5
        with ThreadPoolExecutor(min(NT, 8)) as p: list(p.map(cells, range(0, w, W)))
        l, k = nd.label(nd.binary_opening(L, np.ones((3, 3))) | n4, np.ones((3, 3))); on = np.zeros(k + 1, bool); on[np.unique(l[n4])] = True; on[0] = False; K = on[l]
        for a in np.unique(np.nonzero(K.any(0))[0] * 4 // W) * W: s = slice(max(a - W, 0), a + 2 * W); e = np.concatenate([loose(i) for i in range(s.start, min(s.stop, w), W)], 1) & np.repeat(np.repeat(K[:, s.start // 4:s.stop // 4], 4, 0), 4, 1)[:h, :min(s.stop, w) - s.start]; e = nd.maximum_filter(e, 13) & (np.asarray(G[:, s]) > 0) & (np.asarray(m[:, s]) > 0); F[:, a:a + W] |= e[:, a - s.start:a - s.start + W]
    r["nodes"] = int(F.sum()); print("CASE", r, flush=True); json.dump(r, open(D + "/case.json", "w")); return F * bits("CASE")
MORE = ("NOPAP", "TILT", "SLANT", "CASE")
def tidy(D, *E): [os.remove(f"{D}/{e}") for e in E if os.environ.get("GEOTIDY") and os.path.exists(f"{D}/{e}")]   # layers nobody asks for again
def match(D): F = matter(D) | case(D); m = layer(D, "more.u8", "u1", (), "w+"); m[:] = sum(((F & bits(k)) != 0).astype("u1") << i for i, k in enumerate(MORE)); m.flush(); tidy(D, *(e + "." + ("i8" if t == "i1" else "u8") for e, t in SC.items() if e != "sct"))
def again(D, old):   # after `prep`: a strip judged before is judged anew without reading the scan: what came from the scan is taken from its old imp.u32.zst
    import zstandard; assert not os.path.exists(D + "/like.txt") or open(D + "/like.txt").read().strip(), D; F = np.frombuffer(zstandard.ZstdDecompressor().stream_reader(open(old + "/imp.u32.zst", "rb")).read(), "<u4").reshape(dims(D)); m = layer(D, "more.u8", "u1", (), "w+"); m[:] = sum(((F & bits(k)) != 0).astype("u1") << i for i, k in enumerate(MORE)); m.flush()
    for e in ("scan.json", "thick.json", "slant.json", "case.json", "points.json", "thick.f4"): open(f"{D}/{e}", "wb").write(open(f"{old}/{e}", "rb").read())
    print("AGAIN: the scan's part from", old, flush=True)
def table(D, n=20):
    from scipy import ndimage as nd; h, w = dims(D); u = D + "/imp.u32"; F = (np.fromfile(u, "<u4") if os.path.exists(u) else np.fromfile(D + "/impossible.u32", "<u4") & np.uint32(0x5fff)).reshape(h, w); G = np.asarray(layer(D, "g.u8")); X = layer(D, "xyz.i4", "<i4", (3,)); um = json.load(open(D + "/strip.json"))["um"] if os.path.exists(D + "/strip.json") else 9.362; cm = (8 * um * 1e-4) ** 2; R = {}; big = []
    if os.path.exists(D + "/scan.json"):
        if not os.path.exists(D + "/more.u8"): match(D)
        m = np.asarray(layer(D, "more.u8"))
        for i, k in enumerate(MORE): F |= (m >> i & 1) * bits(k)
    if os.path.exists(D + "/flip.u8"): F |= np.asarray(layer(D, "flip.u8")) * bits("FLIP")
    if os.path.exists(D + "/left.u8"): F |= np.asarray(layer(D, "left.u8")) * bits("LEFT")
    os.path.exists(u) and os.remove(u); F.tofile(D + "/impossible.u32");   # imp.u32 is what geocheck.c found: bits 0 to 14 but LEFT
    I = np.uint32(sum(1 << b for b, i, _ in KINDS.values() if i)); area = {g: float((G == g).sum() * cm) for g in (3, 2, 1)}
    H4, W4 = -(-h // 4), -(-w // 4)
    def cells(m): c = np.zeros((H4 * 4, W4 * 4), "u1"); c[:h, :w] = m; return c.reshape(H4, 4, W4, 4).sum((1, 3), dtype="u1")   # a place: cells of 4 x 4 nodes that touch
    GB = {g: G == g for g in (3, 2, 1)}
    def one(k):   # a kind: its row of the table, its largest places
        m = (F & (I if k == "ALL" else bits(k))) != 0; big = []
        if not m.any(): return dict(places=0, cm2=0., trusted=0., likely=0., bridged=0.), big
        n4 = cells(m); l, c = nd.label(n4, np.ones((3, 3))); p, q = np.nonzero(n4); z = np.bincount(l[p, q], n4[p, q], c + 1); hi = np.bincount(l[p, q], cells(m & (G >= 2))[p, q], c + 1); hi[0] = 0
        r = dict(places=int(c), cm2=float(m.sum() * cm), **{e: float((m & GB[g]).sum() * cm) for e, g in (("trusted", 3), ("likely", 2), ("bridged", 1))})
        if k != "ALL":
            sl = nd.find_objects(l)
            for i in np.argsort(-hi - 1e-3 * z)[:n]:
                if i and z[i]: s = tuple(slice(e.start * 4, e.stop * 4) for e in sl[i - 1]); y, x = np.nonzero(m[s] & np.repeat(np.repeat(l[sl[i - 1]] == i, 4, 0), 4, 1)[:m[s].shape[0], :m[s].shape[1]]); p = np.asarray(X[s])[y, x] / 16.; big.append([k, int(z[i]), int(hi[i]), s[0].start, min(s[0].stop, h), s[1].start, min(s[1].stop, w), *np.stack([p.min(0), p.max(0)], 1).ravel().round().astype(int)])
        return r, big
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(int(os.environ.get("TABLES", 4))) as p_:   # each holds some five bytes a node
        for k, (r, b_) in zip([*KINDS, "ALL"], p_.map(one, [*KINDS, "ALL"])): R[k] = r; big += b_
    import zstandard; os.makedirs(D + "/marks", exist_ok=True); k_ = np.zeros((h, w), "u1")   # one value a node, packed as the map's own layers: which kind (0 none, 1 + its bit; of several the gravest), and pressed (1)
    for k in GRAVE[::-1]: k_[(F & bits(k)) != 0] = 1 + KINDS[k][0]
    z_ = lambda a: zstandard.ZstdCompressor(level=6, threads=min(NT, 8)).compress(a.tobytes()); open(D + "/marks/impossible.u8.zst", "wb").write(z_(k_)); open(D + "/marks/pressed.u8.zst", "wb").write(z_(((F & bits("PRESSED")) != 0).astype("u1"))); json.dump(dict(h=h, w=w, read="np.frombuffer(zstandard.ZstdDecompressor().decompress(open(F, 'rb').read(), max_output_size=h * w), 'u1').reshape(h, w)", impossible={str(1 + b): [n_, t_] for n_, (b, i, t_) in KINDS.items() if i}, pressed={"1": KINDS["PRESSED"][2]}), open(D + "/marks/marks.json", "w"), indent=1); del k_
    open(D + "/boxes.tsv", "w").write("kind\tnodes\ton_trusted_or_likely\trow0\trow1\tcolumn0\tcolumn1\tz0\tz1\ty0\ty1\tx0\tx1\n" + "".join("\t".join(map(str, b)) + "\n" for b in big)); json.dump(dict(area=area, kinds=R), open(D + "/table.json", "w"), indent=1)
    print(f"{'kind':9} {'places':>8} {'cm2':>9} {'trusted':>9} {'likely':>9} {'bridged':>9}   (whole strip: trusted {area[3]:.0f}, likely {area[2]:.0f}, bridged {area[1]:.0f} cm2)")
    for k, r in R.items(): print(f"{k:9} {r['places']:8} {r['cm2']:9.2f} {r['trusted']:9.2f} {r['likely']:9.2f} {r['bridged']:9.2f}   {'' if k == 'ALL' else KINDS[k][2] if KINDS[k][1] else '(noted, not impossible) ' + KINDS[k][2]}")
    return R
def versus(A, B, cut="0"):   # two folders with table.json, before and after, the same settings; cut: cm2 cut out on purpose
    a, b = (json.load(open(x + "/table.json")) for x in (A, B)); G = (("trusted", "3"), ("likely", "2"), ("bridged", "1")); row = lambda n, f: print(f"| {n} | " + " | ".join(f"{f(a, *g):,.1f} | {f(b, *g):,.1f}" for g in G) + " |")
    print("| cm2 | " + " | ".join(f"{g} before | after" for g, _ in G) + " |\n|" + "---|" * 7); row("all ground", lambda t, g, k: t["area"][k]); row("**impossible**", lambda t, g, k: t["kinds"]["ALL"][g]); row("not impossible", lambda t, g, k: t["area"][k] - t["kinds"]["ALL"][g])
    for K, on in ((k, KINDS[k][1]) for k in KINDS): row(K + ("" if on else " (noted)"), lambda t, g, k: t["kinds"].get(K, {}).get(g, 0.))
    S = lambda t, f: sum(f(t, *g) for g in G[:2]); bad = [S(t, lambda t, g, k: t["kinds"]["ALL"][g]) for t in (a, b)]; kept = [S(t, lambda t, g, k: t["area"][k] - t["kinds"]["ALL"][g]) for t in (a, b)]
    print(f"\ntrusted and likely: impossible {bad[0]:,.1f} -> {bad[1]:,.1f} cm2, not impossible {kept[0]:,.1f} -> {kept[1]:,.1f} cm2, cut on purpose {float(cut):,.1f}: the mend " + ("counts" if bad[1] < bad[0] and kept[1] >= kept[0] - float(cut) else "does not count"))
if __name__ == "__main__":
    c = sys.argv[1]
    if "NTWIDE" in os.environ and len(sys.argv) > 2 and os.path.exists(sys.argv[2] + "/dim.txt") and dims(sys.argv[2])[1] > 30000: NT = min(64, int(os.environ["NTWIDE"]))   # a whole strip's last look, where the stretches (NT) are through and the machine is free
    if c == "prep": prep(*sys.argv[2:6])
    elif c == "geo": geo(sys.argv[2])
    elif c == "again": again(*sys.argv[2:4])
    elif c == "versus": versus(*sys.argv[2:5])
    elif c == "flat": flat(*sys.argv[2:4])
    elif c in ("scan", "thick", "left", "match", "table", "totals", "points", "pictures"): globals()[c](sys.argv[2], **(dict(only=sys.argv[3:]) if c == "pictures" else {}))
    elif c == "all": D = sys.argv[2]; prep(D, sys.argv[3]); scan(D); [f(D) for f in (thick, match, points, geo, left, table, totals, pictures)]
