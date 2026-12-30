"""quick.py CKPT SURFACE OUT [--views 4] [--cols A:B] [--side auto|+n|-n] [--above Z] [--leave A:B,C:D] [--stage fetch|read] [--ahead 1] [--jobs N] [--lines 32] [--net-file NAME] [--strip FILE] [--reader PID] [--grades GRID]     a whole laid strip read with our own small ink net (docs/flat-ink.md), straight from the scan.
CKPT: the net (.nwc). SURFACE: the unwrap's public folder, PHercNNNN/segments/UNWRAP (its map/unroll.map.* and strip.json are read), or a folder here with GRID.xyz.f4, .g.u8, .grit.u8, .txt (tools/bench/p3/mappack.py unpack) and strip.json.
--cols: only so many cm along the strip, from the core. --side: which side of the strip the written face looks to (auto: strip.json's "core"). --above: only ground from this height of the scan on (a prize papyrus' part above the bar; its maps must be called RESERVED).
OUT/map.u8.zst: a byte a pixel of 9.362 um, 0 not read, else p = (value - 1) / 252 in 64 steps (load() below reads it), row 0 the strip's upper edge as the surface has it, column 0 at the core; OUT/map.json: size, net, scan; OUT/overview.jpg, OUT/pictures: 50 cm each, as the readers' pictures; OUT/times.txt.
--reader PID: `flat2d whole` still runs on OUT and only this program has died: go on with it (OUT/plan must be whole).
--strip: a strip.json from here, for an older strip whose folder has none (scan, um, core, z_along_rows).
--leave: centimetres from the core that are left out over the whole height, as if nothing were there (ground kept as a last test).
--grades GRID: keep answers only where GRID.g.u8 and GRID.grit.u8 allow it, a later version of the grades of the same nodes; with --reader the swaths read before are cut to them too. What they grade up is not read again.
--stage fetch: only bring the nodes and the scan's chunks (to run ahead of the card); --stage read: the rest.
--ahead 1: reading and fetching at once, the requests planned over the whole strip as --stage fetch does it (chunks that later swaths need come along in the same request: fewer, larger ones), not swath by swath. PHerc0172, 115 GB of scan: read 49 minutes after the first byte.
Its maps are its own: never blended with V3, V4 and Studio or with V5, never labels, never in their place.
How: `flat2d plan` says which chunks of the scan each swath of 7.7 cm needs; each is fetched once, swath after swath, many lines at a time, into OUT/ct; `flat2d whole` cuts and reads a swath as soon as its chunks are there. Nothing is packed in between."""
import glob, hashlib, json, os, shutil, struct, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, zstandard as zs
H = os.path.dirname(os.path.abspath(__file__)); R = H + "/../.."; sys.path[:0] = [H, R + "/tools/atlas", R + "/tools", R + "/tools/rent"]
import ct
NET = "12/18,36,72,108,144,144/1,2,2,3,2,1"; NAME = "ink2d-small-2.8m"; F2 = R + "/out/flat2d" + (".exe" if os.name == "nt" else ""); UM = 9.362
WAY = ("each view reads the whole ground with windows of 256 pixels {hop} apart; the views' logits are averaged", "blended views: four views (as it is, upside down, mirrored, both), each with windows of 256 pixels {hop} apart, their grids half a window beside one another, all logits summed under one Hann hat. Against four full views (windows 128 apart) on 121 cm2 of PHerc0846A: correlation .996")
def grid(u, G, ex):
    """the strip's nodes out of map/unroll.map.* of a public surface: only the parts that are asked for, by byte ranges"""
    P = [l.split("\t") for l in ct.fetch(u + "/files.tsv").decode().splitlines()]; P = [(p, int(n)) for p, n, *_ in P[1:] if p.startswith("map/unroll.map")]; P.sort(); at = np.r_[0, np.cumsum([n for _, n in P])]
    def part(a, b):   # bytes a .. b of the whole
        o = b""
        for (p, n), s in zip(P, at):
            x, y = max(a, s), min(b, s + n)
            if x < y: o += ct.fetch(f"{u}/{p}", f"{x - s}-{y - s - 1}", int(y - x))
        return o
    h = part(0, 1 << 16); k = h.index(b"\n") + 1; J = json.loads(h[:k]); hh, w = J["h"], J["w"]; un = lambda b: np.frombuffer(zs.ZstdDecompressor().decompress(b, max_output_size=1 << 31), "u1"); a = k + np.r_[0, np.cumsum(J["xyz"])]; M = np.memmap(G + ".xyz.f4", "f4", "w+", shape=(hh, w, 3)); open(G + ".txt", "w").write(J["txt"])
    def block(i): q = un(part(int(a[i]), int(a[i + 1]))).reshape(4, -1).T.copy().view("<i4").reshape(hh, -1, 3); q = np.cumsum(np.cumsum(q, 0, dtype="i4"), 1, dtype="i4"); o = np.where((q != 0).any(2, keepdims=True), q / J["scale"], np.nan); M[:, i * J["block"]:i * J["block"] + q.shape[1]] = o
    e = int(a[-1]); S = {}
    for m, n in J["maps"].items(): S[m] = (e, e + n); e += n
    with ThreadPoolExecutor(8) as x: list(x.map(block, range(len(J["xyz"])))); list(x.map(lambda m: open(f"{G}.{m}.u8", "wb").write(un(part(*S[m]))), [m for m in ex if m in S]))
    M.flush(); return hh, w
class Chunks:
    """the scan's packed chunks as files d/c/Z/Y/X, each fetched once; what lies between two that are asked for is kept too"""
    def __init__(s, u, d, lines): s.u, s.d = u, d; s.sh, s.n, s.N = ct.meta(u, d); assert s.n == 128, "chunks of 128 are read"; s.x = {}; s.have = set(); s.want = None; s.mu = threading.Lock(); i = max(1, lines // 4); s.ex = ThreadPoolExecutor(max(1, lines - i)); s.ix = ThreadPoolExecutor(i)   # (lines: connections in all; a server that is slow under many is everybody's)
    def index(s, k):
        with s.mu:
            if k not in s.x: s.x[k] = s.ix.submit(lambda: ct.fetch(s.u + "/c/%d/%d/%d" % k, f"-{s.N ** 3 * 16 + 4}", s.N ** 3 * 16 + 4))
            return s.x[k]
    def one(s, k, g):
        if all(os.path.exists(f"{s.d}/c/%d/%d/%d" % c) for *_, c in g): return   # (another program fetches into the same folder)
        a, e = g[0][0], g[-1][0] + g[-1][1]; b = ct.fetch(s.u + "/c/%d/%d/%d" % k, f"{a}-{e - 1}", e - a)
        for o, l, c in g: f = f"{s.d}/c/%d/%d/%d" % c; os.makedirs(os.path.dirname(f), exist_ok=True); t = f"{f}.{os.getpid()}"; open(t, "wb").write(b[o - a:o - a + l]); os.replace(t, f)
    def ask(s, K):
        """futures for the chunks K [n, 3] that are not there yet"""
        S = {}
        for c in map(tuple, K.tolist()):
            if c in s.have: continue
            s.have.add(c)
            if not os.path.exists(f"{s.d}/c/%d/%d/%d" % c): S.setdefault(tuple(v // s.N for v in c), set()).add(c)
        F = []
        for k, x in [(k, s.index(k)) for k in S]:
            b = x.result()
            if b is None: continue
            I = np.frombuffer(b[:-4], "<u8").reshape(-1, 2); L = sorted((int(o), int(l), tuple(k[i] * s.N + int(v) for i, v in enumerate(np.unravel_index(j, (s.N,) * 3)))) for j, (o, l) in enumerate(I) if o != 2 ** 64 - 1); g = []; gap = []
            if s.want is not None:   # the whole plan is known: what later swaths need comes along where it lies near, so that a strip takes a few large requests and not one for each chunk
                G = []
                for r in L:
                    if r[2] not in S[k] and (r[2] in s.have or r[2] not in s.want): gap.append(r); continue
                    if G and r[0] + r[1] - G[-1][0][0] < 1 << 23 and sum(v[1] for v in gap) < 1 << 20: G[-1] += [v for v in gap if v[2] not in s.have] + [r]
                    else: G.append([r])
                    gap = []
                for g in G:
                    if any(r[2] in S[k] for r in g): s.have.update(r[2] for r in g); F.append(s.ex.submit(s.one, k, g))
                continue
            for r in L:
                if r[2] in S[k]:
                    if g and r[0] + r[1] - g[0][0] < 1 << 23: g += [v for v in gap if v[2] not in s.have] + [r]; s.have.update(v[2] for v in gap)
                    else:
                        if g: F.append(s.ex.submit(s.one, k, g))
                        g = [r]
                    gap = []
                elif g and sum(v[1] for v in gap) + r[1] < 1 << 20: gap.append(r)   # (a request waits a second for its first byte, as long as a megabyte takes; most of what lies between is needed later)
                elif g: F.append(s.ex.submit(s.one, k, g)); g = []; gap = []
            if g: F.append(s.ex.submit(s.one, k, g))
        return F
class Keep:
    """the finished swaths packed as they come, so that a strip of 20 GB needs neither the memory nor the disk: bands of 1,024 rows, 64 steps; the picture at half size; how much was read and marked"""
    B = 1024; L = np.array([0] + [1 + 4 * round(63 * (v - 1) / 254) for v in range(1, 256)], "u1")
    def __init__(s, raw, H, W, SW, grades=None): s.gr = grades; s.raw, s.H, s.W, s.sw, s.n = raw, H, W, SW, -(-W // SW); s.z = {}; s.hist = np.zeros(256, "i8"); s.V = np.zeros((H // 2, W // 2), "u1"); s.ex = ThreadPoolExecutor(8)
    def graded(s, m, k):
        """nothing is kept where one of the four nodes round a pixel is of a grade under 2, or grit, in the grades given apart (--grades)"""
        G, T, step = s.gr; h, w = G.shape; i = np.minimum((np.arange(m.shape[0]) / step).astype("i8"), h - 2); j = np.minimum(((k * s.sw + np.arange(m.shape[1])) / step).astype("i8"), w - 2); a, b = j[0], j[-1] + 2
        q = (G[:, a:b] >= 2) & (T[:, a:b] == 0); q = q[:-1, :-1] & q[1:, :-1] & q[:-1, 1:] & q[1:, 1:]; bad = ~q[i][:, j - a]; n = int(((m > 0) & bad).sum()); m[bad] = 0; return n
    def swath(s, k):
        import strippic as sp
        if os.path.exists(q := f"{s.raw}/packed-{k:05d}"):   # packed by a program that has died since
            b = open(q, "rb").read(); i = b.index(b"\n") + 1; J = json.loads(b[:i]); x = k * s.sw // 2
            if s.gr:   # (read with other grades: opened again)
                m = []
                for l in J["bytes"]: m.append(np.frombuffer(zs.ZstdDecompressor().decompress(b[i:i + l], max_output_size=1 << 31), "u1").reshape(-1, min(s.sw, s.W - k * s.sw))); i += l
                return s.pack(np.concatenate(m), k, q)
            s.hist += np.array(J["hist"])
            for r, l in zip(range(0, s.H, s.B), J["bytes"]): s.z[r, k] = b[i:i + l]; i += l
            v = np.frombuffer(zs.ZstdDecompressor().decompress(b[i:], max_output_size=1 << 31), "u1").reshape(s.V.shape[0], -1); s.V[:, x:x + v.shape[1]] = v; return
        f = f"{s.raw}/strip-{k * s.sw}-0-{s.H}-{s.sw}.u8"; s.pack(np.fromfile(f, "u1").reshape(s.H, s.sw)[:, :s.W - k * s.sw], k, q); os.remove(f)
    def pack(s, m, k, q):
        import strippic as sp
        h0 = s.hist.copy(); x = k * s.sw // 2; s.gr and s.graded(m, k)
        def band(r): c = m[r:r + s.B]; h = np.bincount(c.ravel(), minlength=256); d = c[:c.shape[0] // 2 * 2, :c.shape[1] // 2 * 2]; v = sp.half(d, d > 0) if d.size else d; s.V[r // 2:r // 2 + v.shape[0], x:x + v.shape[1]] = v; return h, bytes(bytearray(zs.ZstdCompressor(3).compress(np.ascontiguousarray(s.L[c]))))   # (a copy of the right size: the packer cuts its 8 MB down where they lie, and the holes between them took 30 GB on a long strip)
        for r, (h, b) in zip(range(0, s.H, s.B), s.ex.map(band, range(0, s.H, s.B))): s.hist += h; s.z[r, k] = b
        with open(q + ".t", "wb") as o:
            z = [s.z[r, k] for r in range(0, s.H, s.B)]; o.write(json.dumps(dict(hist=(s.hist - h0).tolist(), bytes=[len(b) for b in z])).encode() + b"\n"); [o.write(b) for b in z]; o.write(zs.ZstdCompressor(1).compress(np.ascontiguousarray(s.V[:, x:x + s.sw // 2])))
        os.replace(q + ".t", q)
    def write(s, f):
        """a zstd frame for each band; -> [first row, rows, where it begins, its bytes]"""
        def one(r):
            c = min(s.B, s.H - r); o = np.empty((c, s.W), "u1")   # (each piece straight into its place: six bands at a time of 1.1 GB each on a long strip)
            for k in range(s.n): o[:, k * s.sw:(k + 1) * s.sw] = np.frombuffer(zs.ZstdDecompressor().decompress(s.z.pop((r, k)), max_output_size=1 << 31), "u1").reshape(c, -1)
            return zs.ZstdCompressor(9).compress(o)
        F = []; at = 0
        with open(f + ".t", "wb") as o, ThreadPoolExecutor(6) as e:
            for r, b in zip(range(0, s.H, s.B), e.map(one, range(0, s.H, s.B))): o.write(b); F.append([r, min(s.B, s.H - r), at, len(b)]); at += len(b)
        os.replace(f + ".t", f); return F
def load(d, a=0, b=None):
    """rows a .. b of the map in folder d"""
    J = json.load(open(d + "/map.json")); b = min(b or J["rows"], J["rows"]); f = open(d + "/map.u8.zst", "rb"); o = np.empty((b - a, J["columns"]), "u1")   # (written into its place: a map may take 13 GB)
    for r, n, at, l in J["frames"]:
        if r < b and r + n > a: f.seek(at); o[max(r, a) - a:min(r + n, b) - a] = np.frombuffer(zs.ZstdDecompressor().decompress(f.read(l), max_output_size=n * J["columns"]), "u1").reshape(n, -1)[max(0, a - r):b - r]
    return o
def pictures(V, S, out):
    """as the readers' pictures of a strip (tools/atlas/strippic.py): half size, 50 cm each, 1 cm shared, as seen from the core, ink dark; and book()'s overview"""
    import strippic as sp; from PIL import Image
    os.makedirs(out + "/pictures", exist_ok=True); cm = UM * 2e-4; w = V.shape[1]; say = {"falling": "falls", "rising": "grows"}.get(S.get("z_along_rows"), ""); foot = "The side that faces the core, seen from the core (no mirror image)" + (f"; z {say} downwards" if say else "") + f". {NAME}, a quick look"
    def one(i): b = w - round(49 * i / cm); a = max(0, b - round(50 / cm)); v = V[:, a:b]; (v > 0).any() and sp.frame(np.ascontiguousarray(sp.soft(v)[:, ::-1]), a * cm, b * cm, 1.0, True, foot=foot).save(f"{out}/pictures/ink-{i:03d}.jpg", quality=85)
    with ThreadPoolExecutor(max(1, min(6, int(1.2e9 / (V.shape[0] * 50 / cm))))) as x: list(x.map(one, range(int(np.ceil(w * cm / 49)))))   # (a high strip's pictures take 3 GB each)
    book(V, out)
def book(V, out, k=9, wide=7800):
    """overview.jpg: the whole strip at 169 um a pixel in lines under one another, to be read like a book: the outer end at the top left, the core at the bottom right"""
    import strippic as sp; from PIL import Image
    G = []; w = V.shape[1] // k * k
    for r in range(0, V.shape[0] // k * k, k): v = V[r:r + k, :w].reshape(k, -1, k); n = (v > 0).sum((0, 2)); G.append(np.where(n > 0, np.clip(np.rint(v.sum((0, 2), dtype="u4") / np.maximum(n, 1)), 1, 255), 0))
    G = sp.soft(np.array(G))[:, ::-1]; n = max(1, -(-G.shape[1] // wide)); O = np.full((n * (G.shape[0] + 24) - 24, min(wide, G.shape[1])), 255, "u1")
    for i in range(n): g = G[:, i * wide:(i + 1) * wide]; O[i * (G.shape[0] + 24):][:G.shape[0], :g.shape[1]] = g
    Image.fromarray(O).save(out + "/overview.jpg", quality=88)
class Running:   # a program that was begun by another: poll and wait as subprocess has them (0: one that has ended well)
    def __init__(s, pid): s.pid = pid
    def poll(s):
        if not s.pid: return 0
        try: return 0 if open(f"/proc/{s.pid}/stat").read().rsplit(")", 1)[1].split()[0] == "Z" else None
        except OSError: return 0
    def wait(s):
        while s.poll() is None: time.sleep(.2)
        return 0
def main():
    a = sys.argv[1:]; opt = {}
    while any(v.startswith("--") for v in a): i = next(i for i, v in enumerate(a) if v.startswith("--")); opt[a[i][2:]] = a[i + 1]; del a[i:i + 2]
    ck, sf, out = a; hop = int(opt.get("hop", "256" if opt.get("views", "4") == "4" else "128")); SW = 8192 // hop * hop; out = os.path.abspath(out); J = int(opt.get("jobs", os.cpu_count() or 8)); t0 = time.time(); os.makedirs(out + "/raw", exist_ok=True); say = lambda *v: print(f"{time.time() - t0:7.1f} s ", *v, flush=True); "reader" in opt or [os.remove(f) for f in glob.glob(out + "/raw/*")]
    if os.path.isdir(sf): S = json.load(open(sf + "/strip.json")); G = glob.glob(sf + "/*.xyz.f4")[0][:-7]; h, w = map(int, open(G + ".txt").read().split()[:2])
    else:
        sf = ct.ASH + sf.rstrip("/").replace(ct.ASH, ""); G = out + "/grid"
        if not os.path.exists(out + "/strip.json"): b = open(opt["strip"], "rb").read() if "strip" in opt else ct.fetch(sf + "/strip.json"); grid(sf, G, ("g", "grit")); open(out + "/strip.json", "wb").write(b)
        S = json.load(open(out + "/strip.json")); h, w = map(int, open(G + ".txt").read().split()[:2])
    um = float(S["um"]); nd = 8; left = [[float(c) for c in v.split(":")] for v in opt.get("leave", "").split(",") if v]
    if left:
        g = np.memmap(G + ".g.u8", "u1", "r+", shape=(h, w))
        for c0, c1 in left: g[:, max(0, int(c0 * 1e4 / (nd * um))):int(np.ceil(c1 * 1e4 / (nd * um))) + 1] = 0
        g.flush()
    u = ct.url(S["scan"]); side = opt.get("side", "auto"); side = S["core"] if side == "auto" else side
    if "cols" in opt:   # (a part of the strip: its columns alone, as a strip of their own)
        c = [max(0, min(w, round(float(v) * 1e4 / (nd * um)))) for v in opt["cols"].split(":")]; W = w; g = out + "/part"; np.memmap(G + ".xyz.f4", "f4", "r", shape=(h, W, 3))[:, c[0]:c[1]].tofile(g + ".xyz.f4"); [np.memmap(f"{G}.{e}.u8", "u1", "r", shape=(h, W))[:, c[0]:c[1]].tofile(f"{g}.{e}.u8") for e in ("g", "grit") if os.path.exists(f"{G}.{e}.u8")]; w = c[1] - c[0]; open(g + ".txt", "w").write(f"{h} {w}\n"); G = g
    ctd = opt.get("ct", out + "/ct"); C = Chunks(u, ctd, int(opt.get("lines", "32"))); A = ["--shape", ",".join(map(str, C.sh)), "--um", str(um), "--core", side, "--strip", str(SW), "--jobs", str(min(J, 64)), *(["--zmin", opt["above"]] if "above" in opt else [])]; say(f"nodes {h} x {w}, scan {C.sh}, {um} um, face to {side}")
    px = lambda k: int((k - 1) * nd * um / UM + 1e-6) + 1; n = -(-px(w) // SW); att = "reader" in opt; pl = Running(0) if att else subprocess.Popen([F2, "plan", G, out + "/plan", *A], stdout=subprocess.DEVNULL); rd = Running(int(opt["reader"])) if att else subprocess.Popen(["true"] if opt.get("stage") == "fetch" else [F2, "whole", ck, G, out + "/raw", "--net", NET, "--logit", "1", "--views", opt.get("views", "4"), "--ct", ctd, "--batch", opt.get("batch", "32"), "--hop", str(hop), *A], stdout=open(out + "/read.log", "w"), stderr=subprocess.STDOUT)
    while not os.path.exists(out + "/plan") and pl.poll() is None: time.sleep(.05)
    p = open(out + "/plan", "rb"); Q = []; P = []; T1 = []
    def need(m):
        b = b""
        while len(b) < m:
            b += p.read(m - len(b))
            if len(b) < m:
                if pl.poll() not in (None, 0): raise SystemExit("flat2d plan failed")
                time.sleep(.02)
        return b
    def stops(f):   # what a thread cannot do ends the reader too
        try: f()
        except BaseException as e: print("fetching failed:", e, flush=True); T1.append(None); open(out + "/raw/stop", "w").close()
    def ask():
        ahead = opt.get("stage") == "fetch" or "ahead" in opt
        for k in range(n): m = struct.unpack("<i", need(4))[0]; K = np.frombuffer(need(12 * m), "<i4").reshape(-1, 3); P.append(K); ahead or Q.append(C.ask(K))
        if ahead: C.want = set(map(tuple, np.unique(np.concatenate(P), axis=0).tolist())); C.have = {c for c in C.want if os.path.exists(f"{ctd}/c/%d/%d/%d" % c)}; [Q.append(C.ask(K)) for K in P]
        pl.wait()
    def wait():   # a swath is told ready when all it asked for, and all before it, is there
        for k in range(n):
            while len(Q) <= k and not T1: time.sleep(.01)
            for f in Q[k]: f.result()
            Q[k] = None; open(f"{out}/raw/go-{k:05d}", "w").close()
        T1.append(time.time()); say(f"scan fetched: {len(C.have)} chunks, {ct.GOT[1] / 1e9:.2f} GB with the nodes")
    th = [threading.Thread(target=stops, args=(f,)) for f in (ask, wait)]; [t.start() for t in th]
    if opt.get("stage") == "fetch":
        [t.join() for t in th]
        if T1[0] is None: raise SystemExit("not fetched")
        json.dump([T1[0] - t0, ct.GOT[1]], open(out + "/fetched", "w")); return
    used = [None, 0]
    def tidy(k):   # the chunks that no later swath needs go when the disk fills up: a long strip's scan and its unpacked swaths do not fit on it together
        if "ct" in opt or opt.get("keep") == "1" or len(P) < n or shutil.disk_usage(out).free > 3e10: return
        if used[0] is None: A = np.concatenate(P); u, i = np.unique(A[::-1], axis=0, return_index=True); used[0] = u, np.repeat(np.arange(n), [len(x) for x in P])[::-1][i]
        u, last = used[0]
        for c in u[(last >= used[1]) & (last <= k)].tolist():
            f = f"{ctd}/c/%d/%d/%d" % tuple(c)
            if os.path.exists(f): os.remove(f)
        used[1] = k + 1
    b0 = json.load(open(out + "/fetched")) if os.path.exists(out + "/fetched") else [0, 0]; ct.GOT[1] += b0[1]
    H_ = px(h); W_ = px(w);   # (as flat2d counts them: 1833 x 8 x 9.362 / 9.362 is a hair under 14664 here)
    gr = [np.memmap(f"{opt['grades']}.{e}.u8", "u1", "r", shape=(h, w)) for e in ("g", "grit")] + [nd * um / UM] if "grades" in opt else None; K = Keep(out + "/raw", H_, W_, SW, gr)
    for k in range(n):
        there = lambda: os.path.exists(f"{out}/raw/strip-{k * SW}-0-{H_}-{SW}.u8") or os.path.exists(f"{out}/raw/packed-{k:05d}")
        while not there():
            if rd.poll() is not None and not there(): break
            time.sleep(.1)
        else: K.swath(k); tidy(k); continue
        rd.wait(); raise SystemExit(f"swath {k} is not there: " + open(out + "/read.log").read()[-500:])
    if rd.wait(): raise SystemExit("flat2d failed: " + open(out + "/read.log").read()[-500:])
    [t.join() for t in th]; t1 = T1[0]; t2 = time.time(); say(open(out + "/read.log").read().splitlines()[-1])
    zr = []; zz = np.memmap(G + ".xyz.f4", "f4", "r", shape=(h, w, 3))[::4, ::4, 0] * 2 - .5; zz = zz[(np.memmap(G + ".g.u8", "u1", "r", shape=(h, w))[::4, ::4] >= 2) & (zz >= float(opt.get("above", "-1")))]; zr = [round(float(zz.min())), round(float(zz.max()))] if zz.size else []
    px = int(K.hist[1:].sum()); c2 = px * (UM * 1e-4) ** 2; ink = float(K.hist[129:].sum()) / max(1, px); sha = hashlib.sha256(open(ck, "rb").read()).hexdigest()
    fr = K.write(out + "/map.u8.zst")
    json.dump(dict(scroll=S.get("scroll"), surface=sf.replace(ct.ASH, ""), scan=S["scan"], scan_voxel_um=um, rows=H_, columns=W_, pixel_um=UM, form="u8, row after row: 0 not read, else p = (value - 1) / 252, in 64 steps; zstd, a frame for each 1,024 rows (frames: first row, rows, first byte, bytes), all of them one after another are the whole map", frames=fr, row_0="the strip's upper edge as the surface has it", column_0="at the core" if "cols" not in opt else f"{opt['cols'].split(':')[0]} cm from the core", cm2=round(c2, 1), z_of_the_ground_read=zr, **({"left_out_cm_from_the_core": left, "left_out_because": "kept as a last test"} if left else {}), share_over_half=round(ink, 5),
        net=NAME, net_file=opt.get("net-file", os.path.basename(ck)), net_sha256=sha, step=200000, views=int(opt.get("views", "4")), way=WAY[hop > 128 and opt.get("views", "4") == "4"].format(hop=hop), layers="17, 9.362 um apart, the middle one on the surface, papyrus first", face_side=side, **({"above_z": float(opt["above"]), "RESERVED": "never for training"} if "above" in opt else {}), licence="CC BY-NC 4.0", note="a quick look; not in place of V3, V4 and Studio; never labels"), open(out + "/map.json", "w"), indent=1)
    if opt.get("pictures", "1") == "1": pictures(K.V, S, out)
    t3 = time.time(); w_ = f"{c2:.0f} cm2: nodes and scan there after {t1 - t0:.0f} s ({ct.GOT[1] / 1e9:.2f} GB{f", {b0[0]:.0f} s ahead" if b0[0] else ""}), read after {t2 - t0:.0f} s, map after {t3 - t0:.0f} s; {c2 / (t2 - t0):.2f} cm2 a second; over .5: {100 * ink:.2f} %"; open(out + "/times.txt", "w").write(w_ + "\n"); say(w_)
    if opt.get("keep") != "1": "ct" in opt or shutil.rmtree(ctd); shutil.rmtree(out + "/raw"); [os.remove(f) for f in glob.glob(out + "/part.*") + glob.glob(out + "/grid.*") + glob.glob(out + "/plan")]
if __name__ == "__main__": main()
