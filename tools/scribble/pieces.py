"""pieces.py: pieces of 1536 x 1536 pixels of 9.362 um for the scribble page (docs/labels.md), out of what is published of a strip (data/dense.tsv) and of its readers' maps; no strip and no map is fetched whole.
pieces.py pick NAME [FILES 16] [SEED 1]     map files by lot; in them the ground where the readers show strokes and disagree: WORK/pick-NAME.tsv, a line a place, best first, none on held-out ground, and WORK/pick-NAME.png
pieces.py look NAME K [..]                  or by eye: the published picture ink-K.jpg of 50 cm of the strip, made small, with the strip's rows and columns at its edges, red where nobody may draw: WORK/look-NAME-K.png. A piece is 192 nodes square on a scan of 9.362 um
pieces.py cut NAME ROW:COL [..] [--judge] [--keepct]   the pieces with their upper left corner at these nodes: WORK/raw/ID/{l0..l4.webp, p.png, nodes.npz} and WORK/raw/pieces.json
pieces.py judges                            the test pieces cut so far into data/painted-held.tsv and data/scribble-judges.tsv
pieces.py ask NAME ROW:COL [..] [--judge]   may these places be drawn on? says why not, the box of each in the scan, and the pieces cut already within 2.5 mm of it
WORK: $SCRIB (~/scribble). At most 6 connections and 4 processes (THREADS, JOBS).
l0 .. l4: the scan at five depths (means of 3 layers of 9.4 um, 28 um apart), l0 the deepest, l2 at the surface, l4 the nearest to the reader. p.png: V3, V4, Studio as red, green, blue, 0 not read. Both as one looks at the side that faces the core, so mirrored: strip column = left + 1535 - x.
nodes.npz: the strip's own nodes under the piece and round it (x: z y x in cells of 2 voxels, g, t: grades and grit; r, c: its first node), so that the way back (tools/atlas/painted.py) needs no other file of the strip."""
import glob, http.client, io, json, os, re, shutil, sys, time, urllib.error, urllib.request
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H + "/..", H + "/../atlas"]
W = os.environ.get("SCRIB", os.path.expanduser("~/scribble")); B = "https://dl.ash2txt.org/community-uploads/forrest/volcomp/"; T = 1536; KS = ("v3", "v4", "st"); LINES = "six lines with plain letters of our v3 strip"; TH, JOBS = int(os.environ.get("THREADS", 6)), int(os.environ.get("JOBS", 4)); PART = 1 << 28; MARGIN = 3000.
STRIPS = {l.split("\t")[0]: l.rstrip("\n").split("\t")[1:] for l in open(H + "/../../data/dense.tsv", encoding="utf8") if l.strip() and l[0] != "#"}
def get(u, a=None, n=None, none=False):
    for k in range(10):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python", **({"Range": f"bytes={a}-{a + n - 1}" if a is not None else f"bytes=-{n}"} if n else {})}), timeout=60) as r: b = r.read(); size = r.headers.get("Content-Range", "/0").split("/")[-1]
            if n and a is not None and len(b) != n and a + len(b) != int(size): raise OSError("short")
            return (b, int(size)) if n and a is None else b
        except urllib.error.HTTPError as e:
            if e.code in (403, 404) and none: return None
        except (OSError, http.client.HTTPException): pass
        time.sleep(1 + 2 * k)
    raise SystemExit("cannot read " + u)
def many(u, L, e):
    """ranges [(first, length)] of a file, in pieces of 4 MB side by side"""
    J = [[(a + k, min(1 << 22, n - k)) for k in range(0, n, 1 << 22)] for a, n in L]; F = [[e.submit(get, u, *q) for q in j] for j in J]; return [b"".join(f.result() for f in q) for q in F]
class Strip:
    """a published strip, read by ranges: X(nodes), G, grit; the maps' files; held-out ground"""
    def __init__(s, name):
        s.n = name; s.un, s.scan, lv, um, air, bar, leave = STRIPS[name]; s.um, s.air = float(um), int(air); s.leave = [(int(a), int(b or 1 << 30)) for a, b in (x.split(":") for x in leave.split(",") if leave != "-")]; s.bar = None if bar == "-" else int(bar); s.lv = int(lv)
        s.seg = f"{B}PHerc{name}/segments/{s.un}/"; s.ink = f"{B}PHerc{name}/representations/predictions/ink/reader-v3-v4-studio-{s.un}/maps/"; s.d = f"{W}/src/{name}"; os.makedirs(s.d, exist_ok=True); s.PX = 8 * s.um / 9.362; s.e = ThreadPoolExecutor(TH); s.C = {}
        J = s.file("head.json", lambda: get(s.seg + "map/unroll.map.00", 0, 65536).split(b"\n")[0]); s.J = json.loads(J); s.at = len(J) + 1; s.h, s.w = s.J["h"], s.J["w"]; o = s.at; s.off = {}
        for k, n in enumerate(s.J["xyz"]): s.off[k] = (o, n); o += n
        for k, n in s.J["maps"].items(): s.off[k] = (o, n); o += n
        s.G, s.T = s.layer("g"), s.layer("grit")
        w = s.file("wall.npz", lambda: get(s.seg + "wall.npz", none=True) or b""); s.wall = np.zeros((s.h, s.w), bool)
        if w:
            z = np.load(io.BytesIO(w)); from scipy import ndimage as ndi
            for k in ("wall", "air"): s.wall |= z[k] > 0 if k in z else False
            s.wall = ndi.binary_dilation(s.wall, np.ones((3, 3), bool), 3)
        s.held = s.holds(); s.K = {}
    def file(s, f, make):
        p = f"{s.d}/{f}"
        if not os.path.exists(p): b = make(); open(p + ".t", "wb").write(b); os.replace(p + ".t", p)
        return open(p, "rb").read()
    def raw(s, k):
        o, n = s.off[k]; L = []
        while n: q = min(n, PART - o % PART); L.append((o // PART, o % PART, q)); o += q; n -= q
        return b"".join(many(s.seg + "map/unroll.map.%02d" % f, [(a, q)], s.e)[0] for f, a, q in L)
    def layer(s, k):
        import zstandard
        if k not in s.off: return np.zeros((s.h, s.w), "u1")
        return np.frombuffer(zstandard.ZstdDecompressor().decompress(s.file(k + ".zst", lambda: s.raw(k)), max_output_size=1 << 31), "u1").reshape(s.h, s.w)
    def block(s, k):
        """columns 4096 k and on: z y x in cells of 2 voxels, nan where nothing is"""
        import zstandard
        if k not in s.C:
            if len(s.C) > 2: s.C.pop(next(iter(s.C)))
            q = np.frombuffer(zstandard.ZstdDecompressor().decompress(s.file(f"x{k}.zst", lambda: s.raw(k)), max_output_size=1 << 31), "u1").reshape(4, -1).T.copy().view("<i4").reshape(s.h, -1, 3); q = np.cumsum(np.cumsum(q, 0, dtype="i4"), 1, dtype="i4"); s.C[k] = np.where((q != 0).any(2, keepdims=True), q / s.J["scale"], np.nan).astype("f4")
        return s.C[k]
    def nodes(s, r0, r1, c0, c1):
        """[r0:r1, c0:c1] of the strip, nan and 0 beyond it"""
        x = np.full((r1 - r0, c1 - c0, 3), np.nan, "f4"); g = np.zeros(x.shape[:2], "u1"); t = np.zeros_like(g); a, b, c, d = max(r0, 0), min(r1, s.h), max(c0, 0), min(c1, s.w); q = np.s_[a - r0:b - r0, c - c0:d - c0]; g[q], t[q] = s.G[a:b, c:d], s.T[a:b, c:d]; t[q] |= s.wall[a:b, c:d]
        for k in range(c // s.J["block"], (d - 1) // s.J["block"] + 1): o = k * s.J["block"]; u, v = max(c, o), min(d, o + s.J["block"]); x[a - r0:b - r0, u - c0:v - c0] = s.block(k)[a:b, u - o:v - o]
        for p, e in s.leave: v = g[:, max(0, p - c0):max(0, e - c0)]; np.minimum(v, 1, out=v)
        return x, g, t
    def holds(s):
        """every box of the scan that nobody may draw on, its margin of 3 mm in it: the two tables of forbidden ground, the unwrap's own list, the flat slips, the dense volumes' list; and the height from which on nothing is open"""
        import forbid
        q = 2. ** s.lv; m = MARGIN / s.um; O = []; s.test = []; full = "PHerc" + s.n
        if s.n in ("1218", "0306B", "0343", "1451", "0332"): raise SystemExit(full + " is not drawn on")
        for f in (forbid.FILE, forbid.HELD):
            t = forbid.Table(f); y = [w for u, w in t.whole.get(full, []) if "ink" in u]
            if y: raise SystemExit(f"{full} is barred whole: {y}")
            if t.scans.get(s.scan[:14]) != full: raise SystemExit(f"{s.scan} of {full}: a scan nobody has looked at")
            O += [[*(lo / q - max(m, r / q)), *(hi / q + max(m, r / q))] for u, sc, lo, hi, r, why in t.box.get(s.scan[:14], []) if "ink" in u and LINES not in why]
            s.test += [[*(lo / q - max(m, r / q)), *(hi / q + max(m, r / q))] for u, sc, lo, hi, r, why in t.box.get(s.scan[:14], []) if "ink" in u and LINES in why]
        for f in ("never-train.tsv", "flat-slips.tsv"):
            L = [l.split("\t") for l in s.file(f, lambda: get(s.seg + f, none=True) or b"").decode().splitlines() if l and l[0] != "#"]
            for l in L[1:]:
                v = dict(zip(L[0], l)); a = 0 if f[0] == "f" else m
                if f[0] == "f" or "ink" in v["not_for"]: O.append([float(v[k]) - a for k in ("z0", "y0", "x0")] + [float(v[k]) + a for k in ("z1", "y1", "x1")])
        f = H + f"/../../data/dense-hold-{s.n}.json"; O += json.load(open(f)) if os.path.exists(f) else []; top = {"0211": 12002}.get(s.n)
        for l in open(H + "/../../data/judge-thirds.tsv", encoding="utf8"):
            if l.startswith(s.scan[:14]): top = int(l.split("\t")[1])
        if s.n == "0814": top = int(json.loads(get(f"{B}PHerc0814/volumes/{s.scan}/0/zarr.json"))["shape"][0] * 2 / 3 - m)   # (its upper third holds other nets' judges)
        if s.bar and not (top and top < s.bar - m + 1): raise SystemExit(full + ": no height under the reserved third is known")
        s.top = top; s.test = np.array(s.test, float).reshape(-1, 6); return np.array(O, float).reshape(-1, 6)
    def ask(s, r, c, n=None, judge=False):
        """why the piece of n x n nodes from r, c on may not be drawn on, or None. judge: a test piece may lie on the lines of PHerc0257 that are the 3D net's judge anyway (nothing drawn there is ever taught)"""
        n = n or int(np.ceil(T / s.PX)); x, g, t = s.nodes(r, r + n, c, c + n); x = x * 2 - .5; k = np.isfinite(x[..., 0]) & (g > 0)
        if not k.any(): return "nothing there"
        if s.top and x[k][:, 0].max() >= s.top: return "above z %d (%.0f)" % (s.top, x[k][:, 0].max())
        p = x[k]; lo, hi = p.min(0), p.max(0)
        q = s.held if judge else np.concatenate([s.held, s.test])
        for b in q[((q[:, :3] < hi) & (q[:, 3:] > lo)).all(1)]:
            if ((p >= b[:3]) & (p < b[3:])).all(1).any(): return "held-out ground " + " ".join("%.0f" % v for v in b)
        for l in open(H + "/../../data/painted-held.tsv", encoding="utf8"):
            if l.startswith(f"PHerc{s.n}-"):   # (these pieces lie on the same strip's rows and columns)
                a, b = (round(int(v) * 9.362 / s.um / 8) for v in l.split("\t")[0].split("-")[1:3]); m = MARGIN / s.um / 8
                if a - m < r + n and b - m < c + n and r < a + n + m and c < b + n + m: return "a painted judge " + l.split("\t")[0]
    def shut(s, r0, r1, c0, c1, k=8):
        """every k-th node of this part of the strip: may nobody draw there?"""
        a, b = -(-r0 // k) * k, -(-c0 // k) * k; x = np.concatenate([s.nodes(a, r1, c, min(c + 1024, c1))[0][::k, ::k] for c in range(b, c1, 1024)], 1) * 2 - .5; k = np.isfinite(x[..., 0]); p = x[k]; q = p[:, 0] >= (s.top or 1 << 30); o = np.zeros(k.shape, bool)
        L = np.concatenate([s.held, s.test])
        for y in L[((L[:, :3] < p.max(0)) & (L[:, 3:] > p.min(0))).all(1)]: q |= ((p >= y[:3]) & (p < y[3:])).all(1)
        o[k] = q; return a, b, o
    # the readers' maps
    def list(s): return [b.decode() for b in re.findall(rb'href="([^"/?]+\.parquet)"', s.file("maps.html", lambda: get(s.ink)))]
    def foot(s, f):
        """a map file as pyarrow sees it, only its foot fetched"""
        import pyarrow.parquet as pq
        if f not in s.K:
            b, n = get(s.ink + f, None, 1 << 16); s.K[f] = [np.zeros(n, "u1"), None]; s.K[f][0][-len(b):] = np.frombuffer(b, "u1"); s.K[f][1] = pq.ParquetFile(io.BytesIO(memoryview(s.K[f][0]))).metadata
        return s.K[f]
    def table(s, f, i, col):
        """columns of a row group, only they fetched"""
        import pyarrow.parquet as pq
        v, m = s.foot(f); g = m.row_group(i); L = []
        for j in range(g.num_columns):
            c = g.column(j)
            if c.path_in_schema in col: a = min(x for x in (c.dictionary_page_offset, c.data_page_offset) if x); L.append((a, c.total_compressed_size))
        M = [list(L[0])]
        for a, n in L[1:]:
            if a - M[-1][0] - M[-1][1] < 65536: M[-1][1] = a + n - M[-1][0]
            else: M.append([a, n])
        for (a, n), b in zip(M, many(s.ink + f, M, s.e)): v[a:a + n] = np.frombuffer(b, "u1")
        return pq.ParquetFile(io.BytesIO(memoryview(v))).read_row_group(i, columns=list(col)).to_pylist()
COLS = ("id", "z", "top", "left", "height", "width", "v3_core", "v4_core", "st_core")
def core(r): return np.stack([np.frombuffer(r[k + "_core"], "u1").reshape(r["height"], r["width"]) for k in KS], -1)
def rate(q):
    """how much a person can help on a piece of the maps [h, w, 3]: strokes that not all three readers see, beside some that they do"""
    from scipy import ndimage as ndi
    h, w = q.shape[0] // 4 * 4, q.shape[1] // 4 * 4; v = q[:h, :w].reshape(h // 4, 4, w // 4, 4, 3).astype("f4"); ok = (v > 0).all((1, 3, 4)); v = (v.mean((1, 3)) - 1) / 254; e = ok.mean()
    if e < .8: return None
    m = v.mean(-1); dark = ndi.uniform_filter(m, 107, mode="nearest") > .4; a = (v > .5) & ~dark[..., None]; U = a.any(-1); U = ndi.binary_opening(U, np.ones((2, 2))); l, n = ndi.label(U, np.ones((3, 3)))
    if not n: return None
    d = ndi.distance_transform_edt(U) * .0374; i = np.arange(1, n + 1); area = np.bincount(l.ravel(), minlength=n + 1)[1:] * .0374 ** 2; wide = ndi.maximum(d, l, i); s = np.r_[False, (area > .25) & (area < 12) & (wide < .45)][l]; full = ndi.binary_dilation(a.all(-1), np.ones((3, 3))); I = a.all(-1) & s; c = s & ~full
    return dict(cover=float(e), sure=float(I.sum() / ok.sum()), open=float(c.sum() / ok.sum()), rest=float((U & ~s).sum() / ok.sum()))
def pick(name, n=16, seed=1):
    import csv
    s = Strip(name); G = np.random.default_rng(20261228 + seed); F = s.list(); size = {r["box"]: int(r.get("pieces_here") or r.get("pieces") or 0) for r in csv.DictReader(io.StringIO(s.file("boxes.csv", lambda: get(s.ink[:-5] + "boxes.csv")).decode()))}; box = lambda f: f.rsplit("-", 1)[0]; zt = s.top or 1 << 30
    F = [f for f in F if size.get(box(f), 0) >= 40 and int(f.split("-z")[1][:5]) + 1536 < zt]; F = [F[i] for i in G.permutation(len(F))[:n]]; R = []; t0 = time.time()
    for f in F:
        for i in range(s.foot(f)[1].num_row_groups):
            for r in s.table(f, i, COLS):
                q = core(r); v = rate(q)
                if v: R.append(dict(r=int(r["id"].split("-r")[1][:4]), c=int(r["id"].split("-c")[1]), z=r["z"], **v, q=np.where((q > 0).all(-1), q.mean(-1), 0)[::4, ::4].astype("u1"), v3=q[::4, ::4]))
        s.K.pop(f); print("%4.0f s" % (time.time() - t0), f, len(R), flush=True)
    for r in R: r["score"] = min(r["sure"], .04) * min(r["open"], .08) / (r["sure"] + r["open"] + 2 * r["rest"] + 1e-4)
    R.sort(key=lambda r: -r["score"]); N = int(np.ceil(T / s.PX)); C = []; why = {}
    for r in R:
        a, b = max(0, min(r["r"] + 46 - N // 2, s.h - N)), max(0, min(r["c"] + 46 - N // 2, s.w - N))
        if any(abs(a - k["a"]) < 2 * N and abs(b - k["b"]) < 2 * N for k in C) or sum(abs(b - k["b"]) < 6 * N for k in C) > 1: continue
        y = s.ask(a, b, N)
        if y: why[y.split()[0]] = why.get(y.split()[0], 0) + 1; continue
        x, g, t = s.nodes(a, a + N, b, b + N); e = float(((g >= 2) & (t == 0)).mean())
        if e < .8: continue
        C.append({**r, "a": a, "b": b, "good": e})
        if len(C) == 12: break
    from PIL import Image, ImageDraw
    open(f"{W}/pick-{name}.tsv", "w").write("place\tz\tscore\tsure\topen\trest\tgood\n" + "".join("%d:%d\t%d\t%.4f\t%.3f\t%.3f\t%.3f\t%.2f\n" % (k["a"], k["b"], k["z"], k["score"], k["sure"], k["open"], k["rest"], k["good"]) for k in C)); im = Image.new("RGB", (4 * 380, 3 * 400), "white"); d = ImageDraw.Draw(im)
    for i, k in enumerate(C): v = k["v3"][:, ::-1]; Y, X = divmod(i, 4); im.paste(Image.fromarray(np.ascontiguousarray(v)).resize((368, 368)), (X * 380 + 4, Y * 400 + 24)); d.text((X * 380 + 6, Y * 400 + 6), "%d  %d:%d z%d sure %.3f open %.3f" % (i + 1, k["a"], k["b"], k["z"], k["sure"], k["open"]), fill="black")
    im.save(f"{W}/pick-{name}.png"); print(name, len(R), "pieces rated,", len(C), "places; refused:", why)
def look(name, K, f=6):
    from PIL import Image, ImageDraw
    Image.MAX_IMAGE_PIXELS = None; s = Strip(name); U = f"{s.seg}ink/reader-v3-v4-studio/"; L = [l.split("\t") for l in s.file("strips.tsv", lambda: get(s.seg + "strips.tsv")).decode().splitlines()][1:]
    for k in K:
        a = Image.open(io.BytesIO(s.file(f"ink-{k:03d}.jpg", lambda: get(U + f"ink-{k:03d}.jpg")))); q = a.width / f; n = s.PX / 2 / f; c0 = s.w - round(float(L[k][1]) / (8e-4 * s.um)); y0 = (a.height - s.h * s.PX / 2) / 2 / f; a = a.convert("RGB").resize((int(q), a.height // f), Image.BOX); lo = max(0, c0 - int(q / n)); i, j, o = s.shut(0, s.h, lo, c0); o = o[:, ::-1]; j += 8 * (o.shape[1] - 1); u = Image.fromarray((o * 110).astype("u1")).resize((round(o.shape[1] * 8 * n), round(o.shape[0] * 8 * n)), Image.NEAREST); a.paste((230, 40, 40), (round((c0 - j - 4) * n), round((a.height - s.h * n) / 2)), u); d = ImageDraw.Draw(a)
        for r in range(0, s.h, 100): y = y0 + r * n; [(d.line([(x, y), (x + 8, y)], fill="red"), d.text((x + 10, y - 5), str(r), fill="red")) for x in range(0, a.width, 500)]
        for c in range((c0 - int(q / n)) // 100 * 100, c0 + 1, 100): x = (c0 - c) * n; d.line([(x, 14), (x, 24)], fill="red"); d.text((x + 2, 14), str(c), fill="red")
        a.save(f"{W}/look-{name}-{k}.png"); print(f"look-{name}-{k}.png", a.size, "columns", c0 - int(q / n), "to", c0, flush=True)
class Win:
    """a window of the strip that answers to its whole numbers (strip.py's Strip.cut)"""
    def __init__(s, a, r, c): s.a, s.r, s.c = a, r, c
    def __getitem__(s, q): return s.a[q[0].start - s.r:q[0].stop - s.r, q[1].start - s.c:q[1].stop - s.c]
def sheet(J, z):
    """strip.py's Strip on such a window (z: nodes.npz)"""
    import strip
    s = strip.Strip.__new__(strip.Strip); s.J = J; s.h, s.w = J["h"], J["w"]; r, c = int(z["r"]), int(z["c"]); s.X, s.G, s.T, s.B = Win(z["x"], r, c), Win(z["g"], r, c), Win(z["t"], r, c), None; return s
def layers(a):
    """one piece of the readers' grid: five depths of it, where they belong in the picture"""
    import patch
    from zr import read
    f, J, D, i, need = a; z = np.load(f); p = patch.Patch(sheet(J, z)(0, i), J["um"])
    if need: return p.places()
    L, _ = p.layers(lambda *q: read(D, *q)); L = L[:, -p.y0:-p.y0 + p.H, -p.x0:-p.x0 + p.W].astype("f4"); return np.stack([L[l - 1:l + 2].mean(0) for l in (14, 11, 8, 5, 2)]).round().astype("u1"), p.ok
def cut(name, where, judge=False, keep=False):
    import ct
    from PIL import Image
    s = Strip(name); N = int(np.ceil(T / s.PX)); os.makedirs(W + "/raw", exist_ok=True); PJ = W + "/raw/pieces.json"; J = json.loads(s.file("strip.json", lambda: get(s.seg + "strip.json")))
    assert J["core"] == "-n" and s.scan.split(".zarr")[0] in J["scan"], J; url = J["scan"]
    for a, b in where:
        t0 = time.time(); y = s.ask(a, b, N, judge)
        if y: print(name, (a, b), "left out:", y); continue
        top, left = round(a * s.PX), round(b * s.PX); ID = "PHerc%s-%05d-%07d" % (name, top, left); d = f"{W}/raw/{ID}"; os.makedirs(d, exist_ok=True); S0 = lambda v, n: range(max(0, (v - 92) // 80 * 80), min(v + N, n - 92) + 1, 80); I = [(r, c) for r in sorted({*S0(a, s.h), s.h - 92}) if r < a + N and r + 92 > a for c in sorted({*S0(b, s.w), s.w - 92}) if c < b + N and c + 92 > b]
        r0, r1, c0, c1 = min(r for r, c in I), max(r for r, c in I) + 92, min(c for r, c in I), max(c for r, c in I) + 92; x, g, t = s.nodes(r0, r1, c0, c1); q = np.where(np.isfinite(x), np.rint(np.nan_to_num(x) * 256), -(1 << 30)).astype("<i4"); np.savez_compressed(d + "/nodes.npz", x=x, g=g, t=t, r=r0, c=c0); I = [(r, c) for r, c in I if (g[r - r0:r - r0 + 92, c - c0:c - c0 + 92] >= 2).any()]
        # the maps: the box of the scan a piece lies in names its file (strip.py)
        P = np.zeros((T, T, 3), "u1"); got = 0; want = {}
        for r, c in I:
            v = x[r - r0:r - r0 + 92:7, c - c0:c - c0 + 92:7]; m = np.nanmedian(v[np.isfinite(v[..., 0])], 0); want.setdefault("PHerc%s-z%05d-y%05d-x%05d" % (name, *(int(k * 2) // 1536 * 1536 for k in m)), set()).add("PHerc%s-r%04d-c%06d" % (name, r, c))
        zz = []
        for bx, ids in want.items():
            for f in [f for f in s.list() if f.startswith(bx)]:
                for i in range(s.foot(f)[1].num_row_groups):
                    L = s.table(f, i, ("id",)); hit = [j for j, k in enumerate(L) if k["id"] in ids]
                    if not hit: continue
                    R = s.table(f, i, COLS)
                    for j in hit:
                        k = R[j]; v = core(k); Y, X = k["top"] - top, k["left"] - left; y0, x0, y1, x1 = max(Y, 0), max(X, 0), min(Y + v.shape[0], T), min(X + v.shape[1], T); got += 1; zz.append(k["z"])
                        if y1 > y0 and x1 > x0: u = v[y0 - Y:y1 - Y, x0 - X:x1 - X]; o = P[y0:y1, x0:x1]; e = (u > 0).all(-1) & (o == 0).all(-1); o[e] = u[e]
                s.K.pop(f, None)
        print(ID, "%3.0f s" % (time.time() - t0), len(I), "pieces of the strip,", got, "of the maps", flush=True)
        D = f"{W}/ct/{ID}"; m = ct.meta(ct.url(url), D); G_ = np.zeros((5, T, T), "u1"); has = np.zeros((T, T), bool); JJ = dict(scroll="PHerc" + name, scan=url, um=s.um, bar=s.bar, core="-n", h=s.h, w=s.w, grade=2, hold=[], air={"PHerc" + name: s.air}, unwrap=s.un)
        with ProcessPoolExecutor(JOBS) as e:
            Z = [v for v in e.map(layers, [(d + "/nodes.npz", JJ, D, r * 1000000 + c, True) for r, c in I])]; pl = np.concatenate(Z)
            if s.top and pl[:, 0].max() >= (s.bar or 1 << 30) - 8: print(ID, "reads above the bar: left out"); continue
            n = ct.get(ct.url(url), D, np.unique(np.floor(pl / m[1]).astype(int), axis=0), TH); print(ID, "%3.0f s" % (time.time() - t0), "scan pieces", n, "%.0f MB" % (ct.GOT[1] / 1e6), flush=True)
            for (r, c), (L, ok) in zip(I, e.map(layers, [(d + "/nodes.npz", JJ, D, r * 1000000 + c, False) for r, c in I])):
                h, w = L.shape[1:]; Y, X = round(r * s.PX) - top, round(c * s.PX) - left; y0, x0, y1, x1 = max(Y, 0), max(X, 0), min(Y + h, T), min(X + w, T)
                if y1 <= y0 or x1 <= x0: continue
                u = np.s_[y0 - Y:y1 - Y, x0 - X:x1 - X]; o = np.s_[y0:y1, x0:x1]; e_ = ~has[o] & ok[u]; k = G_[(np.s_[:], *o)]; k[:, e_] = L[(np.s_[:], *u)][:, e_]; has[o] |= ok[u]
        k = (P > 0).all(-1); lo, hi = np.percentile(G_[2][k & has], [.5, 99.7]); G8 = ((G_.astype("f4") - lo) / (hi - lo) * 255).clip(0, 255).astype("u1")[:, :, ::-1]; P = P[:, ::-1]
        for j in range(5): Image.fromarray(np.ascontiguousarray(G8[j])).save(f"{d}/l{j}.webp", quality=82, method=6)
        Image.fromarray(np.ascontiguousarray(P)).save(d + "/p.png", optimize=True); L = json.load(open(PJ)) if os.path.exists(PJ) else []; v = ((P.astype("f4") - 1) / 254); L = [p for p in L if p["id"] != ID] + [dict(id=ID, scroll="PHerc" + name, unwrap=s.un, scan=url, um=s.um, size=T, node=[a, b], top=top, left=left, map_height=int(s.h * s.PX) + 8, map_width=int(s.w * s.PX) + 8, mirror=True, z=[int(min(zz)), int(max(zz))], cover=round(float(k.mean()), 3), all3=round(float((v[k] > .5).all(-1).mean()), 4), any=round(float((v[k] > .5).any(-1).mean()), 4), judge=bool(judge), strip=JJ)]
        json.dump(L, open(PJ + ".t", "w"), indent=1); os.replace(PJ + ".t", PJ)
        if not keep: shutil.rmtree(D)
        print(ID, "%3.0f s" % (time.time() - t0), "cover %.2f; ink by all three %.4f, by any %.4f" % (k.mean(), L[-1]["all3"], L[-1]["any"]), flush=True)
CLEAN = {"PHerc0257-10400-0283552": "z<5560"}  # above it ATLAS-30K's patches, which our nets have learned from
def judges():
    """the test pieces into the repo's tables: data/painted-held.tsv (their ids) and data/scribble-judges.tsv (their boxes in the scan)"""
    import painted
    D = H + "/../../data/"; L = json.load(open(W + "/raw/pieces.json")); P = sorted((p for p in L if p["judge"]), key=lambda p: p["id"]); no = {p["id"] for p in L if not p["judge"]}; J = {p["id"] for p in P}
    o = open(D + "painted-held.tsv", encoding="utf8").read().rstrip("\n").split("\n"); k = [l for l in o if l.split("\t")[0] not in no]; n = sorted(J - {l.split("\t")[0] for l in k})
    open(D + "painted-held.tsv", "w", encoding="utf8", newline="\n").write("\n".join(k + [i + "\t-" for i in n]) + "\n")
    open(D + "scribble-judges.tsv", "w", encoding="utf8", newline="\n").write("# the scribble page's test pieces (tools/scribble/pieces.py judges; docs/labels.md): never taught; box in the scan's voxels of um, first corner and the one past the last, no margin in it: trainers keep 2.5 mm clear. clean: the part no net of ours had learned from when the piece was named (28 December 2026)\nid\tscroll\tscan\tum\tz0\ty0\tx0\tz1\ty1\tx1\tclean\n" + "".join("\t".join(map(str, [p["id"], p["scroll"], painted.digits(p["scan"]), p["um"], *painted.place(p, W + "/raw"), CLEAN.get(p["id"], "all")])) + "\n" for p in P)); print(len(P), "judges,", len(n), "new,", len(o) - len(k), "taken off")
if __name__ == "__main__":
    A = [a for a in sys.argv[1:] if not a.startswith("--")]; at = lambda L: [tuple(map(int, a.split(":"))) for a in L]
    if A[0] == "pick": pick(A[1], *map(int, A[2:]))
    elif A[0] == "cut": cut(A[1], at(A[2:]), "--judge" in sys.argv, "--keepct" in sys.argv)
    elif A[0] == "judges": judges()
    elif A[0] == "look": look(A[1], [int(a) for a in A[2:]])
    elif A[0] == "ask":
        import painted
        s = Strip(A[1]); N = int(np.ceil(T / s.PX)); m = 2500 / s.um; p = W + "/raw/pieces.json"; P = [(p["id"], painted.place(p, W + "/raw")) for p in (json.load(open(p)) if os.path.exists(p) else []) if p["scroll"] == "PHerc" + A[1]]
        for r, c in at(A[2:]):
            x, g, _ = s.nodes(r, r + N, c, c + N); x = x[np.isfinite(x[..., 0]) & (g > 0)] * 2 - .5; b = [*np.floor(x.min(0)).astype(int).tolist(), *(np.ceil(x.max(0)).astype(int) + 1).tolist()] if len(x) else [0] * 6
            print("%d:%d" % (r, c), s.ask(r, c, None, "--judge" in sys.argv) or "open", "box", *b, "near:", *[k for k, o in P if all(b[i] < o[i + 3] + m and o[i] < b[i + 3] + m for i in range(3))])
