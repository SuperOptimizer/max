"""tiles.py: a whole laid strip as a map for the scribble page (docs/labels.md): the scan on the strip, a pixel a voxel, and the readers' answers, in tiles of 512 with their smaller levels; a file for every 8,192 columns. Runs on a rented machine, reads only what is published.
tiles.py NAME [K[-K] ..] [--rest]     these stretches in this order (K: columns 8192 K and on), --rest: then all others from the core outwards. WORK/flat/NAME/{kKKKK.flat, kKKKK.json}, WORK/flat/NAME/index.json
WORK: $SCRIB. MEND: src/mend.c's program. JOBS (8): threads. KEEP=1: the scan's pieces stay.
kKKKK.flat: "FLAT1 " + the length of the head (10 digits) + newline, the head, the tiles one after another. The head (JSON, blanks to the end): lens: {LAYER+LEVEL: [bytes of each tile, row by row, 0: nothing there]}; a pixel of level l is 2^l of the strip. Rows and columns are the strip's own (column 0 at the core): to read it as one looks at the written side, turn it left to right.
  s0 .. s5: the scan, the mean of three depths round the surface (webp q 74; grey = lo + v (hi - lo) / 255, index.json); a b d e, levels 1 to 3: the same 56 and 28 um behind the surface, 28 and 56 um before it; n1 .. n5: V3, V4, Studio as red, green, blue, without loss (0: not read, 1 + 254 p)."""
import glob, io, json, os, shutil, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, H + "/..", H + "/../atlas"]
import pieces, ct
from PIL import Image
W = pieces.W; TILE, STR, RIM = 512, 8192, 12; NT = int(os.environ.get("JOBS", 8)); MEND = os.environ.get("MEND", W + "/mend"); CELL = 4   # (ground: a cell of 4 nodes, 32 pixels)
def webp(a, **o): f = io.BytesIO(); Image.fromarray(np.ascontiguousarray(a)).save(f, "WEBP", **o); return f.getvalue()
def half(a):
    """half the size: the mean of what is there of each four"""
    h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2; v = a[:h, :w].reshape(h // 2, 2, w // 2, 2, *a.shape[2:]).astype("u2"); n = (v > 0).sum((1, 3), dtype="u2"); return ((v.sum((1, 3), dtype="u2") + n // 2) // np.maximum(n, 1)).astype("u1")
class Maps:
    """the readers' maps of a strip: which file holds which piece"""
    def __init__(s, S):
        import pyarrow.parquet as pq
        s.S, s.pq = S, pq; s.d = S.d + "/maps"; os.makedirs(s.d, exist_ok=True); F = S.list()
        def one(f):
            p = f"{s.d}/{f}"
            if not os.path.exists(p): b = pieces.get(S.ink + f); open(p + ".t", "wb").write(b); os.replace(p + ".t", p)
            q = pq.ParquetFile(p); return [(f, i, *(int(v[1:]) for v in k.split("-")[-2:])) for i in range(q.num_row_groups) for k in q.read_row_group(i, columns=["id"]).column(0).to_pylist()]
        with ThreadPoolExecutor(12) as e: s.at = [r for l in e.map(one, F) for r in l]
    def __call__(s, k):
        """V3, V4, Studio on every second pixel of a stretch: [4 h, 4096, 3]"""
        S = s.S; c0, c1 = k * 1024, (k + 1) * 1024; o = np.zeros((4 * S.h, 4096, 3), "u1"); J = sorted({(f, i) for f, i, r, c in s.at if c < c1 and c + 93 > c0})
        def read(j): return s.pq.ParquetFile(f"{s.d}/{j[0]}").read_row_group(j[1], columns=list(pieces.COLS)).to_pylist()
        with ThreadPoolExecutor(NT) as e:
            for L in e.map(read, J):
                for q in L:
                    t, l = q["top"], q["left"] - 8 * c0
                    if l >= 8192 or l + q["width"] <= 0: continue
                    v = pieces.core(q)[t % 2::2, l % 2::2]; y, x = (t + 1) // 2, (l + 1) // 2; a, b = max(0, -x), min(v.shape[1], 4096 - x); v = v[:max(0, o.shape[0] - y), a:b]; u = o[y:y + v.shape[0], x + a:x + b]; m = (v > 0).all(-1) & (u == 0).all(-1); u[m] = v[m]
        return o
def need(S, k):
    """the stretch's nodes with a rim, and the scan's pieces it needs"""
    x, g, t = S.nodes(0, S.h, k * 1024 - RIM, (k + 1) * 1024 + RIM); p = x[::3, ::3].reshape(-1, 3); p = p[np.isfinite(p[:, 0])] * 2 - .5; n = S.chunk; K = np.unique(np.concatenate([np.floor((p + np.array(d)) / n).astype("i4") for d in np.stack(np.meshgrid(*[(-13, 13)] * 3), -1).reshape(-1, 3)] or [np.zeros((0, 3), "i4")]), axis=0); return x, g, t, K
def band(S):
    """the strip's test band in z, the rim of 2.5 mm in it"""
    for l in open(H + "/../../data/scribble-bands.tsv", encoding="utf8"):
        v = l.rstrip("\n").split("\t")
        if v[0] == "PHerc" + S.n and v[1] == S.scan[:14]: m = 2500 / S.um; return float(v[3]) - m, float(v[4]) + m
    raise SystemExit("no test band for " + S.n + ": data/scribble-bands.tsv")
def ground(S, k):
    """cells of 32 pixels of a stretch: 0 nothing counted there, 1 open, 2 barred, 3 test ground (the band, the test pieces of before)"""
    x, g, t = S.nodes(0, S.h, k * 1024, min(S.w, (k + 1) * 1024)); x = x * 2 - .5; h, w = x.shape[0] // CELL, x.shape[1] // CELL; f = lambda a: a[:h * CELL, :w * CELL].reshape(h, CELL, w, CELL).any((1, 3)); ok = np.isfinite(x[..., 0]) & (g >= 2) & (t == 0); z0, z1 = band(S)
    def inside(L): o = np.zeros(x.shape[:2], bool); [np.logical_or(o, ((x >= b[:3]) & (x < b[3:])).all(-1), out=o) for b in L]; return o
    bad = inside(S.held) | (x[..., 0] >= (S.top or 1 << 30)); test = inside(S.test) | (x[..., 0] >= z0) & (x[..., 0] < z1); n = ok[:h * CELL, :w * CELL].reshape(h, CELL, w, CELL).mean((1, 3)) >= .5; return np.where(f(bad), 2, np.where(n, np.where(f(test), 3, 1), 0)).astype("u1")
def draw(S, M, k, nodes, D, G):
    """one stretch: the scan along the strip, the readers beside it, packed"""
    t0 = time.time(); x, g, t = nodes; o = f"{S.out}/work{k}"; x.astype("f4").tofile(o + ".xyz.f4"); open(o + ".txt", "w").write("%d %d\n" % x.shape[:2])
    r = subprocess.run([MEND, "flat", o, D, o + ".pic", str(NT)], env={**os.environ, "MEND_SENSE": "-1", "MEND_GB": "5"}, capture_output=True, text=True)
    if r.returncode: raise SystemExit("mend flat: " + r.stderr[-500:])
    t1 = time.time(); P = {}; w = x.shape[1]
    for i, n in enumerate("sabde"): f = 4 if i else 8; P[n] = np.fromfile(f"{o}.pic.{i}", "u1").reshape(S.h * f, w * f)[:, RIM * f:-RIM * f]; os.remove(f"{o}.pic.{i}")
    os.remove(o + ".xyz.f4"); os.remove(o + ".txt"); N = M(k);
    if G is None:   # the greys of the whole strip, from its first stretch: air to the brightest papyrus
        v = P["s"][::7, ::7]; v = v[v > 0]; lo, hi = np.percentile(v, [1, 99.8]); G = [round(float(lo), 1), round(float(hi), 1)]
    T = np.zeros(256, "u1"); T[1:] = ((np.arange(1, 256) - G[0]) / (G[1] - G[0]) * 254 + 1).clip(1, 255).round(); J = []; L = {}
    for n, l0, l1 in [("s", 0, 5), ("a", 1, 3), ("b", 1, 3), ("d", 1, 3), ("e", 1, 3), ("n", 1, 5)]:
        a = N if n == "n" else T[P[n]]
        for l in range(l0, l1 + 1):
            if l > l0: a = half(a)
            h, w = -(-a.shape[0] // TILE), max(1, -(-a.shape[1] // TILE)); L[n + str(l)] = (len(J), h * w); J += [(n, a[y * TILE:(y + 1) * TILE, q * TILE:(q + 1) * TILE]) for y in range(h) for q in range(w)]
    def enc(j):
        n, a = j
        if not a.any(): return b""
        return webp(a, lossless=True, quality=60, method=3) if n == "n" else webp(a, quality=74 if n == "s" else 62, method=4)
    with ThreadPoolExecutor(NT) as e: B = list(e.map(enc, J))
    lens = {n: [len(b) for b in B[a:a + m]] for n, (a, m) in L.items()}; head = json.dumps(dict(stretch=k, lens=lens), separators=(",", ":")).encode(); head += b" " * (-(len(head) + 17) % 64); f = f"{S.out}/k{k:04d}.flat"
    with open(f + ".t", "wb") as q: q.write(b"FLAT1 %010d\n" % len(head)); q.write(head); [q.write(b) for b in B]
    os.replace(f + ".t", f); m = N.reshape(N.shape[0], 16, 256, 3); q = (m > 0).all(-1); ink = ((m.mean(-1) >= 128) & q).sum((0, 2)) / np.maximum(q.sum((0, 2)), 1)
    json.dump(dict(size=os.path.getsize(f), head=len(head) + 17, grey=G, ink=[round(float(v), 4) for v in ink], read=round(float(q.mean()), 3)), open(f"{S.out}/k{k:04d}.json", "w")); print("k%04d" % k, r.stdout.strip(), "| %.0f s drawn, %.0f s in all, %.1f MB" % (t1 - t0, time.time() - t0, os.path.getsize(f) / 1e6), "s0 %.1f n1 %.1f MB" % (sum(lens["s0"]) / 1e6, sum(lens["n1"]) / 1e6), flush=True); return G
def index(S, G):
    D = {}
    for f in sorted(glob.glob(S.out + "/k*.json")): D[int(os.path.basename(f)[1:5])] = json.load(open(f))
    o = dict(form="flat 1", scroll="PHerc" + S.n, unwrap=S.un, scan=S.scan, um=S.um, rows=S.h, columns=S.w, height=8 * S.h, width=8 * S.w, tile=TILE, stretch=STR, grey=G, nets=["Reader V3", "Reader V4", "Studio"], layers=dict(s="surface", a="56 um behind it", b="28 um behind it", d="28 um before it", e="56 um before it", n="the readers"), done={str(k): {q: v[q] for q in ("size", "head", "ink", "read")} for k, v in D.items()})
    open(S.out + "/index.json.t", "w").write(json.dumps(o, separators=(",", ":"))); os.replace(S.out + "/index.json.t", S.out + "/index.json")
def main(name, ks, rest):
    S = pieces.Strip(name); S.out = f"{W}/flat/{name}"; os.makedirs(S.out, exist_ok=True); assert abs(S.um - 9.362) < 1e-6, "another pitch"; assert "-RESERVED" not in S.un
    J = json.loads(S.file("strip.json", lambda: pieces.get(S.seg + "strip.json"))); assert J["core"] == "-n"; u = ct.url(J["scan"]); D = f"{W}/ct/{name}"; m = ct.meta(u, D); S.chunk = m[1]; t0 = time.time(); M = Maps(S); print("maps %.0f s," % (time.time() - t0), len(M.at), "pieces", flush=True); n = -(-S.w // 1024)
    O = [k for k in ks if k < n]; O += [k for k in range(n) if k not in O] if rest else []; O = [k for k in O if not os.path.exists(f"{S.out}/k{k:04d}.json")]; q = sorted(glob.glob(S.out + "/k*.json")); G = json.load(open(q[0]))["grey"] if q else None
    if rest:   # (the last stretch in this order that needs a piece)
        far = {}
        R = {k: [tuple(c) for c in need(S, k)[3].tolist()] for k in sorted(O)}; [far.__setitem__(c, i) for i, k in enumerate(O) for c in R[k]]; print("scan's pieces %d, %.0f s" % (len(far), time.time() - t0), flush=True)
    def fetch(k): v = need(S, k); a = ct.get(u, D, v[3], 24); return v, a
    with ThreadPoolExecutor(1) as e:
        nxt = e.submit(fetch, O[0]) if O else None
        for i, k in enumerate(O):
            v, a = nxt.result(); nxt = e.submit(fetch, O[i + 1]) if i + 1 < len(O) else None; print("k%04d pieces of the scan %s, %.1f GB in all, %.0f s" % (k, a, ct.GOT[1] / 1e9, time.time() - t0), flush=True); G = draw(S, M, k, v[:3], D, G); index(S, G)
            if rest and not os.environ.get("KEEP"):
                for c in map(tuple, v[3].tolist()):
                    f = f"{D}/c/%d/%d/%d" % c
                    if far.get(c, 0) <= i and os.path.exists(f): os.remove(f)
    open(S.out + "/done", "w").close(); print("TILES", name, "done", flush=True)
if __name__ == "__main__":
    A = [a for a in sys.argv[1:] if a[:2] != "--"]; K = [k for a in A[1:] for v in [a.split("-")] for k in range(int(v[0]), int(v[-1]) + 1)]; main(A[0], K, "--rest" in sys.argv)
