"""quick.py CKPT SURFACE OUT [--views 4] [--cols A:B] [--side auto|+n|-n] [--above Z] [--jobs N] [--lines 32] [--net-file NAME]     a whole laid strip read with our own small ink net (docs/flat-ink.md), straight from the scan.
CKPT: the net (.nwc). SURFACE: the unwrap's public folder, PHercNNNN/segments/UNWRAP (its map/unroll.map.* and strip.json are read), or a folder here with GRID.xyz.f4, .g.u8, .grit.u8, .txt (tools/bench/p3/mappack.py unpack) and strip.json.
--cols: only so many cm along the strip, from the core. --side: which side of the strip the written face looks to (auto: strip.json's "core"). --above: only ground from this height of the scan on (a prize papyrus' part above the bar; its maps must be called RESERVED).
OUT/map.u8.zst: a byte a pixel of 9.362 um, 0 not read, else 1 + 254 p, row 0 the strip's upper edge as the surface has it, column 0 at the core; OUT/map.json: size, net, scan; OUT/maps/*.parquet and OUT/pictures as the readers' maps have them; OUT/times.txt.
Its maps are its own: never blended with V3, V4 and Studio or with V5, never labels, never in their place.
How: `flat2d plan` says which chunks of the scan each swath of 7.7 cm needs; each is fetched once, swath after swath, many lines at a time, into OUT/ct; `flat2d whole` cuts and reads a swath as soon as its chunks are there. Nothing is packed in between."""
import glob, hashlib, json, os, shutil, struct, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, zstandard as zs
H = os.path.dirname(os.path.abspath(__file__)); R = H + "/../.."; sys.path[:0] = [H, R + "/tools/atlas", R + "/tools", R + "/tools/rent"]
import ct
NET = "12/18,36,72,108,144,144/1,2,2,3,2,1"; NAME = "ink2d-small-2.8m"; F2 = R + "/out/flat2d" + (".exe" if os.name == "nt" else ""); UM = 9.362; SW = 8192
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
    def __init__(s, u, d, lines): s.u, s.d = u, d; s.sh, s.n, s.N = ct.meta(u, d); assert s.n == 128, "chunks of 128 are read"; s.x = {}; s.have = set(); s.mu = threading.Lock(); s.ex = ThreadPoolExecutor(lines); s.ix = ThreadPoolExecutor(lines)
    def index(s, k):
        with s.mu:
            if k not in s.x: s.x[k] = s.ix.submit(lambda: ct.fetch(s.u + "/c/%d/%d/%d" % k, f"-{s.N ** 3 * 16 + 4}", s.N ** 3 * 16 + 4))
            return s.x[k]
    def one(s, k, g):
        a, e = g[0][0], g[-1][0] + g[-1][1]; b = ct.fetch(s.u + "/c/%d/%d/%d" % k, f"{a}-{e - 1}", e - a)
        for o, l, c in g: f = f"{s.d}/c/%d/%d/%d" % c; os.makedirs(os.path.dirname(f), exist_ok=True); open(f + ".t", "wb").write(b[o - a:o - a + l]); os.replace(f + ".t", f)
    def ask(s, K):
        """futures for the chunks K [n, 3] that are not there yet"""
        S = {}
        for c in map(tuple, K.tolist()):
            if c not in s.have: s.have.add(c); S.setdefault(tuple(v // s.N for v in c), set()).add(c)
        F = []
        for k, x in [(k, s.index(k)) for k in S]:
            b = x.result()
            if b is None: continue
            I = np.frombuffer(b[:-4], "<u8").reshape(-1, 2); L = sorted((int(o), int(l), tuple(k[i] * s.N + int(v) for i, v in enumerate(np.unravel_index(j, (s.N,) * 3)))) for j, (o, l) in enumerate(I) if o != 2 ** 64 - 1); g = []; gap = []
            for r in L:
                if r[2] in S[k]:
                    if g and r[0] + r[1] - g[0][0] < 1 << 22: s.have.update(v[2] for v in gap); g += gap + [r]
                    else:
                        if g: F.append(s.ex.submit(s.one, k, g))
                        g = [r]
                    gap = []
                elif g and r[2] not in s.have and sum(v[1] for v in gap) + r[1] < 1 << 17: gap.append(r)
                elif g: F.append(s.ex.submit(s.one, k, g)); g = []; gap = []
            if g: F.append(s.ex.submit(s.one, k, g))
        return F
def main():
    a = sys.argv[1:]; opt = {}
    while any(v.startswith("--") for v in a): i = next(i for i, v in enumerate(a) if v.startswith("--")); opt[a[i][2:]] = a[i + 1]; del a[i:i + 2]
    ck, sf, out = a; out = os.path.abspath(out); J = int(opt.get("jobs", os.cpu_count() or 8)); t0 = time.time(); os.makedirs(out + "/raw", exist_ok=True); say = lambda *v: print(f"{time.time() - t0:7.1f} s ", *v, flush=True); [os.remove(f) for f in glob.glob(out + "/raw/*")]
    if os.path.isdir(sf): S = json.load(open(sf + "/strip.json")); G = glob.glob(sf + "/*.xyz.f4")[0][:-7]; h, w = map(int, open(G + ".txt").read().split()[:2])
    else: sf = ct.ASH + sf.rstrip("/").replace(ct.ASH, ""); S = json.loads(ct.fetch(sf + "/strip.json")); G = out + "/grid"; h, w = grid(sf, G, ("g", "grit"))
    um = float(S["um"]); u = ct.url(S["scan"]); side = opt.get("side", "auto"); side = S["core"] if side == "auto" else side
    if "cols" in opt:   # (a part of the strip: its columns alone, as a strip of their own)
        c = [max(0, min(w, round(float(v) * 1e4 / (8 * um)))) for v in opt["cols"].split(":")]; W = w; g = out + "/part"; np.memmap(G + ".xyz.f4", "f4", "r", shape=(h, W, 3))[:, c[0]:c[1]].tofile(g + ".xyz.f4"); [np.memmap(f"{G}.{e}.u8", "u1", "r", shape=(h, W))[:, c[0]:c[1]].tofile(f"{g}.{e}.u8") for e in ("g", "grit") if os.path.exists(f"{G}.{e}.u8")]; w = c[1] - c[0]; open(g + ".txt", "w").write(f"{h} {w}\n"); G = g
    C = Chunks(u, out + "/ct", int(opt.get("lines", "32"))); A = ["--shape", ",".join(map(str, C.sh)), "--um", str(um), "--core", side, "--strip", str(SW), "--jobs", str(min(J, 64)), *(["--zmin", opt["above"]] if "above" in opt else [])]; say(f"nodes {h} x {w}, scan {C.sh}, {um} um, face to {side}")
    n = -(-(int((w - 1) * 8 * um / UM) + 1) // SW); pl = subprocess.Popen([F2, "plan", G, out + "/plan", *A], stdout=subprocess.DEVNULL); rd = subprocess.Popen([F2, "whole", ck, G, out + "/raw", "--net", NET, "--logit", "1", "--views", opt.get("views", "4"), "--ct", out + "/ct", "--batch", opt.get("batch", "32"), *A], stdout=open(out + "/read.log", "w"), stderr=subprocess.STDOUT)
    while not os.path.exists(out + "/plan") and pl.poll() is None: time.sleep(.05)
    p = open(out + "/plan", "rb"); Q = []
    def need(m):
        b = b""
        while len(b) < m:
            b += p.read(m - len(b))
            if len(b) < m:
                if pl.poll() not in (None, 0): raise SystemExit("flat2d plan failed")
                time.sleep(.02)
        return b
    def wait():   # a swath is told ready when all it asked for, and all before it, is there
        try:
            for k in range(n):
                while len(Q) <= k: time.sleep(.01)
                for f in Q[k]: f.result()
                Q[k] = None; open(f"{out}/raw/go-{k:05d}", "w").close()
        except BaseException as e: print("fetching failed:", e, flush=True); open(out + "/raw/stop", "w").close()
    th = threading.Thread(target=wait); th.start(); tot = 0
    for k in range(n): m = struct.unpack("<i", need(4))[0]; K = np.frombuffer(need(12 * m), "<i4").reshape(-1, 3); Q.append(C.ask(K)); tot += m
    pl.wait(); th.join(); t1 = time.time(); say(f"scan fetched: {len(C.have)} chunks, {ct.GOT[1] / 1e9:.2f} GB with the nodes")
    if rd.wait(): raise SystemExit("flat2d failed: " + open(out + "/read.log").read()[-500:])
    t2 = time.time(); say(open(out + "/read.log").read().splitlines()[-1]); H_ = int((h - 1) * 8 * um / UM) + 1; W_ = int((w - 1) * 8 * um / UM) + 1; M = np.zeros((H_, W_), "u1")
    for k in range(n): M[:, k * SW:(k + 1) * SW] = np.fromfile(f"{out}/raw/strip-{k * SW}-0-{H_}-{SW}.u8", "u1").reshape(H_, SW)[:, :W_ - k * SW]
    c2 = float((M > 0).sum()) * (UM * 1e-4) ** 2; ink = float((M > 128).sum()) / max(1, (M > 0).sum()); sha = hashlib.sha256(open(ck, "rb").read()).hexdigest()
    open(out + "/map.u8.zst", "wb").write(zs.ZstdCompressor(6, threads=-1).compress(M.tobytes()))
    json.dump(dict(scroll=S.get("scroll"), surface=sf.replace(ct.ASH, ""), scan=S["scan"], scan_voxel_um=um, rows=H_, columns=W_, pixel_um=UM, form="u8, row after row: 0 not read, else 1 + 254 p", row_0="the strip's upper edge as the surface has it", column_0="at the core" if "cols" not in opt else f"{opt['cols'].split(':')[0]} cm from the core", cm2=round(c2, 1), share_over_half=round(ink, 5),
        net=NAME, net_file=opt.get("net-file", os.path.basename(ck)), net_sha256=sha, step=200000, views=int(opt.get("views", "4")), layers="17, 9.362 um apart, the middle one on the surface, papyrus first", face_side=side, **({"above_z": float(opt["above"]), "RESERVED": "never for training"} if "above" in opt else {}), licence="CC BY-NC 4.0", note="a quick look; not in place of V3, V4 and Studio; never labels"), open(out + "/map.json", "w"), indent=1)
    t3 = time.time(); w_ = f"{c2:.0f} cm2: nodes and scan there after {t1 - t0:.0f} s ({ct.GOT[1] / 1e9:.2f} GB), read after {t2 - t0:.0f} s, map after {t3 - t0:.0f} s; {c2 / (t2 - t0):.2f} cm2 a second; over .5: {100 * ink:.2f} %"; open(out + "/times.txt", "w").write(w_ + "\n"); say(w_)
    if opt.get("keep") != "1": shutil.rmtree(out + "/ct"); shutil.rmtree(out + "/raw"); [os.remove(f) for f in glob.glob(out + "/part.*") + glob.glob(out + "/plan")]
if __name__ == "__main__": main()
