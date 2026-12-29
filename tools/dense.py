"""dense.py: a scroll's ink wound back into its volume, from what is published of its unwrap and its readers' maps (docs/labels.md; the work itself is src/dense.c)
dense.py prep NAME DIR          the strip's surface, grades, winding, the readers' mean and all held-out ground, in dense.c's form; the list of tiles
dense.py tiles NAME DIR         only the held-out ground and the list of tiles, anew
dense.py wall NAME DIR          only the marks of the scan's own wall and of air (the unwrap's wall.npz), anew; then tiles
dense.py ct NAME DIR            the scan's chunks the tiles need, into DIR/ct (none that reaches over the prize's bar)
dense.py left DIR               the tiles that DIR/log.txt does not name yet, for `dense run DIR DIR/ct DIR/o THREADS >> DIR/log.txt`
dense.py pack NAME DIR OUT      OUT/SCAN-ink3d-v1.zarr/0 (zarr v3, shards of 1024^3, chunks of 128^3, volcomp q 0), counts.npz, README.md, OK.json (last)
dense.py check NAME DIR OUT [N 10] [SEED 1]   boxes by lot read back from OUT along the strip's own normals, against the readers' mean; and dense.c's own count over all tiles
SRC=DIR: the unwrap (map/, centre-line-z-y-x.txt, never-train.tsv, flat-slips.tsv) and the maps (maps/*.parquet) lie there and are not fetched: a private scroll"""
import glob, hashlib, json, os, re, sys, time, urllib.request
import numpy as np
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import multiprocessing as mp
H = os.path.dirname(os.path.abspath(__file__)); B = "https://dl.ash2txt.org/community-uploads/forrest/volcomp/"; FORK = mp.get_context("fork") if os.name != "nt" else None; NP = int(os.environ.get("NP", os.cpu_count() // 2)); T_UM = 38.4; MARGIN = 3000.; ST = 4; COL = ("v3_core", "v4_core", "st_core")
def table():
    S = {}
    for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data/dense.tsv"), encoding="utf8"):
        if l.strip() and l[0] != "#": n, un, scan, lv, um, air, bar, lea = l.rstrip("\n").split("\t"); S[n] = (un, scan, int(lv), float(um), int(air), None if bar == "-" else int(bar), [(int(a), int(b or 1 << 30)) for a, b in (x.split(":") for x in lea.split(",") if lea != "-")])
    return S
S = table()   # scroll: unwrap, scan, level, um, the air threshold, the prize's bar, columns left out
TOP = {"1447": 15053, "0358": 8930, "0211": 12002}   # from here on nothing is told: the slabs under the bar that nets are judged on, and 3 mm under them
RIM = 135   # um: so deep the outermost sheet that was read stays without a word (rim)
WALL = {"1447"}   # built before the rule, and hardly any ink there (.1 % of the strong ink on .7 % of the ground): left as it came
NEWS = {"1667": "**This folder replaces `dense-3d-reader-v3-v4-studio-max-unroll-20261227` beside it**, which is wrong at the outer rim: there the wall round the scroll stands as ink. Do not use that one; it has no `OK.json`.",
        "1447": "**This folder is the newer one of two.** `dense-3d-reader-v3-v4-studio-max-unroll-20261227-vctomo` beside it holds the same readings, placed by earlier rules. New here: a face beyond a gap costs, so fewer strokes stand on the next sheet; papyrus round a stroke that found no papyrus of its own, and places where the strip lies folded over itself, are unknown and not blank; the scan's wall is left out by the unwrap's own marks. And every ink voxel says how deep it lies under the face (table below).",
        "0139": "**This folder is the newer one of two.** `dense-3d-reader-v3-v4-studio-max-unroll-20261228-vctomo` beside it holds the same readings, placed by earlier rules. New here: a face beyond a gap costs, so fewer strokes stand on the next sheet; papyrus round a stroke that found no papyrus of its own is unknown and not blank; the scan's wall is left out by the unwrap's own marks. And every ink voxel says how deep it lies under the face (table below)."}
def fetch(u, r=None, none=False):
    for k in range(14):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0", **({"Range": "bytes=%d-%d" % r} if r else {})}), timeout=60) as h: b = h.read(); n = h.headers.get("Content-Length")
            if n and int(n) != len(b): raise OSError("short")
            return b
        except urllib.error.HTTPError as e:
            if e.code in (404, 416) and none: return None
        except Exception: pass
        time.sleep(min(30, 1 + 2 * k))
    raise SystemExit("cannot read " + u)
def files(name, D):
    """the unwrap's and the maps' files in D/src; returns the maps"""
    un = S[name][0]; src = os.environ.get("SRC") or D + "/src"; seg = B + f"PHerc{name}/segments/{un}/"; ink = B + f"PHerc{name}/representations/predictions/ink/reader-v3-v4-studio-{un}/maps/"
    if not os.environ.get("SRC"):
        os.makedirs(src + "/map", exist_ok=True); os.makedirs(src + "/maps", exist_ok=True); J = []; ls = lambda u: re.findall(r'<a href="([^"/?]+)"', fetch(u).decode())
        for f in ("centre-line-z-y-x.txt", "never-train.tsv", "flat-slips.tsv", "strip.json", "README.txt", "wall.npz"):
            b = fetch(seg + f, none=True); open(src + "/" + f, "wb").write(b or b"") if b or f != "wall.npz" else None
        tsv = {l.split("\t")[0]: l.split("\t")[1:3] for l in fetch(seg + "files.tsv").decode().splitlines()[1:]}; Q = 1 << 24
        for f in [f for f in ls(seg + "map/") if f.startswith("unroll.map")]:
            n = int(tsv["map/" + f][0])
            if not os.path.exists(src + "/map/" + f): J.append((src + "/map/" + f, [(seg + "map/" + f, (a, min(a + Q, n) - 1)) for a in range(0, n, Q)]))
        for f in [f for f in ls(ink) if f.endswith(".parquet")]:
            if not os.path.exists(src + "/maps/" + f): J.append((src + "/maps/" + f, [(ink + f, None)]))
        with ThreadPoolExecutor(48) as e:
            R = [(p, [e.submit(fetch, *q) for q in L]) for p, L in J]
            for p, L in R: open(p + ".t", "wb").write(b"".join(q.result() for q in L)); os.replace(p + ".t", p)
        for f, (n, s) in tsv.items():
            if f.startswith("map/unroll.map"): b = open(src + "/" + f, "rb").read(); assert len(b) == int(n) and hashlib.sha256(b).hexdigest() == s, f
    if os.path.exists(src + "/strip.json"):   # (the table's line and the strip's own word must agree; the strip's normal must point away from the core, as this program takes it)
        J = json.load(open(src + "/strip.json"))
        if J["core"] != "-n" or (J["bar"] or 0) != (S[name][5] or 0) or f"/{S[name][1]}/{S[name][2]}" not in J["scan"] or "ink" in J["never_for"]: raise SystemExit(f"PHerc{name}: the strip's own strip.json says otherwise: {J}")
    return src
def walled(name, src):
    """who marks the scan's own wall on the strip: its file wall.npz, its grades (tools/bench/contest/wall.py: bridged there, so nothing is read), or nobody (then rim holds the outermost sheet out)"""
    f = src + "/README.txt"; return "file" if os.path.exists(src + "/wall.npz") else "grades" if os.path.exists(f) and "(wall.py)" in open(f, encoding="utf8", errors="replace").read() else ""
def wall(name, D, src):
    """no word where wall.npz marks the scan's own wall or air on the strip, or within three nodes of it; in place of the outermost sheet (rim), whose marks go"""
    from scipy import ndimage as ndi
    h, w = map(int, open(D + "/map.txt").read().split()); G = np.memmap(D + "/grade.u8", "u1", "r+", shape=(h, w)); z = np.load(src + "/wall.npz"); r = ""
    for k in ("wall", "air"):
        if k not in z: continue
        m = z[k] > 0; assert m.shape == (h, w), m.shape; e = m & (G & 2 > 0); v = np.asarray(np.memmap(D + "/ink.u8", "u1", "r", shape=(4 * h, 4 * w))[::4, ::4]); r += "; %s: %.4f of the read nodes and %.4f of the ink over .56" % (k, (e & (v > 0)).sum() / max(((G & 2 > 0) & (v > 0)).sum(), 1), (e & (v >= 143)).sum() / max(((G & 2 > 0) & (v >= 143)).sum(), 1))
    m = sum(z[k] > 0 for k in ("wall", "air") if k in z) > 0; m = ndi.binary_dilation(m, np.ones((3, 3), bool), 3); G[:] = np.where(m, G & 247 | 8, G & 247); G.flush(); print("the strip's wall.npz" + r + "; held out with three nodes round it: %.4f of the strip" % m.mean(), flush=True)
def _block(a):
    k, o, n = a; from numcodecs import Zstd
    b = np.frombuffer(Zstd().decode(M_[o:o + n]), "u1").reshape(4, -1).T.copy().view("<i4").reshape(HW[0], -1, 3); q = np.cumsum(np.cumsum(b, 0, dtype="i4"), 1, dtype="i4"); X_[:, k * J_["block"]:k * J_["block"] + q.shape[1]] = np.where((q != 0).any(2, keepdims=True), q / J_["scale"] * 2 - .5, np.nan)
def _map(f):
    import pyarrow.parquet as pq
    p = pq.ParquetFile(f)
    for i in range(p.num_row_groups):
        t = p.read_row_group(i, columns=["top", "left", "width", "height", *COL]); g = {k: t.column(k).to_pylist() for k in ("top", "left", "width", "height")}
        for j in range(t.num_rows):
            y, x, h, w = (g[k][j] for k in ("top", "left", "height", "width")); v = [np.frombuffer(t.column(k)[j].as_buffer(), "u1").reshape(h, w) for k in COL]; e = (v[0] > 0) & (v[1] > 0) & (v[2] > 0); m = np.where(e, np.rint((v[0].astype("f4") + v[1] + v[2]) / 3), 0).astype("u1"); h, w = min(h, I_.shape[0] - y), min(w, I_.shape[1] - x)
            if h > 0 and w > 0: d = I_[y:y + h, x:x + w]; m = m[:h, :w]; d[m > 0] = m[m > 0]
def _ink(c):
    """columns c .. c + 1024 of the strip: the mean at every quarter of a node; where over .45 on average across 4 mm: not read (a dark patch, no writing)"""
    c1 = min(c + 1024, HW[1]); h = HW[0]; f = PX; y = np.arange(4 * h) / 4 * f - .5; x = np.arange(4 * c, 4 * c1) / 4 * f - .5; a = max(0, (int(x[0]) - 260) // 8 * 8); b = min(I_.shape[1], int(x[-1]) + 262); m = np.asarray(I_[:, a:b]); e = m > 0
    if not e.any(): return
    h8, w8 = -(-m.shape[0] // 8) * 8, -(-m.shape[1] // 8) * 8; q = np.zeros((h8, w8), "f4"); q[:m.shape[0], :m.shape[1]] = np.where(e, (m - 1.) / 254, 0); s = q.reshape(h8 // 8, 8, w8 // 8, 8).sum((1, 3)); q[:] = 0; q[:m.shape[0], :m.shape[1]] = e; n = q.reshape(h8 // 8, 8, w8 // 8, 8).sum((1, 3)); from scipy import ndimage as ndi
    br = ndi.uniform_filter(s, 53, mode="constant") / np.maximum(ndi.uniform_filter(n, 53, mode="constant"), 1e-3) > .45; g = lambda t, k: (np.floor(t).astype("i8"), (t - np.floor(t)).astype("f4")); (yi, fy), (xi, fx) = g(y, 0), g(x - a, 0); W_ = np.zeros((len(y), len(x)), "f4"); A = np.zeros_like(W_)
    for dy in (0, 1):
        for dx in (0, 1):
            Y, X = yi + dy, xi + dx; ok = ((Y >= 0) & (Y < m.shape[0]))[:, None] & ((X >= 0) & (X < m.shape[1]))[None]; v = m[np.clip(Y, 0, m.shape[0] - 1)[:, None], np.clip(X, 0, m.shape[1] - 1)[None]]; z = (fy if dy else 1 - fy)[:, None] * (fx if dx else 1 - fx)[None] * (ok & (v > 0)); W_ += z; A += z * ((v.astype("f4") - 1) / 254)
    w = br[np.clip((y + .5).astype(int) // 8, 0, br.shape[0] - 1)[:, None], np.clip((x - a + .5).astype(int) // 8, 0, br.shape[1] - 1)[None]]; K_[:, 4 * c:4 * c1] = np.where((W_ > .5) & ~w, np.rint(1 + 254 * A / np.maximum(W_, 1e-3)), 0)
def holds(name, src):
    """every box that stays without a word, its margin in it: what the two tables bar for ink, the unwrap's own list, the flat slips, the readers' run's hold-outs"""
    sys.path.insert(0, H); import forbid
    un, scan, lv, um, air, bar, leave = S[name]; q = 4. ** (lv / 2); q = 2. ** lv; O = []; m = MARGIN / um
    for f in (H + "/../data/forbidden.tsv", H + "/../data/heldout-ink.tsv"):
        T = forbid.Table(f); y = [w for u, w in T.whole.get("PHerc" + name, []) if "ink" in u]
        if y: raise SystemExit(f"PHerc{name} is barred whole: {y}")
        if T.scans.get(scan[:14]) != "PHerc" + name: raise SystemExit(f"{scan} of PHerc{name}: a scan nobody has looked at (tools/forbid.py make, heldout)")
        for u, sc, lo, hi, r, why in T.box.get(scan[:14], []):
            if "ink" in u: O.append([*(lo / q - max(m, r / q)), *(hi / q + max(m, r / q))])
    top = [b[0] + m for b in O if b[3] == np.inf and b[1] == -np.inf and b[2] == -np.inf]   # (the prize's reserved third: in the table of strips as in the table of forbidden ground, or nothing is built)
    if bool(top) != bool(bar) or (bar and abs(min(top) - bar) > 2): raise SystemExit(f"PHerc{name}: the bar is {bar} in data/dense.tsv, {top} in data/forbidden.tsv")
    if src is None: return O
    if name in TOP: O.append([TOP[name], -np.inf, -np.inf, np.inf, np.inf, np.inf])
    n0 = len(O); rows = lambda f: [dict(zip(L[0], l)) for L in [[l.split("\t") for l in open(src + "/" + f, encoding="utf8").read().splitlines() if l and l[0] != "#"]] if L for l in L[1:]]
    for w in rows("never-train.tsv"):
        if "ink" in w["not_for"]: O.append([float(w[k]) - m for k in ("z0", "y0", "x0")] + [float(w[k]) + m for k in ("z1", "y1", "x1")])
    for i in (l.split("\t")[0].split("-") for l in open(H + "/../data/painted-held.tsv", encoding="utf8") if l.startswith("PHerc" + name + "-")):   # what a person painted, to judge nets by: the pieces' ground, by blocks of 32 nodes
        h, w = map(int, open(os.environ["DENSE"] + "/map.txt").read().split()); X = np.memmap(os.environ["DENSE"] + "/nodes.f4", "<f4", "r", shape=(h, w, 3)); a, b = (int(round(int(v) * 9.362 / um / 8)) for v in i[1:3]); e = int(np.ceil(1536 * 9.362 / um / 8)); n_ = len(O)
        for y in range(a, a + e, 32):
            for x in range(b, b + e, 32):
                p = X[y:y + 33, x:x + 33].reshape(-1, 3); p = p[np.isfinite(p[:, 0])]
                if len(p): O.append([*(p.min(0) - m), *(p.max(0) + m)])
        print("painted piece", "-".join(i), "nodes", (a, b), "boxes", len(O) - n_)
    n1 = len(O); O += [[float(w[k]) for k in ("z0", "y0", "x0", "z1", "y1", "x1")] for w in rows("flat-slips.tsv")]; n2 = len(O); f = H + f"/../data/dense-hold-{name}.json"
    if os.path.exists(f): O += json.load(open(f))
    print("held-out boxes: %d of the tables, %d of the unwrap's list, %d flat slips, %d more of the readers' run" % (n0, n1 - n0, n2 - n1, len(O) - n2)); return [[int(max(-1e6, min(1e6, np.floor(v) if i < 3 else np.ceil(v)))) for i, v in enumerate(b)] for b in O]
def prep(name, D):
    global M_, X_, I_, K_, J_, HW, PX
    t0 = time.time(); un, scan, lv, um, air, bar, leave = S[name]; os.makedirs(D, exist_ok=True); src = files(name, D); say = lambda *a: print("%5.0f s" % (time.time() - t0), *a, flush=True); say("fetched"); F = sorted(glob.glob(src + "/map/unroll.map*")); M_ = b"".join(open(f, "rb").read() for f in F); nl = M_.index(b"\n"); J_ = json.loads(M_[:nl]); h, w = HW = J_["h"], J_["w"]; at = nl + 1; L = []; from numcodecs import Zstd
    for k, n in enumerate(J_["xyz"]): L.append((k, at, n)); at += n
    X_ = np.memmap(D + "/nodes.f4", "<f4", "w+", shape=(h, w, 3)); K = {}; open(D + "/map.txt", "w").write(f"{h} {w}\n")
    for k, n in J_["maps"].items():
        if k in ("g", "grit"): K[k] = np.frombuffer(Zstd().decode(M_[at:at + n]), "u1").reshape(h, w)
        at += n
    with ProcessPoolExecutor(min(NP, len(L)), FORK) as e: list(e.map(_block, L))
    M_ = None; ok = np.isfinite(X_[..., 0]); g = K["g"].copy()
    if "grit" in K: g[(K["grit"] > 0) & (g > 0)] = 1
    for a, b in leave: g[:, a:b] = np.minimum(g[:, a:b], 1)
    G = np.where(ok & (K["g"] > 0), 1 + 2 * (g >= 2) + 4 * (g >= 3), 0).astype("u1"); G.tofile(D + "/grade.u8"); say(f"strip {h} x {w}; nodes {int((G > 0).sum())}, to be read {int((G & 2 > 0).sum())}, trusted {int((G & 4 > 0).sum())}")
    c = np.array([l.split()[:3] for l in open(src + "/centre-line-z-y-x.txt") if l.strip() and l[0] != "#"], float); c = c[np.argsort(c[:, 0])]; Y = np.asarray(X_[::8]); a = np.arctan2(Y[..., 1] - np.interp(Y[..., 0], c[:, 0], c[:, 1]), Y[..., 2] - np.interp(Y[..., 0], c[:, 0], c[:, 2])); r = np.hypot(Y[..., 1] - np.interp(Y[..., 0], c[:, 0], c[:, 1]), Y[..., 2] - np.interp(Y[..., 0], c[:, 0], c[:, 2])); d = np.diff(a, axis=1); d = (d + np.pi) % (2 * np.pi) - np.pi; n = np.isfinite(d).sum(0)
    with np.errstate(all="ignore"):
        import warnings; warnings.simplefilter("ignore"); m = np.nanmedian(d, 0); m[n < 5] = np.nan; i = np.arange(len(m)); f = np.isfinite(m); s = np.sign(np.nanmedian(m)); m = np.interp(i, i[f], m[f]); wind = np.concatenate([[0], np.cumsum(m * s)]) / 2 / np.pi; rr = np.nanmedian(r, 0)
    wind -= min(wind.min(), 0); wind.astype("<f4").tofile(D + "/wind.f4"); q = np.linspace(0, w - 1, 9).astype(int); say("turns %.1f; at" % wind[-1], q.tolist(), np.round(wind[q], 1).tolist(), "radius, mm", np.round([np.nanmedian(rr[max(0, j - 400):j + 400]) * um / 1000 for j in q], 1).tolist())
    PX = 8 * um / 9.362; tmp = D + "/maps.u8"; I_ = np.memmap(tmp, "u1", "w+", shape=(int(h * PX) + 8, int(w * PX) + 8)); P = sorted(glob.glob(src + "/maps/*.parquet"))
    with ProcessPoolExecutor(min(NP, 64), FORK) as e: list(e.map(_map, P))
    say(len(P), "files of maps"); K_ = np.memmap(D + "/ink.u8", "u1", "w+", shape=(4 * h, 4 * w))
    with ProcessPoolExecutor(min(NP, 64), FORK) as e: list(e.map(_ink, range(0, w, 1024)))
    k = K_[::4, ::4]; e = (G & 2 > 0); say("of the ground to be read, read %.3f; ink over .56 on %.4f of that" % ((k[e] > 0).mean(), (k[e] >= 143).sum() / max((k[e] > 0).sum(), 1))); I_ = None; os.remove(tmp)
    if walled(name, src) == "file": wall(name, D, src)
    elif name in WALL or walled(name, src): say("the wall: " + ("left as it came" if name in WALL else "marked by the strip's grades"))
    else: rim(name, D, src)
    tiles(name, D, src); say("prep done")
def _rim(a):
    """a stretch of columns: the farthest read node of every direction; then, with the depths, its nodes held out"""
    b, go, um, c = a; x = np.asarray(X_[:, b:b + 4096]); v = np.asarray(K_[::4, 4 * b:4 * (b + 4096):4]); k = np.isfinite(x[..., 0]) & (v > 0); p = x[k]; y, q = p[:, 1] - np.interp(p[:, 0], c[:, 0], c[:, 1]), p[:, 2] - np.interp(p[:, 0], c[:, 0], c[:, 2]); r = np.hypot(y, q).astype("f4"); z = np.clip(p[:, 0] // 64, 0, 1023).astype("i4"); t = ((np.arctan2(y, q) / (2 * np.pi) % 1) * 360).astype("i4") % 360
    if go is None: E = np.zeros((1024, 360), "f4"); np.maximum.at(E, (z, t), r); return E
    f = r > go[z, t]; i, j = np.nonzero(k); old = G_[i[f], j[f] + b] & 8 > 0; G_[i[f], j[f] + b] |= 8; s = v[k] >= 143; F = np.zeros((260,) * 3, bool)
    for o in range(8): u = np.floor((p[f][~old] + 40. * (2 * np.array([o >> 2 & 1, o >> 1 & 1, o & 1]) - 1)) / 128).astype("i4"); u = u[(u >= 0).all(1)]; F[u[:, 0], u[:, 1], u[:, 2]] = True
    return np.array([len(f), f.sum(), s.sum(), (s & f).sum()]), np.argwhere(F)
def rim(name, D, src, redo=False):
    """The outermost sheet that was read, as seen from outside, RIM deep: held out. There the strip follows the even wall round the scroll which the scan's mask left standing, and the readers call it ink (PHerc1667: 3.5 % of the read ground, 5.8 % of the strong ink). Outermost: within RIM of the farthest read node of its direction from the centre line, by 64 voxels of height and one degree. redo: the finished tiles it touches are thrown away, to be made anew"""
    global X_, G_, K_
    um = S[name][3]; h, w = open(D + "/map.txt").read().split(); h, w = int(h), int(w); X_ = np.memmap(D + "/nodes.f4", "<f4", "r", shape=(h, w, 3)); G_ = np.memmap(D + "/grade.u8", "u1", "r+", shape=(h, w)); K_ = np.memmap(D + "/ink.u8", "u1", "r", shape=(4 * h, 4 * w)); c = np.array([l.split()[:3] for l in open(src + "/centre-line-z-y-x.txt") if l.strip() and l[0] != "#"], float); c = c[np.argsort(c[:, 0])]
    with ProcessPoolExecutor(min(NP, 48), FORK) as e:
        E = np.max(list(e.map(_rim, [(b, None, um, c) for b in range(0, w, 4096)])), 0); a_ = np.maximum(E, 1) * 2 * np.pi / 360; q = [np.where(np.roll(E, o, 1) > 0, np.abs(np.roll(E, o, 1) - E), 0) / a_ for o in (1, -1)]; q = np.minimum(np.maximum(*q), 1.5)   # (where the wall runs aslant of the radius: deeper, and the arc's own slope on top)
        R = list(e.map(_rim, [(b, E - RIM / um * np.sqrt(1 + q * q) - q * a_, um, c) for b in range(0, w, 4096)]))
    N = sum(r[0] for r in R); F = np.zeros((260,) * 3, bool)
    for r in R: F[tuple(r[1].T)] = True
    print("the outermost sheet, %.0f um deep: %.4f of the read nodes and %.4f of the ink over .56 held out" % (RIM, N[1] / N[0], N[3] / max(N[2], 1)), flush=True)
    if redo:
        L = open(D + "/log.txt").read().splitlines(); g = lambda l: np.array(l.split()[:3], int); bad = lambda a: F[a[0]:a[0] + 2, a[1]:a[1] + 2, a[2]:a[2] + 2].any(); keep = [l for l in L if len(l.split()) == 37 and not bad(g(l))]
        for l in {tuple(g(l)) for l in L if len(l.split()) == 37 and bad(g(l))}:
            for e in np.ndindex(2, 2, 2):
                q = D + "/o/%d.%d.%d" % tuple(np.add(l, e))
                if os.path.exists(q): os.remove(q)
        open(D + "/log.txt.t", "w").write("".join(l + "\n" for l in keep)); os.replace(D + "/log.txt.t", D + "/log.txt"); print("tiles kept", len(keep), "to be made anew", len(L) - len(keep))
def _near(c):
    x = np.asarray(X_[:, c:c + 4096])[(G_[:, c:c + 4096] & 2 > 0) & (K_[:, c:c + 4096] > 0)]; F = np.zeros((130,) * 3, bool)
    for z in range(8): q = np.floor((x + 26. * (2 * np.array([z >> 2 & 1, z >> 1 & 1, z & 1]) - 1)) / 256).astype("i4"); q = q[(q >= 0).all(1)]; F[q[:, 0], q[:, 1], q[:, 2]] = True
    return np.argwhere(F)
FOLD = 6.   # voxels: a tile whose turns lie closer than this on average holds strip that is folded over itself (sheets are 8 voxels and more): what was read there belongs nowhere, and nothing is told
def _count(c):
    x, g = np.asarray(X_[:, c:c + 4096]), G_[:, c:c + 4096]; k = np.isfinite(x[..., 0]) & (g & 1 > 0); return np.bincount(np.ravel_multi_index(tuple((x[k] // 256).astype(int).clip(0, 129).T), (130,) * 3), minlength=130 ** 3)
def fold(name, D):
    """the tiles where the strip lies folded over itself, out of the list of tiles into folded.txt (tiles calls it; alone: for a list made before the rule)"""
    global X_, G_
    h, w = map(int, open(D + "/map.txt").read().split()); X_ = np.memmap(D + "/nodes.f4", "<f4", "r", shape=(h, w, 3)); G_ = np.memmap(D + "/grade.u8", "u1", "r", shape=(h, w))
    with ProcessPoolExecutor(min(NP, 48), FORK) as e: n = sum(e.map(_count, range(0, w, 4096))).reshape((130,) * 3)
    Q = np.loadtxt(D + "/tiles.txt", int, ndmin=2); m = n[tuple((Q // 2).T)]; lim = 256 ** 3 / 64 / FOLD; k = m > lim; np.savetxt(D + "/tiles.txt.t", Q[~k], "%d"); os.replace(D + "/tiles.txt.t", D + "/tiles.txt")
    with open(D + "/folded.txt", "a") as f: np.savetxt(f, np.c_[Q[k], m[k]], "%d")
    print("FOLDED", int(k.sum()), "tiles left out: the strip's turns lie closer than %g voxels there on average; nodes a tile: median %d, 99 of 100 under %d, limit %d" % (FOLD, np.median(m), np.percentile(m, 99), lim))
def tiles(name, D, src):
    """the held-out boxes, and the tiles of 256 voxels a side with read ground in them or within 26 voxels"""
    un, scan, lv, um, air, bar, leave = S[name]; h, w = open(D + "/map.txt").read().split(); h, w = int(h), int(w); X = np.memmap(D + "/nodes.f4", "<f4", "r", shape=(h, w, 3)); G = np.fromfile(D + "/grade.u8", "u1").reshape(h, w); k = np.memmap(D + "/ink.u8", "u1", "r", shape=(4 * h, 4 * w))[::4, ::4]
    os.environ["DENSE"] = D; O = holds(name, src); open(D + "/hold.txt", "w").write("".join(" ".join(map(str, b)) + "\n" for b in O)); open(D + "/head.txt", "w").write(f"{h} {w} {air} {T_UM / um}\n"); C = 256; F = np.zeros((130,) * 3, bool)
    global X_, G_, K_
    X_, G_, K_ = X, G, k
    with ProcessPoolExecutor(min(NP, 48), FORK) as e:
        for q in e.map(_near, range(0, w, 4096)): F[tuple(q.T)] = True
    Q = np.argwhere(F); H_ = np.array(O, "i8").reshape(-1, 6); Q = np.array([t for t in Q if not ((H_[:, :3] <= t * C) & (H_[:, 3:] >= t * C + C)).all(1).any()]); K = Q // 2; Q = Q[np.lexsort((Q[:, 2], Q[:, 1], K[:, 2], K[:, 1], Q[:, 0]))]; np.savetxt(D + "/tiles.txt.t", Q * 2, "%d"); os.replace(D + "/tiles.txt.t", D + "/tiles.txt"); print("TILES", len(Q), "of 256 voxels a side; z", (Q[:, 0].min() * C, Q[:, 0].max() * C + C), "bar", bar, flush=True)
    fold(name, D)
def ct(name, D):
    sys.path.insert(0, H + "/atlas"); import ct as A
    un, scan, lv, um, air, bar, leave = S[name]; Q = np.loadtxt(D + "/tiles.txt", int, ndmin=2); K = np.unique(np.concatenate([Q + [a, b, c] for a in range(-1, 3) for b in range(-1, 3) for c in range(-1, 3)]), axis=0)
    if bar: K = K[(K[:, 0] + 1) * 128 <= bar]   # (tiles end 3 mm under the bar: no chunk that reaches over it is asked for)
    t = time.time(); n = A.get(B + f"PHerc{name}/volumes/{scan}/{lv}", D + "/ct", K, int(os.environ.get("THREADS", "64"))); print("CTDONE", n, "chunks, %.1f GB in %.0f s" % (A.GOT[1] / 1e9, time.time() - t))
def left(D):
    done = {tuple(l.split()[:3]) for l in open(D + "/log.txt") if len(l.split()) == 37} if os.path.exists(D + "/log.txt") else set(); [print(l.strip()) for l in open(D + "/tiles.txt") if tuple(l.split()) not in done]
CRC = []
def crc32c(b):
    if not CRC:
        for i in range(256):
            c = i
            for _ in range(8): c = c >> 1 ^ (0x82F63B78 if c & 1 else 0)
            CRC.append(c)
    c = 0xFFFFFFFF
    for x in b: c = CRC[(c ^ x) & 255] ^ c >> 8
    return c ^ 0xFFFFFFFF
def _shard(a):
    D, Z, s, L = a; ix = np.full((8, 8, 8, 2), 2 ** 64 - 1, "<u8"); at = 0; p = "%s/c/%d/%d/%d" % (Z, *s); os.makedirs(os.path.dirname(p), exist_ok=True); h = hashlib.sha256(); N = []
    with open(p + ".t", "wb") as f:
        for k in sorted(L):
            b = open("%s/o/%d.%d.%d" % (D, *k), "rb").read(); N.append(np.frombuffer(b[-3072:], "<u2").reshape(3, 8, 8, 8)); b = b[:-3072]; ix[tuple(v % 8 for v in k)] = at, len(b); f.write(b); h.update(b); at += len(b)
        b = ix.tobytes(); b += crc32c(b).to_bytes(4, "little"); f.write(b); h.update(b)
    os.replace(p + ".t", p); return "c/%d/%d/%d" % s, at + len(b), h.hexdigest(), sorted(L), np.stack(N)
def folded(D):
    k, n = [sum(1 for l in open(f)) if os.path.exists(f) else 0 for f in (D + "/folded.txt", D + "/tiles.txt")]; return f" cubes of 256 voxels in which the strip lies folded over itself, its turns closer than {FOLD:g} voxels on average ({k} of {n + k});" if k else ""
def total(D):
    Q = {tuple(l.split()) for l in open(D + "/tiles.txt")}; R = np.array([l.split() for l in open(D + "/log.txt") if len(l.split()) == 37 and tuple(l.split()[:3]) in Q], "i8"); u, i = np.unique(R[:, :3], axis=0, return_index=True); return R[i, 3:]
def pack(name, D, O):
    un, scan, lv, um, air, bar, leave = S[name]; vol = scan.removesuffix(".zarr") + "-ink3d-v1.zarr"; Z = f"{O}/{vol}/0"; assert not os.path.exists(f"{O}/{vol}"), "pack into an empty folder"; os.makedirs(Z); m = json.load(open(D + "/ct/zarr.json")); K = [tuple(map(int, f.split("."))) for f in os.listdir(D + "/o") if re.fullmatch(r"\d+\.\d+\.\d+", f)]; q = {tuple(int(v) // 2 for v in l.split()) for l in open(D + "/tiles.txt")}; K = [k for k in K if tuple(v // 2 for v in k) in q]; Q = {}; n = len(q); T = total(D); assert len(T) == n, f"{len(T)} of {n} tiles are done"; assert T[:, 0].sum() == len(K), (T[:, 0].sum(), len(K))
    for k in K: Q.setdefault(tuple(v // 8 for v in k), []).append(k)
    ax = [dict(name=a, type="space", unit="micrometer") for a in "zyx"]; json.dump(dict(zarr_format=3, node_type="group", attributes=dict(ome=dict(version="0.5", multiscales=[dict(name="/", axes=ax, datasets=[dict(path="0", coordinateTransformations=[dict(type="scale", scale=[um] * 3)])])]))), open(f"{O}/{vol}/zarr.json", "w"))
    json.dump(dict(shape=m["shape"], data_type="uint8", chunk_grid=dict(name="regular", configuration=dict(chunk_shape=[1024] * 3)), chunk_key_encoding=dict(name="default", configuration=dict(separator="/")), fill_value=0, codecs=[dict(name="sharding_indexed", configuration=dict(chunk_shape=[128] * 3, codecs=[dict(name="volcomp", configuration=dict(q=0.0))], index_codecs=[dict(name="bytes", configuration=dict(endian="little")), dict(name="crc32c")], index_location="end"))], attributes=dict(depth_in_code=True, no_edge_counts_as_3=True), zarr_format=3, node_type="array", dimension_names=["z", "y", "x"]), open(Z + "/zarr.json", "w"))
    with ProcessPoolExecutor(min(NP, 32)) as e: R = list(e.map(_shard, [(D, Z, s, L) for s, L in sorted(Q.items())]))
    np.savez_compressed(O + "/counts.npz", k=np.array([k for r in R for k in r[3]]), n=np.concatenate([r[4] for r in R]), shape=m["shape"]); t = T.sum(0)[2:]; c = um ** 3 * 1e-9; f = lambda p: dict(bytes=os.path.getsize(O + "/" + p), sha256=hashlib.sha256(open(O + "/" + p, "rb").read()).hexdigest())
    J = dict(volume=vol, scroll="PHerc" + name, scan=f"PHerc{name}/volumes/{scan}/{lv}", um=um, unwrap=un, readers=["Reader V3", "Reader V4", "Studio"], coding={"0": "nothing is known", "1": "blank papyrus", "2": "air and voids", "3-255": "ink, (v - 1) / 254: the three nets' mean, in 63 steps; (v - 3) & 3: how deep the voxel lies under the face, 0 up to 1 voxel, 1 up to 2, 2 up to 3, 3 deeper, or not to be told: no edge shows at the face"}, depth_in_code=True, no_edge_counts_as_3=True, ink_depth_um=T_UM, air_under=air, folded=folded(D), walled=walled(name, os.environ.get("SRC") or D + "/src"), chunks=len(K), papyrus_mm3=round(float(t[16] * c)), told_mm3=round(float(t[17] * c)), ink_mm3=round(float(t[18] * c)), ink_over_56_mm3=round(float(t[19] * c), 1), blank_mm3=round(float(t[20] * c)), rays=rays(t), program=os.environ.get("COMMIT", ""))
    readme(name, O, J, t); del J["folded"], J["walled"]; J["files"] = {f"{vol}/zarr.json": f(f"{vol}/zarr.json"), f"{vol}/0/zarr.json": f(f"{vol}/0/zarr.json"), "counts.npz": f("counts.npz"), "README.md": f("README.md"), **{f"{vol}/0/{p}": dict(bytes=n, sha256=s) for p, n, s, *_ in R}}; json.dump(J, open(O + "/OK.json.t", "w"), indent=0); os.replace(O + "/OK.json.t", O + "/OK.json")
    print("PACKED", len(K), "chunks,", len(R), "shards, %.2f GB;" % (sum(r[1] for r in R) / 1e9), "papyrus told %.3f of what the tiles hold; ink over .56 %.4f of the told" % (t[17] / t[16], t[19] / t[17])); print(json.dumps(J["rays"]))
def rays(t):
    N = ("word", "hole", "not read", "another sheet's", "sheet not found"); return {a: dict(zip(N, (t[i:i + 5] / max(t[i:i + 5].sum(), 1)).round(4).tolist()), rays=int(t[i:i + 5].sum())) for a, i in (("sure ink on trusted ground", 0), ("sure ink on likely ground", 8), ("all ground", 24))}
def readme(name, O, J, t):
    a = J["rays"]["sure ink on trusted ground"]; b = J["rays"]["sure ink on likely ground"]; un, scan, lv, um, air, bar, leave = S[name]
    open(O + "/README.md", "w", encoding="utf8").write(f"""# PHerc{name}: ink as a volume

The ink of the whole unwrap `{un}`, wound back into the scroll: every voxel of `{J['volume']}/0` belongs to the same voxel of the scan `{J['scan']}` ({um} um).

**These are the answers of three nets, not checked by a person. They are a teacher for other nets, not a reading.**

**No 3D net made this volume.** Three published 2D nets read the flat, unrolled sheet; a program then put every answer back at the place in the scroll it was read from.{chr(10) * 2 + NEWS[name] if name in NEWS else ''}

| value | meaning |
|---|---|
| 0 | nothing is known |
| 1 | blank papyrus |
| 2 | air and voids |
| 3 to 255 | ink: (value - 1) / 254, the plain mean of the three nets' probabilities, in 63 steps (off by .008 at the most; over .98 it stops). The last two bits say how deep the voxel lies under the written face: (value - 3) & 3 is 0 up to 1 voxel deep, 1 up to 2, 2 up to 3, 3 deeper. It is 3 at every depth where the scan shows no edge at the face (sheets pressed together, the neighbours alone place it): there the reading may be right, but nobody can tell how deep the ink lies. Who wants thinner ink takes the voxels with a small number only. `depth_in_code: true` in `OK.json` and in the array's `zarr.json` marks the volumes that have it; in older ones these bits are part of the reading |

## How it was made

- **Ink:** Reader V3, Reader V4 and Studio read the unwrapped strip on the side that faces the core; their maps lie in `representations/predictions/ink/reader-v3-v4-studio-{un}/`. What the nets have learnt from, this scroll's own labels perhaps among it, stands there.
- **Place:** at every point of the strip we look along the sheet's normal for the place where papyrus begins behind air. The turn before and the turn after are placed at the same time, in their order, and all lie smooth along the sheet.
- **Thickness:** the ink goes {T_UM:g} um deep from that face into the sheet, solid. **This depth is our choice, not a measurement:** the flat readings do not tell how deep the ink goes. It was taken as a thickness a 3D net can learn; it covers {100 * t[18] / max(t[17], 1):.0f} % of the papyrus told here, the rest is blank.
- **Never in air:** a voxel counts as papyrus if its grey is {air} or more, or {air - 20} or more where the scan, smoothed by .7 voxels, reaches {air}. All else is air.
- **Blank:** the rest of the sheet and its back, behind ground that was read.
- **Unknown (0):** papyrus that no surface covers; ground the nets did not read or that the unwrap only bridged; surfaces that run through air; broad dark patches (mean over .45 across 4 mm);{J['folded']} all ground held back to test nets, 3 mm round it included{'; the even wall round the scroll that the scan still shows, and places without papyrus, as the unwrap marks them (`wall.npz` beside its map)' if J['walled'] == 'file' else '' if name in WALL else '; the even wall round the scroll that the scan still shows (the strip marks where it follows it)' if J['walled'] else f'; the outermost sheet the nets read, {RIM} um deep as seen from outside (there the strip follows the even wall round the scroll that the scan still shows, and the nets call that wall ink)'}{'; everything from z ' + format(TOP.get(name, int(bar - MARGIN / um)), ',') + ' upwards: the third reserved by the prize begins at z ' + format(bar, ',') + ', and nothing of it is in here' if bar else ''}.

## How far to trust it

- Of the strokes the nets are sure of (over .56), on ground the unwrap trusts, **{100 * a['word']:.1f} %** stand in the volume. {100 * a['hole']:.1f} % fall on holes, for {100 * (a["another sheet's"] + a['sheet not found']):.1f} % the sheet was not found (unknown, not blank). On ground graded likely: {100 * b['word']:.1f} %.
- Of the papyrus in the parts covered, {100 * t[17] / t[16]:.0f} % is told; {100 * t[19] / max(t[17], 1):.2f} % of that is ink over .56.
- Where sheets are pressed together, ink may lie on the neighbour of its true sheet.
{'- At its outer end the strip follows the even wall round the scroll that the scan still shows. That is no papyrus. The nets call hardly any of it ink (.1 % of the ink over .56 lies on the outermost .1 mm), and it was left as it came.' + chr(10) if name in WALL and J['walled'] != 'file' else ''}
## Credit and licences

| What | By | Licence |
|---|---|---|
| [Reader V3](https://huggingface.co/domenicor046/reader-v3), [Reader V4](https://huggingface.co/domenicor046/reader-v4) | Domenico Russo | MIT |
| [Studio](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt), soft-loss release of 23 October 2026 | Priyank Aranke | maps CC BY-NC 4.0 |
| The scan | Giorgio Angelotti et al., [Vesuvius Challenge](https://scrollprize.org/data) | the challenge's data terms |

Studio's answers are part of every ink value here, so this volume is for non-commercial use with credit (CC BY-NC 4.0).

## Files

- `{J['volume']}`: zarr v3, shards of 1024^3, chunks of 128^3, codec volcomp at q 0 (exact).
- `counts.npz`: papyrus, ink over half and air in every block of 16^3.
- `OK.json`: size and sha256 of every file, and the figures above.

Made by `src/dense.c` and `tools/dense.py` of our program for the ink prize.
""")
def note(name, D, O):
    """the README anew, with its sum in OK.json"""
    J = json.load(open(O + "/OK.json")); J["folded"] = folded(D); J["walled"] = walled(name, os.environ.get("SRC") or D + "/src"); readme(name, O, J, total(D).sum(0)[2:]); del J["folded"], J["walled"]; b = open(O + "/README.md", "rb").read(); J["files"]["README.md"] = dict(bytes=len(b), sha256=hashlib.sha256(b).hexdigest()); json.dump(J, open(O + "/OK.json.t", "w"), indent=0); os.replace(O + "/OK.json.t", O + "/OK.json")
def _bound(c):
    x = np.asarray(E_[:, c:c + 4096]); h, w = x.shape[:2]; o = np.full((-(-h // 16), -(-w // 16), 6), np.nan, "f4"); import warnings; warnings.simplefilter("ignore")
    for i in range(o.shape[0]):
        y = x[16 * i:16 * i + 17].reshape(-1, w, 3); lo, hi = np.nanmin(y, 0), np.nanmax(y, 0); e = np.arange(0, w, 16); o[i, :, :3] = np.fmin.reduceat(lo, e, 0); o[i, :, 3:] = np.fmax.reduceat(hi, e, 0)
    return o
def _box(a):
    from zr import read
    vol, D, l, air, HB = a; o = np.array(l[:3], int) * 128; N = 256; V = read(vol, *map(int, o), N, N, N); A = read(D + "/ct", *map(int, o), N, N, N); R = {g: np.zeros(6, "i8") for g in ("trusted", "likely")}; h, w = E_.shape[:2]; HB = HB[((HB[:, :3] - 8 < o + N) & (HB[:, 3:] + 8 > o)).all(1)]
    for i, j in np.argwhere(((BB_[..., :3] < o + N - 12) & (BB_[..., 3:] > o + 12)).all(-1)):
        E = np.asarray(E_[16 * i:16 * i + 17, 16 * j:16 * j + 17]); G = np.asarray(G_[16 * i:16 * i + 17, 16 * j:16 * j + 17]); q4 = lambda f, x: f(f(x[:-1, :-1], x[1:, 1:]), f(x[1:, :-1], x[:-1, 1:])); a, b = np.nonzero(q4(np.logical_and, ((E > o + 12) & (E < o + N - 12)).all(-1)) & (q4(np.bitwise_and, G) & 2 > 0) & (q4(np.bitwise_or, G) & 8 == 0))
        if not len(a): continue
        q = np.cross(E[a, b + 1] - E[a, b], E[a + 1, b] - E[a, b]); q /= np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-6); tr = G[a, b] & 4 > 0
        for s in (0, 2):
            for t in (0, 2):
                m = I_[4 * (16 * i + a) + s, 4 * (16 * j + b) + t]; k = m >= 143
                if not k.any(): continue
                aa, bb, qq, tt = a[k], b[k], q[k], tr[k]; P = E[aa, bb] * (1 - s / 4) * (1 - t / 4) + E[aa + 1, bb] * s / 4 * (1 - t / 4) + E[aa, bb + 1] * (1 - s / 4) * t / 4 + E[aa + 1, bb + 1] * s / 4 * t / 4; out = ~((P[:, None] >= HB[None, :, :3] - 8) & (P[:, None] <= HB[None, :, 3:] + 8)).all(-1).any(1); Y = np.floor(P[None] + np.arange(-6, 5)[:, None, None] * qq[None] + .5).astype(int) - o; z = V[Y[..., 0], Y[..., 1], Y[..., 2]]; ink = np.where(z > 2, z, 0).max(0)
                for g, k in (("trusted", tt & out), ("likely", ~tt & out)): no = k & (ink == 0); bl = (z == 1).any(0); un = (z == 0).any(0); R[g] += [k.sum(), (k & (ink >= 128)).sum(), (k & (ink > 0) & (ink < 128)).sum(), (no & bl).sum(), (no & ~bl & un).sum(), (no & ~bl & ~un).sum()]
    return l[:3], R["trusted"], R["likely"], np.array([(V > 2).sum(), ((V > 2) & (A < air - 20)).sum(), ((V > 2) & (A < air)).sum()])
def check(name, D, O, n=10, seed=1):
    """n tiles by lot, of those with ink: the volume read back by nt_arr where the strip's points lie, 6 voxels before the strip's own surface to 4 behind it: what stands there where the readers were sure"""
    global E_, G_, I_, BB_
    sys.path.insert(0, H); un, scan, lv, um, air, bar, leave = S[name]; h, w, *_ = open(D + "/head.txt").read().split(); h, w = int(h), int(w); E_ = np.memmap(D + "/nodes.f4", "<f4", "r", shape=(h, w, 3)); G_ = np.memmap(D + "/grade.u8", "u1", "r", shape=(h, w)); I_ = np.memmap(D + "/ink.u8", "u1", "r", shape=(4 * h, 4 * w)); vol = f"{O}/{scan.removesuffix('.zarr')}-ink3d-v1.zarr/0"; L = [l.split() for l in open(D + "/log.txt")]; L = [l for l in L if len(l) == 37 and int(l[5]) + int(l[13]) > 2000]; rg = np.random.default_rng(seed); HB = np.loadtxt(D + "/hold.txt", ndmin=2).reshape(-1, 6)
    with ProcessPoolExecutor(min(NP, 64), FORK) as e: BB_ = np.concatenate(list(e.map(_bound, range(0, w, 4096))), 1)
    with ProcessPoolExecutor(min(NP, 32), FORK) as e: R = list(e.map(_box, [(vol, D, L[j], air, HB) for j in rg.permutation(len(L))[:n]]))
    f = lambda c: "ink %.3f, weak %.3f, blank %.4f, unknown %.3f, air %.3f" % tuple(c[1:] / max(c[0], 1))
    for i, g in ((1, "trusted"), (2, "likely")):
        c = sum(r[i] for r in R); q = np.array([r[i][3] / r[i][0] for r in R if r[i][0] > 50]); print(f"CHECK {name} {g}: {c[0]} sure points in {len(R)} boxes: {f(c)}; blank by box: median %.4f, over .01 in %d of the %d boxes with more than 50 points" % (np.median(q) if len(q) else 0, (q > .01).sum(), len(q)))
        if i == 1: [print("   box", l, int(r[0]), f(r)) for l, r, *_ in sorted(R, key=lambda r: -r[1][3])[:10]]
    c = sum(r[3] for r in R); print("cells of ink %d: under %d: %d, under %d: %.4f" % (c[0], air - 20, c[1], air, c[2] / max(c[0], 1)))
if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "left": left(a[1])
    elif a[0] == "rim": rim(a[1], a[2], os.environ.get("SRC") or a[2] + "/src", True)
    elif a[0] == "fold": fold(a[1], a[2])
    elif a[0] == "wall": wall(a[1], a[2], os.environ.get("SRC") or a[2] + "/src")
    elif a[0] == "tiles": tiles(a[1], a[2], os.environ.get("SRC") or a[2] + "/src")
    elif a[0] == "check": check(*a[1:4], *map(int, a[4:]))
    else: dict(prep=prep, ct=ct, pack=pack, note=note)[a[0]](*a[1:])
