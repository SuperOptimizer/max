"""nets.py: the teachers on patches' layers through nwc's inksdk. Input of all: 17 layers with the papyrus first and the side that is read last.
flat(X, ck, W): Reader V3's build (V3, V4, KALAMOS S's two nets) on windows W [n][17][384][384], one window a place, laid side by side in one volume (inksdk --crop 384 --cstride 384: every window alone, no neighbour, no empty edge): u8 [n][384][384], 1 + round(254 p).
studio(X, ck, S, tile): Studio on whole patches S (list of [17][h][w]), 128 pixels of nothing between them, its usual windows of 128 at stride 64: list of u8 [h][w], 0 not read."""
import os, subprocess, tempfile
import numpy as np
SHM = os.environ.get("ATLAS_TMP") or ("/dev/shm" if os.path.isdir("/dev/shm") else None); ENV = {}
STAYS = os.environ.get("INKSDK_STAYS") is not None   # each net's program stays loaded from chunk to chunk and writes bytes itself (nwc with tools/atlas/studio-fast.patch: --jobs -, --u8)
PROGS = {}
def ask(X, prof, ck, a, line):
    """one volume to a program that stays: FILE D H W OUT [ASK]; its output up to the answer"""
    k = (prof, ck, a); p = PROGS.get(k); L = []
    if p is None or p.poll() is not None: p = PROGS[k] = subprocess.Popen([X, "run", prof, "--ckpt", ck, *a, "--u8", "--jobs", "-"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", env={**os.environ, **ENV})
    try: p.stdin.write(line + "\n"); p.stdin.flush()
    except OSError: pass
    for l in p.stdout:
        L.append(l)
        if l.startswith("inksdk: done"): return "".join(L)
        if l.startswith("inksdk: failed"): break
    p.kill(); p.wait(); PROGS.pop(k, None); raise SystemExit(prof + ": " + "".join(L)[-2500:])
def close():
    for p in PROGS.values():
        try: p.stdin.close(); p.wait(20)
        except (OSError, subprocess.TimeoutExpired): p.kill()
    PROGS.clear()
def run(X, prof, ck, V, *a, vol=None, wanted=None):
    """V: the volume, or with vol its file (then only V's shape is used); wanted: Studio's --ask, an array or its file"""
    with tempfile.TemporaryDirectory(dir=SHM) as T:
        if vol is None: V.tofile(T + "/v.u8")
        if wanted is not None and not isinstance(wanted, str): wanted.tofile(T + "/ask.u8"); wanted = T + "/ask.u8"
        maps = lambda: {n: np.fromfile(f"{T}/{n}.u8", np.uint8).reshape(V.shape[1:]) for n in ("forward", "reverse") if os.path.exists(f"{T}/{n}.u8")}
        if STAYS: log = ask(X, prof, ck, a, " ".join(map(str, (vol or T + "/v.u8", *V.shape, T, *([wanted] if wanted is not None else []))))); return maps(), log
        if wanted is not None: a = (*a, "--ask", wanted)
        r = subprocess.run([X, "run", prof, "--ckpt", ck, "--vol", vol or T + "/v.u8", *map(str, V.shape), "--out", T, *a], capture_output=True, text=True, env={**os.environ, **ENV})
        if r.returncode: raise SystemExit(r.stdout[-1500:] + r.stderr[-1500:])
        ok = np.fromfile(T + "/valid.u8", np.uint8).reshape(V.shape[1:]) > 0 if os.path.exists(T + "/valid.u8") else True; f = lambda n: np.where(ok, np.clip(np.rint(1 + 254 * np.fromfile(f"{T}/{n}.f32", np.float32).reshape(V.shape[1:])), 1, 255), 0).astype(np.uint8); return {n: f(n) for n in ("forward", "reverse") if os.path.exists(f"{T}/{n}.f32")}, r.stdout
class Mosaic:
    """n windows laid side by side in one file (once for all the nets that take them)"""
    def __init__(s, n, f=None): s.n = n; s.G = max(1, int(np.ceil(n ** .5))); sh = (17, -(-n // s.G) * 384, s.G * 384); s.f = f; s.V = np.memmap(f, np.uint8, "w+", shape=sh) if f else np.zeros(sh, np.uint8)
    def put(s, i, w): s.V[:, i // s.G * 384:i // s.G * 384 + 384, i % s.G * 384:i % s.G * 384 + 384] = w
def flat(X, ck, W, dir="f", batch=4, prof="ink_9um@reader-v3", extra=()):
    if not isinstance(W, Mosaic): q = W; W = Mosaic(len(q)); [W.put(i, w) for i, w in enumerate(q)]
    n, G = W.n, W.G; m, log = run(X, prof, ck, W.V, "--dir", dir, "--crop", "384", "--cstride", "384", "--batch", str(batch), *extra, vol=W.f); o = {k: np.stack([v[i // G * 384:i // G * 384 + 384, i % G * 384:i % G * 384 + 384] for i in range(n)]) for k, v in m.items()}; return (o["forward" if dir == "f" else "reverse"] if dir != "b" else o), log
INNER = os.environ.get("INK_STUDIO_INNER") is not None
def shelves(S, W, g=128):
    """places on multiples of 64, so that Studio's windows fall as they do on a patch alone. INK_STUDIO_INNER (tools/atlas/inner.patch): only windows that lie whole inside a patch's raster (its sides are multiples of 64: patch.tiles), which starts 16 pixels before such a multiple; the outer 16 pixels get no answer"""
    if INNER: at, H = shelves0([s for s in S], W - 48, 64); return {i: (y + 48, x + 48) for i, (y, x) in at.items()}, H + 64
    return shelves0(S, W, g)
def shelves0(S, W, g):
    O = sorted(range(len(S)), key=lambda i: -S[i].shape[1]); at = {}; y = x = h = 0
    for i in O:
        a, b = S[i].shape[1:]
        if x and x + b > W: y, x, h = -(-(y + h + g) // 64) * 64, 0, 0
        at[i] = (y, x); x = -(-(x + b + g) // 64) * 64; h = max(h, a)
    return at, -(-(y + h) // 64) * 64
TILE = os.environ.get("STUDIO_TILE")   # 128 or 256 (nwc with tools/atlas/studio-fast.patch): windows placed piece by piece, whole inside each, only those whose middle holds ground that is asked for
class Board:
    """Studio's pieces S (list of [17][h][w]) laid side by side for --ask, in the file f (else in memory), and beside it which pixels are wanted (keep; all where there is none); the CT is shown whole. Can be made while the card still reads the chunk before"""
    def __init__(s, S, keep=None, f=None, width=8192):
        W = max(width, max(q.shape[2] for q in S) + 128); W = -(-W // 64) * 64; at, H = shelves0([q for q in S], W - 48, 64); s.at = [(at[i][0] + 48, at[i][1] + 48, *S[i].shape[1:]) for i in range(len(S))]; H += 64; s.f = f
        s.V = np.memmap(f, np.uint8, "w+", shape=(17, H, W)) if f else np.zeros((17, H, W), np.uint8); A = np.zeros((H, W), np.uint8)
        for i, (y, x, h, w) in enumerate(s.at): q = np.s_[y:y + h, x:x + w]; np.maximum(S[i], 1, out=s.V[(np.s_[:], *q)]); A[q] = 1 + (keep[i] if keep else 1)
        s.A = A
        if f: s.V.flush(); s.A = f + ".ask"; A.tofile(s.A)
    def remove(s): s.V = None; [os.remove(q) for q in (s.f, s.A) if s.f]
def board(X, ck, B, dir="f", extra=()):
    """Studio on a Board: list of u8 [h][w]"""
    m, log = run(X, "studio@softloss-20261023", ck, B.V, "--dir", dir, "--tile", TILE, *extra, vol=B.f, wanted=B.A)
    f = lambda v: [v[y:y + h, x:x + w] for y, x, h, w in B.at]; o = {k: f(v) for k, v in m.items()}; return (o["forward" if dir == "f" else "reverse"] if dir != "b" else o), log
def studio(X, ck, S, dir="f", width=8192, extra=(), keep=None):
    if TILE: return board(X, ck, Board(S, keep, width=width), dir, extra)
    W = max(width, max(s.shape[2] for s in S)); W = -(-W // 64) * 64; at, H = shelves(S, W); V = np.zeros((17, H, W), np.uint8)
    for i, (y, x) in at.items(): V[:, y:y + S[i].shape[1], x:x + S[i].shape[2]] = np.maximum(S[i], 1) * (keep[i] if keep else 1) if INNER else S[i]   # keep: what of each it is shown (windows that touch the rest are not read)
    m, log = run(X, "studio@softloss-20261023", ck, V, "--dir", dir, *extra); f = lambda v: [v[at[i][0]:at[i][0] + S[i].shape[1], at[i][1]:at[i][1] + S[i].shape[2]] for i in range(len(S))]; o = {k: f(v) for k, v in m.items()}; return (o["forward" if dir == "f" else "reverse"] if dir != "b" else o), log
def blend(P, M, sel=None, T=384):
    """a patch's windows (P.ty x P.tx, maps M; sel: which of them M holds) into its raster y0..y1, x0..x1, weighted with the nets' own bell"""
    a = np.sin(np.pi * (np.arange(T) + .5) / T) ** 2; w = np.maximum(np.outer(a, a), 1e-3); s = np.zeros((P.y1 - P.y0, P.x1 - P.x0)); d = s.copy(); A = [(y, x) for y in P.ty for x in P.tx]; k = 0
    for j in range(len(A)) if sel is None else sel:
        for y, x in (A[j],): q = np.s_[y - P.y0:y - P.y0 + T, x - P.x0:x - P.x0 + T]; s[q] += w * (M[k].astype(np.float32) - 1) / 254; d[q] += w; k += 1
    return (s / np.maximum(d, 1e-9)).astype(np.float32)
