"""move.py OLDMAPS NODEMAP.npz NEWDIR OUT TMP [--off 2.5] [--fill 1.5] [--band 200] [--jobs 8]: ink maps of an older laid strip moved onto a newer one of the same scroll and scan, where both lie on the same sheet; nothing is read again.
OLDMAPS: the older strip's maps (ink.py's BOX-NN.parquet). NODEMAP: for every STEP-th node of the new strip its row and column on the old one (fractions; nan: none), and off, how far the two surfaces lie apart along the normal (cells of 2 voxels); entries over --off are not used. NEWDIR: the new strip's strip.json and plan.json (strip.py). OUT: a parquet a chunk of the plan, in ink.py's form; TMP: about the size of OLDMAPS.
A pixel takes the shift (old place less new) of its nearest entry, at most --fill entries off, blended with those of the entries round it that say the same within 1 node: where the old strip jumps to another turn nothing is blended across. The nets' answers are taken between the four old pixels round the place, and only where all four were read; the mask says 1 where one of them was near an edge.
The new strip's own ground (grade, grit, columns left out) decides what counts, as if it had been read. A pixel is 9.362 um as in ink.py: 8 a node where the scan's voxel is that, else voxel / 9.362 times as many. Both strips lie on the same scan. NEWDIR's plan may hold only the pieces that are to be moved (way/again.py cut)"""
import collections, json, os, pickle, sys, time
import numpy as np
import pyarrow as pa, pyarrow.parquet as pq
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import strip
K = [f"{n}_{s}" for s in ("core", "outer") for n in ("v3", "v4", "st")]
def opt(k, d): return type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
def bucket(a):
    """one of the old maps' files cut into bands of W columns of pixels: TMP/bBAND-FILE.pkl"""
    import zstandard
    M, f, T, W = a; O = {}
    if os.path.exists(f"{T}/{f}.done"): return
    q = pq.ParquetFile(f"{M}/{f}"); have = [k for k in K if k in q.schema_arrow.names]   # (most maps hold the side of the core only)
    for b in q.iter_batches(16, columns=["top", "left", "width", "mask"] + have):
        b = {k: b.column(k) for k in b.schema.names}
        for j in range(len(b["top"])):
            y, x, w = (b[k][j].as_py() for k in ("top", "left", "width")); a = [np.frombuffer(b[k][j].as_buffer(), "u1").reshape(-1, w) if k in b else None for k in ["mask"] + K]; a = np.stack([np.zeros_like(a[0]) if v is None else v for v in a])
            for i in range(x // W, (x + w - 1) // W + 1): u, v = max(0, i * W - x), min(w, (i + 1) * W - x); O.setdefault(i, []).append((y, x + u - i * W, a[:, :, u:v].copy()))
    for i, L in O.items(): open(f"{T}/b{i:05d}-{f}.pkl", "wb").write(zstandard.ZstdCompressor(1).compress(pickle.dumps(L, 4)))
    open(f"{T}/{f}.done", "w").close()
class Mover:
    """what one process needs: the node map's shifts, the new strip, and the old maps' bands it looked at last"""
    def __init__(m, M, nm, D, O, T, off, fill, B):
        z = np.load(nm); m.s = strip.Strip(D); m.O, m.T, m.W, J = O, T, B * 8, m.s.J; assert "um" not in z or abs(float(z["um"]) - J["um"]) < 1e-6, "another scan"; m.px = 2 * J["um"] / 9.362; m.X = 4 * m.px; m.st = int(z["step"]); m.hO = int(np.ceil(int(z["old"][0]) * m.X)) + 1; row, col = z["row"], z["col"]; m.ok = np.isfinite(row) & (np.abs(z["off"]) <= off); e = np.indices(row.shape, np.float32) * m.st; m.DY, m.DX = np.where(m.ok, row - e[0], np.nan), np.where(m.ok, col - e[1], np.nan)
        d, (a, b) = ndi.distance_transform_edt(~m.ok, return_indices=True); near = d <= fill; m.ny, m.nx = np.where(near, m.DY[a, b], np.nan), np.where(near, m.DX[a, b], np.nan); m.C = collections.OrderedDict(); m.B = collections.defaultdict(list); [m.B[int(f[1:6])].append(f) for f in os.listdir(T) if f[0] == "b" and f.endswith(".pkl")]
    def old(m, i):   # a band of the old strip
        import zstandard
        if i not in m.C:
            v = np.zeros((m.hO + 8, m.W, 8), "u1")   # (a pixel's mask and six answers side by side: one look-up of 8 bytes)
            for f in m.B.get(i, []):
                for y, x, k in pickle.loads(zstandard.ZstdDecompressor().decompress(open(f"{m.T}/{f}", "rb").read())): v[y:y + k.shape[1], x:x + k.shape[2], :7] = np.moveaxis(k[:, :v.shape[0] - y], 0, -1)
            m.C[i] = v.reshape(-1).view("<u8")
            while len(m.C) > 8: m.C.popitem(False)
        m.C.move_to_end(i); return m.C[i]
    def piece(m, i, t):
        """one piece of the new strip: its row for the parquet (None: nothing moved), pixels that count, of them moved"""
        s, st, ok, DY, DX, W = m.s, m.st, m.ok, m.DY, m.DX, m.W; r0, c0 = divmod(i, 1000000); A, bb, c, ee = s.own(i); X8 = m.X; H = int(365 * m.px); g = lambda i_, v: round((i_ + v) * X8) - round(i_ * X8); a8 = [g(r0, A), min(g(r0, bb), H), g(c0, c), min(g(c0, ee), H)]; cnt, _ = s.pixels(i, H, H, m.px); cnt = cnt[a8[0]:a8[1], a8[2]:a8[3]]; n = int(cnt.sum())
        if not n or not np.isfinite(m.ny[r0 // st:(r0 + 92) // st + 2, c0 // st:(c0 + 92) // st + 2]).any(): return None, n, 0
        y, x = np.meshgrid(np.arange(a8[0], a8[1]) / X8 + r0, np.arange(a8[2], a8[3]) / X8 + c0, indexing="ij"); shp = y.shape; at = np.flatnonzero(cnt.ravel()); y, x = y.ravel()[at], x.ravel()[at]   # (only the pixels that count)
        fy, fx = y / st, x / st; iy, ix = np.minimum(np.rint(fy).astype(int), ok.shape[0] - 1), np.minimum(np.rint(fx).astype(int), ok.shape[1] - 1); by, bx = m.ny[iy, ix], m.nx[iy, ix]; w = np.zeros(len(y), np.float32); sy, sx = np.zeros_like(w), np.zeros_like(w); u, v = np.floor(fy).astype(int), np.floor(fx).astype(int)
        for j in (0, 1):
            for k in (0, 1):
                p, q = np.minimum(u + j, ok.shape[0] - 1), np.minimum(v + k, ok.shape[1] - 1); ey, ex = DY[p, q], DX[p, q]; g = (np.abs(ey - by) < 1) & (np.abs(ex - bx) < 1); ww = np.where(g, (1 - abs(fy - u - j)) * (1 - abs(fx - v - k)), 0); w += ww; sy += np.where(g, ww * ey, 0); sx += np.where(g, ww * ex, 0)
        k = w > 1e-3; Y = (y + np.where(k, sy / np.maximum(w, 1e-3), by)) * X8; X = (x + np.where(k, sx / np.maximum(w, 1e-3), bx)) * X8; go = np.flatnonzero(np.isfinite(Y) & (Y >= 0) & (Y < m.hO - 1) & (X >= 0)); at, Y, X = at[go], Y[go], X[go]; Yf, Xf = np.floor(Y).astype(int), np.floor(X).astype(int); R = np.zeros((cnt.size, 7), "u1")
        for band in np.unique(Xf // W).tolist():
            q = np.flatnonzero(Xf // W == band); V = m.old(band); y0, x0 = Yf[q], Xf[q] - band * W; dy, dx = (Y[q] - y0).astype(np.float32), (X[q] - Xf[q]).astype(np.float32)
            def at4(yy, xx):
                v = V[yy * W + np.minimum(xx, W - 1)]; o = np.flatnonzero(xx >= W)
                if len(o): v[o] = m.old(band + 1)[yy[o] * W]
                return v.view("u1").reshape(-1, 8)
            val = np.zeros((len(q), 7), np.float32); lo = np.full(len(q), 9, "u1")
            for g, w_ in ((at4(y0, x0), (1 - dy) * (1 - dx)), (at4(y0, x0 + 1), (1 - dy) * dx), (at4(y0 + 1, x0), dy * (1 - dx)), (at4(y0 + 1, x0 + 1), dy * dx)): val += g[:, :7] * w_[:, None]; np.minimum(lo, g[:, 0], out=lo)
            val = 1 + 4 * np.rint((val - 1) / 4); val[:, 0] = lo; val[lo == 0] = 0; R[at[q]] = val.astype("u1")
        R = R.T; got = int((R[0] > 0).sum())
        return dict(id=t["id"], grade=s.J["grade"], z=t["z"], top=round(r0 * X8) + a8[0], left=round(c0 * X8) + a8[2], height=shp[0], width=shp[1], **{k: R[1 + j].tobytes() for j, k in enumerate(K) if j < 3 or R[4:].any()}, mask=R[0].tobytes()) if got else None, n, got
def start(*a): global MV; os.nice(0) if os.name == "posix" else None; MV = Mover(*a)
def some(a):
    """a run of pieces, sorted by column: their rows by chunk to TMP, and what was moved"""
    import zstandard; k, L = a; G = collections.defaultdict(list); o = []
    for i, name, t in L:
        r, n, g = MV.piece(i, t); o.append((i, n, g))
        if r: G[name].append(r)
    for c, r in G.items(): open(f"{MV.T}/part-{c}-{k:05d}.p", "wb").write(zstandard.ZstdCompressor(3).compress(pickle.dumps(r, 4)))   # (as they are they took 32 GB for half of PHerc0846A)
    json.dump(o, open(f"{MV.T}/ran-{k:05d}.t", "w")); os.replace(f"{MV.T}/ran-{k:05d}.t", f"{MV.T}/ran-{k:05d}.json"); return o
def last(a): write(*a)
def main():
    from multiprocessing import Pool
    M, nm, D, O, T = sys.argv[1:6]; off, fill, B, NP = opt("--off", 2.5), opt("--fill", 1.5), opt("--band", 200), opt("--jobs", 8); os.makedirs(O, exist_ok=True); os.makedirs(T, exist_ok=True); t0 = time.time()
    with Pool(NP) as p: list(p.imap_unordered(bucket, [(M, f, T, B * 8) for f in sorted(os.listdir(M)) if f.endswith(".parquet")]))
    print("bucketed", round(time.time() - t0), "s", flush=True)
    z = np.load(nm); zc = z["col"]; st = int(z["step"])
    def where(i): r_, c_ = divmod(i, 1000000); a = zc[r_ // st:(r_ + 92) // st + 1, c_ // st:(c_ + 92) // st + 1]; a = a[np.isfinite(a)]; return int(np.median(a)) // B if len(a) else -1   # by the old strip's bands: few are loaded twice
    ran = {int(f[4:9]): json.load(open(f"{T}/{f}")) for f in os.listdir(T) if f.startswith("ran-") and f.endswith(".json")}; [os.remove(f"{T}/{f}") for f in os.listdir(T) if f.startswith("part-") and int(f[-7:-2]) not in ran]; P = json.load(open(D + "/plan.json")); J = json.load(open(D + "/strip.json")); L = [(q[1], q[2], q[3]) for q in sorted(((where(t["row"]), t["row"], c["name"], t) for c in P for t in c["t"]), key=lambda q: q[:2])]; o = [x for q in ran.values() for x in q]; cm = (9.362e-4) ** 2
    with Pool(NP, start, (M, nm, D, O, T, off, fill, B)) as p:
        for j, r in enumerate(p.imap_unordered(some, [(k, L[k:k + 120]) for k in range(0, len(L), 120) if k not in ran])):
            o += r
            if j % 20 == 0: print(len(o), "of", len(L), "pieces, moved %.0f of %.0f cm2" % (sum(x[2] for x in o) * cm, sum(x[1] for x in o) * cm), round(time.time() - t0), "s", flush=True)
        list(p.imap_unordered(last, [(O, T, c["name"], [], J) for c in P]))
    json.dump(o, open(T + "/rest.json", "w")); n, g = sum(x[1] for x in o), sum(x[2] for x in o); print("MOVED %.0f of %.0f cm2 of the new strip's ground (%.3f)" % (g * cm, n * cm, g / n), len(os.listdir(O)), "files,", round(time.time() - t0), "s")
def write(O, T, k, r, J):
    import zstandard
    for f in sorted(os.listdir(T)):
        if f.startswith(f"part-{k}-"): r = pickle.loads(zstandard.ZstdDecompressor().decompress(open(f"{T}/{f}", "rb").read())) + r; os.remove(f"{T}/{f}")
    if not r: return
    for k_ in K[3:]:   # (a file has the outer side's columns when one of its pieces has them)
        if any(k_ in q for q in r): [q.setdefault(k_, bytes(len(q["mask"]))) for q in r]
    t = pa.Table.from_pylist(sorted(r, key=lambda q: (q["left"], q["top"]))).replace_schema_metadata(dict(scan=J["scan"].rstrip("/").split("/volumes/")[-1], voxel_um="%.3f" % J["um"], studio_window="128", nets="v3 v4 st", moved="from the maps of the older strip, not read again")); pq.write_table(t, f"{O}/{k}.parquet.t", compression="zstd", compression_level=6, row_group_size=32, use_dictionary=False); os.replace(f"{O}/{k}.parquet.t", f"{O}/{k}.parquet")
if __name__ == "__main__": main()
