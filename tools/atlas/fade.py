"""fade.py MAPS OUT [JOBS]: a strip's map files (ink.py's, one a chunk) without the seams between their pieces.
strip.py reads pieces of 736 pixels every 640, and each map column holds a piece's own ground alone, cut in the middle of the 96 pixels it shares with a neighbour. The nets answer a little differently near a rim, so the cut shows as a straight line every 640 pixels (measured on PHerc0846A: a jump of 8.1 grey levels there, .7 beside it).
ink.py keeps what lies outside the cut in the columns *_rim (the piece's whole raster, 0 on its own ground; ptop, pleft, pheight, pwidth say where that raster lies). Here every pixel becomes the mean of all pieces that answered there, in logits, each net for itself; a piece's weight rises from 0 at its rim to 1 at 96 pixels in.
OUT holds the same files with the same columns but the rims, so whatever draws or counts maps takes them as they are. The same ground counts as read as before. A pixel that one piece alone answered keeps its value to the bit; files without rims (before 29 December 2026) may lie among the others: the fade then runs over the 48 pixels that the neighbour with a rim has."""
import glob, os, sys
import numpy as np
import pyarrow as pa, pyarrow.parquet as pq, zstandard
from concurrent.futures import ProcessPoolExecutor
SH = 96; GEO = ("top", "left", "height", "width"); PGEO = ("ptop", "pleft", "pheight", "pwidth"); X = None   # X: (whole rasters' places [n, 4], own grounds' [n, 4], first piece of each file, {(piece, column): packed bytes})
def cols(f): return [n[:-4] for n in pq.read_schema(f).names if n.endswith("_rim")]
def places(f):
    t = pq.read_table(f, columns=[*GEO, *(PGEO if cols(f) else ())]); g = np.stack([t.column(k).to_numpy() for k in GEO], 1).astype(np.int64); return (np.stack([t.column(k).to_numpy() for k in PGEO], 1).astype(np.int64) if cols(f) else g), g
def lies(p, q):
    """which of the rectangles q [n, 4] (top, left, height, width) meet p"""
    return (q[:, 0] < p[0] + p[2]) & (q[:, 0] + q[:, 2] > p[0]) & (q[:, 1] < p[1] + p[3]) & (q[:, 1] + q[:, 3] > p[1])
def rims(a):
    """a file's rims, packed; of the pieces NEED names (their own grounds overlap: the last row and column of a strip lie closer) the whole raster"""
    f, i0, need = a; K = cols(f); o = {}; C = zstandard.ZstdCompressor(level=1)
    if not K: return o
    i = i0
    for b in pq.ParquetFile(f).iter_batches(16, columns=[*GEO, *PGEO, *(k for c in K for k in (c, c + "_rim"))]):
        for r in b.to_pylist():
            for c in K:
                v = np.frombuffer(r[c + "_rim"], "u1").reshape(r["pheight"], r["pwidth"])
                if i in need: v = v.copy(); y, x = r["top"] - r["ptop"], r["left"] - r["pleft"]; v[y:y + r["height"], x:x + r["width"]] = np.frombuffer(r[c], "u1").reshape(r["height"], r["width"])
                o[i, c] = C.compress(v.tobytes())
            i += 1
    return o
def ramp(a, n, lo, hi):
    """weights along one side, for the pixels lo .. hi, of a raster that begins at a and is n long"""
    x = np.arange(lo, hi) - a + .5; return np.clip(np.minimum(x, n - x) / SH, 1e-3, 1).astype("f4")
def lo(v): p = np.clip((v.astype("f4") - 1) / 254, 1 / 508, 1 - 1 / 508); return np.log(p / (1 - p))
def file(a):
    f, i0, out = a; W, G, _, R = X; s = pq.read_schema(f); K = sorted({c for _, c in R} & set(s.names)); t = pq.read_table(f, columns=[n for n in s.names if not n.endswith("_rim") and n not in PGEO]); D = zstandard.ZstdDecompressor(); new = {c: [] for c in K}; n = 0
    for j in range(t.num_rows):
        i = i0 + j; g = G[i]; T, L, h, w = map(int, g); B = [int(b) for b in np.flatnonzero(lies(g, W)) if b != i]; me = ramp(W[i, 0], W[i, 2], T, T + h)[:, None] * ramp(W[i, 1], W[i, 3], L, L + w)[None]
        for c in K:
            v = np.frombuffer(t.column(c)[j].as_buffer(), "u1").reshape(h, w); num = den = None
            for b in B:
                if (b, c) not in R: continue
                y, x, H, V = map(int, W[b]); q = np.frombuffer(D.decompress(R[b, c]), "u1").reshape(H, V); y0, y1, x0, x1 = max(y, T), min(y + H, T + h), max(x, L), min(x + V, L + w); q = q[y0 - y:y1 - y, x0 - x:x1 - x]; m = q > 0
                if not m.any(): continue
                if num is None: num, den = me * lo(v), me.copy(); hit = np.zeros((h, w), bool)
                u = ramp(y, H, y0, y1)[:, None] * ramp(x, V, x0, x1)[None] * m; z = np.s_[y0 - T:y1 - T, x0 - L:x1 - L]; num[z] += u * lo(np.maximum(q, 1)); den[z] += u; hit[z] |= m
            if num is not None: hit &= v > 0; n += int(hit.sum()); v = np.where(hit, np.clip(np.rint(1 + 254 / (1 + np.exp(-num / den))), 1, 255), v).astype("u1")
            new[c].append(v.tobytes())
    for c in K: t = t.set_column(t.column_names.index(c), c, pa.array(new[c], t.schema.field(c).type))
    o = os.path.join(out, os.path.basename(f)); pq.write_table(t, o + ".t", compression="zstd", compression_level=3, row_group_size=32, use_dictionary=False); os.replace(o + ".t", o); return n, t.num_rows
def main(maps, out, jobs=8):
    """returns the pieces and the share of their answers that was blended; None where no file has a rim (OUT is not written then)"""
    global X
    F = sorted(glob.glob(maps + "/*.parquet"))
    if not any(cols(f) for f in F): return None
    os.makedirs(out, exist_ok=True); P = [places(f) for f in F]; W, G = (np.concatenate([p[k] for p in P]) for k in (0, 1)); A = np.r_[0, np.cumsum([len(p[0]) for p in P])].tolist(); need = {i for i, g in enumerate(G) if lies(g, G).sum() > 1}; R = {}
    J = [(f, i, {k for k in need if i <= k < e}) for f, i, e in zip(F, A, A[1:])]
    if jobs > 1 and os.name == "posix":
        import multiprocessing as mp; fork = mp.get_context("fork")   # (the packed rims are shared, not copied)
        with ProcessPoolExecutor(jobs, mp_context=fork) as e: [R.update(r) for r in e.map(rims, J)]
        X = W, G, A, R
        with ProcessPoolExecutor(jobs, mp_context=fork) as e: N = list(e.map(file, [(f, i, out) for f, i in zip(F, A)]))
    else: [R.update(rims(j)) for j in J]; X = W, G, A, R; N = [file((f, i, out)) for f, i in zip(F, A)]
    k = len({c for _, c in R}); own = int((G[:, 2] * G[:, 3]).sum()) * k; X = None; return sum(n for _, n in N), sum(n for n, _ in N) / own, sum(map(len, R.values()))
def jumps(maps):
    """for each column of answers: the mean step between neighbouring pixels where two pieces' own grounds touch, and at eight lines inside each piece, in grey levels of 254"""
    o, inside, n = {}, {}, np.s_   # (of every piece its four outermost lines alone: all pieces of a long strip whole were 50 GB)
    def step(p, q): m = (p > 0) & (q > 0); return int(np.abs(p[m].astype(int) - q[m]).sum()), int(m.sum())
    for f in sorted(glob.glob(maps + "/*.parquet")):
        K = [c for c in pq.read_schema(f).names if c.endswith("_core")]
        for t in pq.ParquetFile(f).iter_batches(16, columns=[*GEO, *K]):
            for r in t.to_pylist():
                for c in K:
                    v = np.frombuffer(r[c], "u1").reshape(r["height"], r["width"]); o.setdefault(c, {})[r["top"], r["left"]] = v.shape, *(v[e].copy() for e in (n[:, 0], n[:, -1], n[0], n[-1])); b = inside.setdefault(c, [0, 0])
                    for k in (100, 211, 333, 507):
                        if k + 1 < min(v.shape):
                            for d in (step(v[:, k], v[:, k + 1]), step(v[k], v[k + 1])): b[0] += d[0]; b[1] += d[1]
    S = {}
    for c, P in o.items():
        a = [0, 0]
        for (y, x), (s, _, right, _, low) in P.items():
            for q, e, i in ((P.get((y, x + s[1])), right, 1), (P.get((y + s[0], x)), low, 3)):
                if q is not None and q[i].shape == e.shape: d = step(q[i], e); a[0] += d[0]; a[1] += d[1]
        S[c] = a[0] / a[1] if a[1] else float("nan"), inside[c][0] / inside[c][1] if inside[c][1] else float("nan"), a[1]
    return S
if __name__ == "__main__":
    if sys.argv[1] == "jumps": [print("%-10s at the joins %.2f, beside them %.2f (%d pixels)" % (c, *v)) for c, v in jumps(sys.argv[2]).items()]
    else: r = main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8); print("FADED %d pieces, %.3f of the answers blended, rims %.2f GB packed" % (r[0], r[1], r[2] / 1e9) if r else "NO RIMS: nothing written")
