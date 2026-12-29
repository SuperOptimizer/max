"""uv.py DIR [N0 N1]: where the vertices of ATLAS-30K's patches lie on the corpus' own flat pictures (flatten_size_px, width and height), by range requests like xyz.py: DIR/uv/N.bin + N.idx.npy (row, off, H, W, zlib length, width, height, zlib length of the triangles). u and v times width and height in 1/64 pixel, coded as xyz.py codes its grids; the triangles' flags (1: a c b, 2: b c d) as bytes"""
import os, sys, time, zlib; A = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, A)
import numpy as np, pyarrow.parquet as pq, rr
from concurrent.futures import ThreadPoolExecutor
from meta import B, Q
from xyz import grid
OUT=os.environ.get("LEAVE_OUT","PHercParis4")   # (Paris 4 came last, into files made anew)
def enc(g): o = np.diff(g, axis=2, prepend=np.zeros_like(g[:, :, :1])).astype("<i4"); return zlib.compress(o.view("u1").reshape(-1, 4).T.tobytes(), 6)
def dec(b, h, w): return np.cumsum(np.frombuffer(zlib.decompress(b), "u1").reshape(4, -1).T.copy().view("<i4").reshape(2, h, w), axis=2, dtype="i4")
class Flat:
    """(file, row) -> u v in pixels of the flat picture [2, h, w], triangles [h - 1, w - 1], width, height"""
    def __init__(s, d): s.d = d; s.i = {}
    def __call__(s, f, r):
        if f not in s.i: s.i[f] = {int(a[0]): a[1:] for a in np.load(f"{s.d}/{f}.idx.npy")}
        o, h, w, n, W, H, t = map(int, s.i[f][r])
        with open(f"{s.d}/{f}.bin", "rb") as b: b.seek(o); q = dec(b.read(n), h, w) / 64.; t = np.frombuffer(zlib.decompress(b.read(t)), "u1").reshape(h - 1, w - 1)
        return q, t, W, H
if __name__ == "__main__":
    D = sys.argv[1]; F = range(*map(int, sys.argv[2:4])) if len(sys.argv) > 3 else range(59); os.makedirs(D + "/uv", exist_ok=True); t0 = time.time(); C3 = ("u", "v", "triangles", "flatten_size_px")
    def one(i):
        o = f"{D}/uv/{i}"
        if os.path.exists(o + ".idx.npy"): return 0
        t = pq.read_table(f"{D}/parts/{i}.parquet", columns=["scroll"])["scroll"].to_pylist()
        if all(s == OUT for s in t): return 0
        r = Q(B + f"surfaces/train-{i:05d}-of-00059.parquet"); f = pq.ParquetFile(r, pre_buffer=False); I = []; n = 0; row = 0
        with open(o + ".bin", "wb") as w:
            for g in range(f.metadata.num_row_groups):
                m = f.metadata.row_group(g); k = m.num_rows
                if any(s != OUT for s in t[row:row + k]):
                    for part in (("u", "v", "triangles"), ("flatten_size_px",)):
                        C = [m.column(c) for c in range(m.num_columns) if m.column(c).path_in_schema.split(".")[0] in part]; a = min(min(c.data_page_offset, c.dictionary_page_offset or 1 << 60) for c in C); e = max(min(c.data_page_offset, c.dictionary_page_offset or 1 << 60) + c.total_compressed_size for c in C); b = bytearray(e - a); r.p = a; got = 0
                        while got < e - a: got += rr.R.readinto(r, memoryview(b)[got:])
                        r.c = {**(r.c if part[0] != "u" else {}), a: bytes(b)}
                    r.p = 0; T = f.read_row_group(g, columns=list(C3)).to_pydict()
                    for j in range(k):
                        if t[row + j] == OUT: continue
                        W, H = map(int, T["flatten_size_px"][j]); q = np.stack([grid(T["u"][j]) * W, grid(T["v"][j]) * H]); q = np.rint(np.nan_to_num(q, nan=-1) * 64).astype("i4"); z = enc(q); y = zlib.compress(grid(T["triangles"][j]).astype("u1").tobytes(), 6); assert grid(T["triangles"][j]).shape == (q.shape[1] - 1, q.shape[2] - 1); I.append((row + j, n, q.shape[1], q.shape[2], len(z), W, H, len(y))); w.write(z + y); n += len(z) + len(y)
                row += k
        np.save(o + ".idx.npy", np.array(I, "i8")); print(i, len(I), "%.0f MB kept, all got %.0f MB, %.0f s" % (n / 1e6, rr.R.got / 1e6, time.time() - t0), flush=True); return len(I)
    with ThreadPoolExecutor(int(os.environ.get("J", "12"))) as e: print("UVDONE", sum(e.map(one, F)))
