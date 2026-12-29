"""fade.py: tools/atlas/fade.py on made-up pieces: one smooth field, every piece's answer shifted by a constant of its own, pieces of 736 every 640 as strip.py cuts them, the last row and column closer. The joins must vanish, unread ground stay unread, a lone piece keep its bytes, and files without rims go along.   python tests/fade.py"""
import os, sys, tempfile
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H + "/tools/atlas"); import fade
N, ST, h, w = 736, 640, 736 + 2 * 640 + 144, 736 + 3 * 640 + 144; G = np.random.default_rng(3); y, x = np.mgrid[:h, :w]; F = .4 * np.sin(y / 90) * np.cos(x / 70) - .8; hole = (y - 900) ** 2 + (x - 1300) ** 2 < 150 ** 2; step = lambda n: sorted({*range(0, n - N, ST), n - N})
def rows(rim):
    G = np.random.default_rng(3); o = []
    for r in step(h):
        for c in step(w):
            o_ = {}; a, b = (0 if r == 0 else 48), (N if r == h - N else 688); d, e = (0 if c == 0 else 48), (N if c == w - N else 688)
            for k in ("v3_core", "v4_core", "st_core"):
                p = 1 / (1 + np.exp(-(F[r:r + N, c:c + N] + G.normal() * .25))); v = np.where(hole[r:r + N, c:c + N], 0, 1 + 4 * np.rint(63 * p)).astype("u1"); o_[k] = v[a:b, d:e].tobytes(); v[a:b, d:e] = 0
                if rim(r, c): o_[k + "_rim"] = v.tobytes()
            o.append(dict(id=f"r{r}-c{c}", top=r + a, left=c + d, height=b - a, width=e - d, **(dict(ptop=r, pleft=c, pheight=N, pwidth=N) if rim(r, c) else {}), mask=b"x", **o_))
    return o
def write(R, d):   # a file a column of pieces
    os.makedirs(d); [pq.write_table(pa.Table.from_pylist([r for r in R if r["id"].endswith(f"-c{c}")]), f"{d}/c{c:04d}.parquet") for c in step(w)]
def sheet(d, k="v3_core"):
    S = np.zeros((h, w), "u1"); same = True
    for f in sorted(os.listdir(d)):
        for r in pq.read_table(f"{d}/{f}").to_pylist(): q = S[r["top"]:r["top"] + r["height"], r["left"]:r["left"] + r["width"]]; v = np.frombuffer(r[k], "u1").reshape(q.shape); m = (q > 0) & (v > 0); same &= bool((np.abs(q[m].astype(int) - v[m]) <= 1).all()); q[:] = np.maximum(q, v)
    return S, same
if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as t:
        write(rows(lambda r, c: True), t + "/a"); n = fade.main(t + "/a", t + "/faded-a", 1); print("faded", n); a, b = fade.jumps(t + "/a"), fade.jumps(t + "/faded-a"); print(a, b, sep="\n"); assert n[0] == len(step(h)) * len(step(w))
        for k in a: assert a[k][0] > 5 and b[k][0] < 1.3 * b[k][1] + .3, k
        for k in a: S, same = sheet(t + "/faded-a", k); assert same and ((S > 0) == ~hole).all()   # (pieces that lie over one another say the same, to the rounding; the hole stays)
        T = np.abs(np.diff(sheet(t + "/faded-a")[0].astype(int), axis=1)); T[hole[:, 1:] | hole[:, :-1]] = 0; print("greatest step along the strip", T.max(), "before", np.where(hole[:, 1:] | hole[:, :-1], 0, np.abs(np.diff(sheet(t + "/a")[0].astype(int), axis=1))).max()); assert T.max() <= 6
        O, P = sheet(t + "/a")[0], sheet(t + "/faded-a")[0]; assert (O[200:500, 100:600] == P[200:500, 100:600]).all()   # (one piece alone: to the bit)
        assert set(pq.read_schema(t + "/faded-a/c0000.parquet").names) == {"id", "top", "left", "height", "width", "mask", "v3_core", "v4_core", "st_core"}
        write(rows(lambda r, c: c != 640), t + "/m"); fade.main(t + "/m", t + "/faded-m", 1); m, M = fade.jumps(t + "/m"), fade.jumps(t + "/faded-m"); print("one column of pieces without rims", m["v3_core"], M["v3_core"]); assert M["v3_core"][0] < .6 * m["v3_core"][0]
        write(rows(lambda r, c: False), t + "/n"); assert fade.main(t + "/n", t + "/none", 1) is None and not os.path.exists(t + "/none")
    print("ALL WELL")
