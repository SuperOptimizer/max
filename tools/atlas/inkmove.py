"""inkmove.py small|three IN OUT PLAN UW UM [--jobs 16] [--old H,W]: the public ink maps of a strip whose turns were counted anew, moved with it (PLAN: uw move's OUT.plan; UW: the program; UM: the scan's voxel): nothing is read again, each answer goes where its papyrus went.
small: IN/map.u8.zst and map.json (tools/flat/quick.py) -> the same in OUT. three: IN/*.parquet, one file or a thousand (tools/atlas/ink.py; faded first over their rims by fade.py, as the pictures are) -> OUT/NET/map.u8.zst and map.json for v3, v4 and st, each net on its own.
pictures OUT MAP [MAP ..] --strips strips.tsv --um UM --foot TEXT: as the readers' pictures, half size, one for each of the strip's own archives, and overview.jpg; of several maps the mean, where all have read.
A map: a byte a pixel of 9.362 um, 0 not read, else p = (value - 1) / 252 in 64 steps, a zstd frame for each 1,024 rows."""
import glob, json, os, struct, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, zstandard as zs
UMP = 9.362; B = 1024; A = sys.argv; opt = lambda k, d: A[A.index(k) + 1] if k in A else d; JOBS = int(opt("--jobs", "16"))
STEP = np.array([0] + [1 + 4 * round(63 * (v - 1) / 252) if v < 254 else 253 for v in range(1, 256)], "u1")
def pack(raw, h, w, f):
    M = np.memmap(raw, "u1", "r", shape=(h, w)); F = []; at = 0; n = np.zeros(256, "i8")
    def one(r): c = STEP[M[r:r + B]]; return zs.ZstdCompressor(9).compress(c), sum(np.bincount(x, minlength=256) for x in c)   # (row by row: bincount makes eight bytes of each, 11 GB of a frame)
    with open(f + ".t", "wb") as o, ThreadPoolExecutor(min(JOBS, 4)) as e:
        for r, (b, k) in zip(range(0, h, B), e.map(one, range(0, h, B))): o.write(b); F.append([r, min(B, h - r), at, len(b)]); at += len(b); n += k
    os.replace(f + ".t", f); return F, n
def move(raw, h, w, out, plan, uw, um, more):
    os.makedirs(out, exist_ok=True); t = raw + ".moved"; r = subprocess.run([uw, "move", "--pic", raw, str(h), str(w), plan, t, "--per", repr(8 * um / UMP)], capture_output=True, text=True, env=dict(os.environ, UW_THREADS=str(JOBS))); print(r.stdout.strip(), r.stderr.strip(), flush=True); assert r.returncode == 0
    H, W, P0, C0, h0, w0 = struct.unpack("<6q", open(plan, "rb").read(48)); hn, wn = h + round((H - h0) * 8 * um / UMP), w + round((W - w0) * 8 * um / UMP); assert os.path.getsize(t) == hn * wn; F, n = pack(t, hn, wn, out + "/map.u8.zst"); v = np.arange(256)
    J = dict(more, rows=hn, columns=wn, pixel_um=UMP, form="u8, row after row: 0 not read, else p = (value - 1) / 252, in 64 steps; zstd, a frame for each 1,024 rows (frames: first row, rows, first byte, bytes), all of them one after another are the whole map", frames=F, row_0="the strip's upper edge as the surface has it", column_0="at the core", cm2=round(float(n[1:].sum()) * (UMP * 1e-4) ** 2, 1), share_over_half=round(float(n[v > 127].sum() / max(n[1:].sum(), 1)), 5), moved="read on the strip as it was before its turns were counted anew, then moved with the papyrus; not read again")
    json.dump(J, open(out + "/map.json", "w"), indent=1); print(out, hn, wn, J["cm2"], "cm2, over half", J["share_over_half"], flush=True); return t, hn, wn
def pictures():
    H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, H + "/../flat", H + "/..", H + "/../rent"]; import quick, strippic as sp; out = A[2]; D = []
    for a in A[3:]:
        if a.startswith("--"): break
        D.append((a, json.load(open(a + "/map.json"))))
    J = D[0][1]; h, w = J["rows"], J["columns"]; V = np.zeros((h // 2, w // 2), "u1"); assert all((j["rows"], j["columns"]) == (h, w) for _, j in D)
    def one(i):
        R = []
        for d, j in D: r, n, at, l = j["frames"][i]; q = open(d + "/map.u8.zst", "rb"); q.seek(at); R.append(np.frombuffer(zs.ZstdDecompressor().decompress(q.read(l), max_output_size=n * w), "u1").reshape(n, w))
        ok = R[0] > 0; m = R[0].astype("u2")
        for x in R[1:]: ok &= x > 0; m += x
        m = np.where(ok, (m + len(R) // 2) // len(R), 0).astype("u1")[:n // 2 * 2, :w // 2 * 2]; q = lambda a: a[0::2, 0::2] + a[0::2, 1::2] + a[1::2, 0::2] + a[1::2, 1::2]; c = q((m > 0).astype("u2")); V[r // 2:r // 2 + n // 2] = np.where(c > 0, np.clip((q(m.astype("u2")) + c // 2) // np.maximum(c, 1), 1, 255), 0)
    with ThreadPoolExecutor(min(JOBS, 6)) as e: list(e.map(one, range(len(J["frames"]))))
    f = 4 * float(opt("--um", "")) / UMP; cm = UMP * 2e-4 * f; W = (V.shape[1] * 2 - 1) / (2 * f) + 1; W = int(W + .5); os.makedirs(out + "/pictures", exist_ok=True); foot = "The side that faces the core, seen from the core (no mirror image); z falls downwards. " + opt("--foot", "")
    def pic(l):   # the cuts of the strip's own archives, columns from the core
        a, e = max(0, round(W - (float(l[1]) + float(l[2])) / cm)), round(W - float(l[1]) / cm); v = V[:, int(a * f):int(np.ceil(e * f))]; (v > 0).any() and sp.frame(np.ascontiguousarray(sp.soft(v)[:, ::-1]), a, e, cm, True, foot=foot).save(f"{out}/pictures/{l[0].replace('strip', 'ink')}.jpg", quality=85)
    with ThreadPoolExecutor(4) as e: list(e.map(pic, [l.split("\t") for l in open(opt("--strips", "")).read().splitlines()[1:]]))
    quick.book(V, out); print("PICTURES", out, V.shape, "columns", W)
def main():
    if A[1] == "pictures": return pictures()
    way, IN, OUT, plan, uw, um = A[1:7]; um = float(um); os.makedirs(OUT, exist_ok=True); tmp = OUT + "/raw.u8"
    if way == "small":
        J = json.load(open(IN + "/map.json")); h, w = J["rows"], J["columns"]; M = np.memmap(tmp, "u1", "w+", shape=(h, w)); f = IN + "/map.u8.zst"
        def one(x): r, n, at, l = x; q = open(f, "rb"); q.seek(at); M[r:r + n] = np.frombuffer(zs.ZstdDecompressor().decompress(q.read(l), max_output_size=n * w), "u1").reshape(n, w)
        with ThreadPoolExecutor(min(JOBS, 8)) as e: list(e.map(one, J["frames"]))
        M.flush(); del M; t, *_ = move(tmp, h, w, OUT, plan, uw, um, {k: v for k, v in J.items() if k not in ("frames", "rows", "columns", "cm2", "share_over_half")}); os.remove(tmp); os.remove(t); return
    import pyarrow.parquet as pq
    h0, w0 = struct.unpack("<6q", open(plan, "rb").read(48))[4:]; h, w = (int(np.ceil((v - 1) * 8 * um / UMP)) + 1 for v in (h0, w0)); F = sorted(glob.glob(IN + "/*.parquet"))
    for net in ("v3", "v4", "st"):
        if os.path.exists(f"{OUT}/{net}/map.json"): continue   # done by an earlier run
        M = np.memmap(tmp, "u1", "w+", shape=(h, w)); k = net + "_core"
        def lay(f):
            n = 0
            for b in pq.ParquetFile(f).iter_batches(8, columns=["top", "left", "width", "mask", k]):
                for r in b.to_pylist(): y, x = r["top"], r["left"]; v = STEP[np.frombuffer(r[k], "u1").reshape(-1, r["width"])]; v = np.where(np.frombuffer(r["mask"], "u1").reshape(v.shape) > 0, v, 0)[:h - y, :w - x]; d = M[y:y + v.shape[0], x:x + v.shape[1]]; d[v > 0] = v[v > 0]; n += 1
            return n
        with ThreadPoolExecutor(JOBS) as e: print(net, sum(e.map(lay, F)), "pieces", flush=True)
        M.flush(); del M; t, *_ = move(tmp, h, w, f"{OUT}/{net}", plan, uw, um, dict(net=net)); os.remove(tmp); os.remove(t)
if __name__ == "__main__": main()
