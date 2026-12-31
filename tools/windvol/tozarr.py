"""tozarr.py DIR WINDZARR [THREADS]: turns a finished folder of a dense winding volume (windvol.py's READY) from layers/ into dense.zarr, one zarr v3 group in volcomp, half the bytes, no loss:
  WINDZARR (src/windzarr.c, built) writes it and compares every cell with the layers; only when it says ok are the layers taken away and README.txt, readwind.py and files.tsv brought up to date. Run again after a stop: goes on where it was. Last line: ZARR DIR and its size."""
import concurrent.futures as C, hashlib, os, re, shutil, subprocess, sys
D, X = sys.argv[1].rstrip("/"), sys.argv[2]; T = sys.argv[3] if len(sys.argv) > 3 else str(max(2, (os.cpu_count() or 4) // 2)); Z = D + "/dense.zarr"; H = os.path.dirname(os.path.abspath(__file__))
if os.path.isdir(D + "/layers"):
    if os.path.exists(Z): shutil.rmtree(Z)
    r = subprocess.run([X, D, Z, "--threads", T], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True); l = r.stdout.strip().split("\n")[-1]; print(l, flush=True)
    if r.returncode or not l.startswith("ok") or not os.path.exists(Z + "/zarr.json"): sys.exit("tozarr: not converted, the layers stay")
    shutil.rmtree(D + "/layers")
if not os.path.exists(Z + "/zarr.json"): sys.exit("tozarr: neither layers nor a finished dense.zarr in " + D)
t = open(D + "/README.txt", encoding="utf-8").read(); n = 0
for a, b in ((r"\(cells; numpy and zstandard\)", "(cells; numpy, zarr and volcomp_zarr 1.5.0 or later, from github.com/SuperOptimizer/volume-compressor)"),
             (r"layers/zNNNNN: [^\n]*?written down in readwind\.py\.", "dense.zarr: one zarr v3 group, two arrays on one grid of cells, chunks of 128^3 in shards of 1024^3, codec volcomp: winding (int32: W x 256, exact, 0 where the kind is 5) and kinds (uint8). A chunk that is missing lies wholly outside the scroll. src/windzarr.h of github.com/SuperOptimizer/max reads it in C.")):
    t, k = re.subn(a, lambda m: b, t); n += k
if n != 2 and "dense.zarr: one zarr v3 group" not in t: sys.exit("tozarr: the README has not the lines it should")
open(D + "/README.txt", "w", encoding="utf-8", newline="\n").write(t); r = [p for p in (H + "/../readwind.py", H + "/readwind.py") if os.path.exists(p)]
if r: shutil.copyfile(r[0], D + "/readwind.py")
def sha(f):
    s = hashlib.sha256()
    with open(f"{D}/{f}", "rb") as g:
        while b := g.read(1 << 22): s.update(b)
    return s.hexdigest()
F = sorted(os.path.relpath(os.path.join(d, f), D).replace(os.sep, "/") for d, _, fs in os.walk(D) for f in fs if f != "files.tsv")
with C.ThreadPoolExecutor(8) as e: S = list(e.map(sha, F))
open(D + "/files.tsv", "w", newline="\n").write("path\tbytes\tsha256\n" + "".join(f"{f}\t{os.path.getsize(f'{D}/{f}')}\t{h}\n" for f, h in zip(F, S)))
print(f"ZARR {D} {sum(os.path.getsize(f'{D}/{f}') for f in F) / 1e9:.2f} GB, {len(F)} files")
