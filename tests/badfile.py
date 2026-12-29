"""tests/badfile.py DIR: the trainer meets damaged files (--dry, on the CPU). A volume and its labels in 128^3 zstd chunks; then one label chunk cut to 255 bytes and one CT chunk of noise. The crops that touch neither must be the same bytes' worth,
the others replaced within their item and named in bad.tsv; a volume all of damaged chunks must end the run"""
import glob, json, os, subprocess, sys
import numpy as np
from numcodecs import Zstd
D = sys.argv[1].replace("\\", "/"); X = os.path.abspath("out/train.exe" if os.name == "nt" else "out/train"); N = (512, 384, 384); rs = np.random.RandomState(1); C = Zstd(3)
def vol(p, a, c=128):
    os.makedirs(p, exist_ok=True); json.dump(dict(zarr_format=2, shape=a.shape, chunks=[c] * 3, dtype="|u1", compressor={"id": "zstd", "level": 3}, fill_value=0, order="C", filters=None), open(p + "/.zarray", "w"))
    for z in range(0, N[0] * c // 128, c):
        for y in range(0, a.shape[1], c):
            for x in range(0, a.shape[2], c): open(f"{p}/{z // c}.{y // c}.{x // c}", "wb").write(C.encode(a[z:z + c, y:y + c, x:x + c].copy()))
def run(k, n=300):
    for f in glob.glob(f"{D}/{k}/*.tsv"): os.remove(f)
    p = subprocess.run([X, D + "/l.tsv", f"{D}/{k}", "--p", "96", "--dry", str(n)], capture_output=True, text=True, env={**os.environ, "MCUDA_BACKEND": "cpu"}); r = lambda f: [l.rstrip("\n").split("\t") for l in open(f"{D}/{k}/{f}")] if os.path.exists(f"{D}/{k}/{f}") else []
    return p, r("dry.tsv"), r("bad.tsv")
for k in "ab":
    ct = rs.randint(60, 200, N).astype(np.uint8); la = np.where(ct > 128, 255, 1).astype(np.uint8); vol(f"{D}/{k}-ct", ct); vol(f"{D}/{k}-la", la); vol(f"{D}/{k}-lc", la[::8, ::8, ::8], 16)
open(D + "/l.tsv", "w", newline="\n").write("".join(f"{k}\t{D}/{k}-ct\t-\t-\t-\t1\t9.6\tx\t{D}/{k}-la,{D}/{k}-lc\t1\n" for k in "ab"))
p, good, bad = run("r1"); assert p.returncode == 0 and len(good) == 300 and not bad, p.stderr[-500:]
f, g = D + "/a-la/1.1.1", D + "/a-ct/3.0.2"; keep = [open(q, "rb").read() for q in (f, g)]; open(f, "wb").write(keep[0][:255]); open(g, "wb").write(rs.bytes(len(keep[1])))
p, got, bad = run("r2"); assert p.returncode == 0 and len(got) == 300, p.stderr[-500:]; num = {b[0] for b in bad}; w = [b[5] for b in bad]
assert 0 < len(num) < 150 and all(b[1] == "a" for b in bad) and any("1.1.1" in q for q in w) and any("3.0.2" in q for q in w) and all("1.1.1" in q or "3.0.2" in q for q in w), bad[:3]
assert all((a == b) != (b[0] in num) for a, b in zip(good, got)) and [a[1] for a in good] == [b[1] for b in got]
for q, b in zip((f, g), keep): open(q, "wb").write(b)
assert run("r3")[1] == good
for q in glob.glob(D + "/b-ct/*.*.*"): open(q, "wb").write(b"damaged")
p, got, bad = run("r4"); assert p.returncode and "eight cells" in p.stderr, p.stderr[-500:]
print(f"ok: {len(num)} of 300 crops replaced and named, the rest as before; mended, all as before; a volume that is all damage ends the run")
