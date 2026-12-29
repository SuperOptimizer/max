"""tests/softlabel.py DIR: soft labels (v = 1 + 254 p, 0 unknown) as a label volume, as the teachers' mean over a whole fragment comes. On the CPU: a crop's target holds the volume's own values and nothing between them, unknown stays unknown, a list of a soft item at half
the crops and a hard one keeps its shares, and a hold-out box is kept away from"""
import json, os, subprocess, sys
import numpy as np
from numcodecs import Zstd
D = sys.argv[1].replace("\\", "/"); X = os.path.abspath("out/train.exe" if os.name == "nt" else "out/train"); N = (1536, 384, 384); rs = np.random.RandomState(1); C = Zstd(3)
def vol(p, a, c=128):
    os.makedirs(p, exist_ok=True); json.dump(dict(zarr_format=2, shape=a.shape, chunks=[c] * 3, dtype="|u1", compressor={"id": "zstd", "level": 3}, fill_value=0, order="C", filters=None), open(p + "/.zarray", "w"))
    for z in range(0, a.shape[0], c):
        for y in range(0, a.shape[1], c):
            for x in range(0, a.shape[2], c): open(f"{p}/{z // c}.{y // c}.{x // c}", "wb").write(C.encode(a[z:z + c, y:y + c, x:x + c].copy()))
S = [1, 40, 77, 128, 200, 255]; ct = rs.randint(60, 200, N).astype(np.uint8); la = np.zeros(N, np.uint8); y = np.arange(N[1]) % 16
for k, v in enumerate(S): la[:, (y >= 4) & (y < 8), k * 64:(k + 1) * 64] = v
la[:, (y >= 8) & (y < 10)] = 2; hard = np.where(la > 2, 255, la)
vol(D + "/ct", ct); vol(D + "/ct2", ct)
for n, a in (("soft", la), ("hard", hard)): vol(f"{D}/{n}", a); vol(f"{D}/{n}-c8", a.reshape(N[0] // 8, 8, N[1] // 8, 8, N[2] // 8, 8).max((1, 3, 5)), 16)
open(D + "/h.tsv", "w").write("0 0 0 128 384 384\n"); open(D + "/l.tsv", "w", newline="\n").write(f"soft\t{D}/ct\t-\t-\t{D}/h.tsv\t50\t9.6\tx\t{D}/soft,{D}/soft-c8\t1\nhard\t{D}/ct2\t-\t-\t-\t50\t9.6\tx\t{D}/hard,{D}/hard-c8\t1\n")
p = subprocess.run([X, D + "/l.tsv", D, "--p", "96", "--dry", "200"], capture_output=True, text=True, env={**os.environ, "MCUDA_BACKEND": "cpu"}); assert p.returncode == 0, p.stderr[-800:]
R = [l.split("\t") for l in open(D + "/dry.tsv")]; n = sum(r[1] == "soft" for r in R); assert n == 100, n; assert min(int(r[2]) for r in R if r[1] == "soft") - 48 >= 128 + 2.5e3 / 9.6 - 65   # (a cell's corner; its crop keeps 2.5 mm from the box)
seen = 0
for k in range(16):
    t = np.fromfile(f"{D}/crop-{k}.u8", np.uint8).reshape(2, 96, 96, 96)[1]; u = set(np.unique(t)); want = set(S) if R[k][1] == "soft" else {1, 255}; assert u <= want | {0, 2}, (R[k][1], u); seen += R[k][1] == "soft" and len(u & {40, 77, 128, 200}) > 0; assert .6 < (t == 0).mean() < .65 + .02
assert seen; print(f"ok: {seen} soft crops hold the volume's own values, {n} of 200 crops soft")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../tools")); from softmap import table
T = table(); assert list(T[:3]) == [0, 1, 2] and T[1 + 66] == 1 and T[1 + 181] == 255 and (np.diff(T[3:].astype(int)) >= 0).all() and 2 not in T[3:]
import shutil; shutil.rmtree(D + "/mapped", ignore_errors=True); q = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../tools/softmap.py"), D + "/soft", D + "/mapped"], capture_output=True, text=True); assert q.returncode == 0, q.stderr
assert (np.frombuffer(C.decode(open(D + "/mapped/3.1.1", "rb").read()), np.uint8) == T[np.frombuffer(C.decode(open(D + "/soft/3.1.1", "rb").read()), np.uint8)]).all(); print("ok, softmap:", q.stdout.strip())
