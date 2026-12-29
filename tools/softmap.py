"""softmap.py IN.zarr OUT.zarr [LO HI (.26 .71)]: a soft label volume (v = 1 + 254 p; 0 unknown, 2 blank by place) with the teachers' mean p stretched: LO and under is blank, HI and over is ink, between them a line. The defaults are the three teachers' own blank and ink
cutoffs on PHerc0841 (docs/labels.md), averaged as their mean is: (2 x .28 + .21) / 3 and (2 x .64 + .85) / 3. 0 and 2 stay. Prints the counts before and after"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from numcodecs import get_codec
def table(lo=.26, hi=.71):
    p = (np.arange(256) - 1) / 254; t = 1 + np.rint(254 * np.clip((p - lo) / (hi - lo), 0, 1)); t[t == 2] = 1; t[:3] = 0, 1, 2; return t.astype(np.uint8)
def one(x):
    a, b, f, T, c = x; C = get_codec(c) if c else None; q = open(f"{a}/{f}", "rb").read(); v = np.frombuffer(C.decode(q) if C else q, np.uint8); w = T[v].tobytes(); open(f"{b}/{f}", "wb").write(C.encode(w) if C else w); return np.bincount(v, minlength=256)
if __name__ == "__main__":
    a, b = sys.argv[1:3]; T = table(*map(float, sys.argv[3:5])); os.makedirs(b); m = json.load(open(a + "/.zarray")); assert m["dtype"] == "|u1" and not m["filters"]; H = np.zeros(256, np.int64)
    json.dump(m, open(b + "/.zarray", "w"))
    with ProcessPoolExecutor(int(os.environ.get("JOBS", "4"))) as e: H += sum(e.map(one, [(a, b, f, T, m["compressor"]) for f in sorted(os.listdir(a)) if not f.startswith(".")], chunksize=16))
    f = H.copy(); f[[0, 2]] = 0; g = np.bincount(T, f, 256); n = max(f.sum(), 1); print(f"face {f.sum():,} voxels, blank by place {H[2]:,}; mean p {(f * (np.arange(256) - 1) / 254).sum() / n:.3f} -> {(g * (np.arange(256) - 1) / 254).sum() / n:.3f}; at 0 {g[1] / n:.3f}, at 1 {g[255] / n:.3f}, between {1 - (g[1] + g[255]) / n:.3f}")
