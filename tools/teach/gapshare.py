"""gapshare.py PARTS CT.zarr/LEVEL T OUT.tsv [R (3)]: how much of each sheet's labels lies where the scan shows no gap: per sheet (soft3d.py's NAME.parts), the face voxels on papyrus (airink.py's rule, T its grey level), and the share of them with no voxel at T or under (CT, mean over 3^3) within R voxels; for ink (p over .5) and for the rest of the face."""
import os, sys
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import numpy as np
from numcodecs import Zstd
from scipy import ndimage as ndi
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from zr import read
P, C, T, O = sys.argv[1:5]; T = float(T); R = int((sys.argv + ["3"])[5]) if len(sys.argv) > 5 else 3; B = 128; g = np.mgrid[-R:R + 1, -R:R + 1, -R:R + 1]; BALL = (g ** 2).sum(0) <= R * R
def one(c):
    k = np.array([int(v) for v in c.split(".")]); pad = R + 2; lo = k * B - pad; o = np.maximum(lo, 0); v = np.pad(read(C, *map(int, o), *map(int, lo + B + 2 * pad - o)), [(int(a - b), 0) for a, b in zip(o, lo)]); air = ndi.uniform_filter(v.astype(np.float32), 3) <= T
    s = np.s_[pad:-pad, pad:-pad, pad:-pad]; near = ndi.binary_dilation(air, BALL)[s]; pap = ndi.binary_dilation(~air, ndi.generate_binary_structure(3, 1))[s]; r = []
    for f in sorted(os.listdir(f"{P}/{c}")):
        a = np.frombuffer(Zstd().decode(open(f"{P}/{c}/{f}", "rb").read()), np.uint8).reshape(B, B, B); m = (a > 0) & (a != 2) & pap; i = m & (a > 128); r.append((f, int(i.sum()), int((i & ~near).sum()), int((m & ~i).sum()), int((m & ~i & ~near).sum())))
    return r
if __name__ == "__main__":
    D = defaultdict(lambda: np.zeros(4, np.int64)); J = int(os.environ.get("JOBS", "8")); F = sorted(c for c in os.listdir(P) if c.count(".") == 2 and os.path.isdir(f"{P}/{c}"))
    with ProcessPoolExecutor(J) as e:
        for r in e.map(one, F[::int(os.environ.get("STEP", "1"))], chunksize=8):
            for f, *n in r: D[f] += n
    t = sum(D.values()); L = ["sheet\tink_voxels\tink_no_gap\tblank_voxels\tblank_no_gap"] + ["%s\t%d\t%.3f\t%d\t%.3f" % (k, n[0], n[1] / max(n[0], 1), n[2], n[3] / max(n[2], 1)) for k, n in (*sorted(D.items()), ("ALL", t))]; open(O, "w").write("\n".join(L) + "\n"); print("\n".join(L))
