"""nearval.py HELD.zarr MM UM CANVAS ...: the canvases (tools/strips.py, stripseg.py) with a mesh node within MM of a labelled voxel of a held-out label volume (its 8^3 companion HELD-c8.zarr is read). Prints NAME near far
mm for each that is near, and the count; what trains must leave those out."""
import glob, json, os, sys
import numpy as np, tifffile
from numcodecs import Zstd
from scipy.spatial import cKDTree
H, MM, UM = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]); C = H.removesuffix(".zarr") + "-c8.zarr"; j = json.load(open(C + "/.zarray")); B = j["chunks"]; Z = Zstd(); P = []
for f in glob.glob(C + "/*.*.*"):
    k = np.array([int(v) for v in os.path.basename(f).split(".")]); a = np.frombuffer(Z.decode(open(f, "rb").read()), np.uint8).reshape(B); P.append((np.argwhere(a) + k * B) * 8 + 4)
T = cKDTree(np.concatenate(P)); n = 0
for d in sys.argv[4:]:
    a = np.stack([tifffile.imread(f"{d}/surface/{c}.tif") for c in "zyx"], -1); a = a[(a != -1).all(-1)]; m = T.query(a[::3])[0].min() * UM / 1000 if len(a) else 99
    if m < MM: n += 1; print(os.path.basename(d), "%.2f mm" % m)
print(n, "of", len(sys.argv) - 4, "within", MM, "mm")
