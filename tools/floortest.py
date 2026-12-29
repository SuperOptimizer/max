"""floortest.py LABELS.zarr UM FLOOR: exits 1 if a labelled voxel, or any voxel src/train.c could read for a crop of these labels, lies at z FLOOR (the reserved third's first slice) or above.
A crop (192^3 at 9.6 um, any orientation) is centred in a cell of 128^3 that holds labels, so it reaches the cell's end and half a crop, and one voxel for the interpolation. Every labelled
cell counts, also those under the trainer's 1/200."""
import glob, os, sys
import numpy as np
from numcodecs import Zstd
la, um, fl = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]); top = -1; cell = -1; F = glob.glob(la + "/*.*.*")
for f in F:
    v = np.frombuffer(Zstd().decode(open(f, "rb").read()), np.uint8).reshape(128, 128, 128); z = np.nonzero(v.any((1, 2)))[0]; k = int(os.path.basename(f).split(".")[0])
    if len(z): top = max(top, k * 128 + int(z[-1])); cell = max(cell, k)
r = int(np.ceil((cell + 1) * 128 + .5 * 9.6 / um * 192 + 2)); ok = len(F) > 0 and top < fl and r <= fl
print("%s: highest labelled z %d, highest z a crop can read %d, floor %d: %s" % (os.path.basename(la), top, r, fl, "ok" if ok else "FAILED")); sys.exit(not ok)
