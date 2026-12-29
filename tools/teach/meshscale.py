"""meshscale.py DIR LEVEL [STRIDE (1)]: the segments of DIR (pubseg.py's SEGMENT/{x,y,z}.tif), given in level-0 voxels, into a coarser level's, in place: voxel centres, (v + .5) / 2^LEVEL - .5; every STRIDE-th node kept; the scale in meta.json with them. A mark in meta.json keeps it from being done twice. Prints how far apart nodes are."""
import json, os, sys
import numpy as np, tifffile
D, L = sys.argv[1], int(sys.argv[2]); q = 2 ** L; E = int((sys.argv + [1])[3])
for s in sorted(os.listdir(D)):
    d = f"{D}/{s}"; J = json.load(open(d + "/meta.json"))
    if J.get("level") == L: print(s, "done before"); continue
    T = [tifffile.imread(f"{d}/{c}.tif")[::E, ::E].astype(np.float32) for c in "xyz"]; ok = np.stack(T).min(0) > 0; T = [np.where(ok, (t + .5) / q - .5, -1).astype(np.float32) for t in T]
    for c, t in zip("xyz", T): tifffile.imwrite(f"{d}/{c}.tif", t)
    m = np.stack(T, -1); m[~ok] = np.nan; a, b = (float(np.nanmedian(np.linalg.norm(np.diff(m, axis=k), axis=-1))) for k in (0, 1)); J.update(scale=[1 / a, 1 / b], level=L, scale_level0=J["scale"]); json.dump(J, open(d + "/meta.json", "w")); print(s, ok.shape, "nodes %.2f and %.2f voxels apart, was scale" % (a, b), J["scale_level0"])
