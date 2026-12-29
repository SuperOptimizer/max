"""pubseg.py SCROLL OUT SEGMENT ... (ON=SCAN-UM in the environment: the mesh the organisers carried to that scan, e.g. 20250728140407-9.362um): the organisers' flattened meshes (tifxyz: x, y, z tif in the voxels of the segment's own scan) of public segments from their open bucket, into OUT/SEGMENT/{x,y,z}.tif and meta.json. Prints the grid, the scale and the area."""
import json, os, sys, urllib.request
import numpy as np, tifffile
B = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"; S, O = sys.argv[1:3]
UM = float(os.environ.get("UM", "7.91")); ON = os.environ.get("ON"); P = lambda s: f"mesh/{s[:14]}-on-{ON}.tifxyz" if ON else "mesh/intermediate/tifxyz_flattened"
for s in sys.argv[3:]:
    d = f"{O}/{s}"; os.makedirs(d, exist_ok=True)
    for f in ("x.tif", "y.tif", "z.tif", "meta.json"):
        if os.path.exists(f"{d}/{f}"): continue
        for t in range(4):
            try: b = urllib.request.urlopen(f"{B}{S}/segments/{s}/{P(s)}/{f}", timeout=120).read(); open(f"{d}/{f}", "wb").write(b); break
            except OSError as e:
                if t == 3 or getattr(e, "code", 0) == 404: print(f"{s}/{f}: {e}"); break
    if not all(os.path.exists(f"{d}/{f}") for f in ("x.tif", "y.tif", "z.tif", "meta.json")): os.rename(d, d + ".missing"); os.makedirs(O + "-missing", exist_ok=True); os.rename(d + ".missing", f"{O}-missing/{s}"); continue
    m = np.stack([tifffile.imread(f"{d}/{c}.tif") for c in "zyx"], -1).astype(np.float64); j = json.load(open(f"{d}/meta.json")); g = (m > 0).all(-1); r = g[:-1, :-1] & g[1:, :-1] & g[:-1, 1:]; a = np.linalg.norm(np.cross(m[1:, :-1] - m[:-1, :-1], m[:-1, 1:] - m[:-1, :-1])[r], axis=-1).sum(); print(s, m.shape[:2], "scale", j.get("scale"), "nodes %.2f" % g.mean(), "area in voxels^2 %.4g, at %.2f um %.0f cm2" % (a, UM, a * UM ** 2 / 1e8), flush=True)
