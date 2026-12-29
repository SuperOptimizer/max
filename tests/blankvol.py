"""tests/blankvol.py: tools/atlas/blankvol.py on a small volume: two sheets 13 voxels apart, one dark patch, one column held out"""
import json, os, subprocess, sys, tempfile
import numpy as np
from numcodecs import Zstd
H = os.path.dirname(os.path.abspath(__file__)); T = H + "/../tools/atlas/blankvol.py"; Z = Zstd(5)
with tempfile.TemporaryDirectory() as d:
    V = np.zeros((256,) * 3, np.uint8); V[:, :, 98:101] = 200; V[:, :, 101:104] = 2; V[:, :, 111:114] = 90   # (z, y, x: sheet A at x 100, sheet B at x 113)
    os.makedirs(d + "/v.zarr"); json.dump(dict(zarr_format=2, shape=[256] * 3, chunks=[128] * 3, dtype="|u1", compressor=dict(id="zstd", level=5), fill_value=0, order="C", filters=None), open(d + "/v.zarr/.zarray", "w"))
    for u in np.ndindex(2, 2, 2): open(d + "/v.zarr/%d.%d.%d" % u, "wb").write(Z.encode(V[tuple(slice(128 * v, 128 * v + 128) for v in u)].tobytes()))
    z, y = (v.ravel() for v in np.meshgrid(np.arange(0, 256, 8), np.arange(0, 256, 8), indexing="ij")); p = np.concatenate([np.stack([z, y, 0 * z + x], 1) for x in (100, 113)]); A = p[:, 2] == 100
    np.savez(d + "/p.npz", zyx=p.astype(np.int16), col=np.where(A & (p[:, 0] >= 192), 3, 0).astype(np.uint8), dark=(A & (p[:, 0] < 64)).astype(np.uint8))
    def run(*a): subprocess.run([sys.executable, T, d + "/v.zarr", d + "/p.npz", d + "/o%d.zarr" % len(a), *a], check=True); return np.concatenate([np.concatenate([np.concatenate([(np.frombuffer(Z.decode(open(f, "rb").read()), np.uint8).reshape((128,) * 3) if os.path.exists(f := d + "/o%d.zarr/%d.%d.%d" % (len(a), i, j, k)) else np.zeros((128,) * 3, np.uint8)) for k in (0, 1)], 2) for j in (0, 1)], 1) for i in (0, 1)])
    o = run(); assert not o[:60, :, 98:104].any() and (o[68:, :, 98:104] == V[68:, :, 98:104]).all() and (o[:, :, 111:114] == 90).all()
    o = run("--hold", "3"); assert not o[:60, :, 98:104].any() and not o[196:250, :250, 98:104].any() and (o[68:188, :, 98:104] == V[68:188, :, 98:104]).all() and (o[:, :, 111:114] == 90).all()
print("blankvol: dark ground and the held-out column are empty, the next sheet is whole")
