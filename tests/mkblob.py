"""mkblob.py DIR: a made-up item whose target follows from its CT voxel by voxel (ink where the CT is over 128), to test train's crops:
the loss falls to about zero only if CT and target stay aligned through the resize and the 48 orientations. items.tsv; bad.tsv: the
same with the target moved 6 voxels."""
import json, os, sys
import numpy as np
d = sys.argv[1]; n = (160, 176, 192); r = np.random.default_rng(1)
f = np.fft.rfftn(r.standard_normal(n)); k = np.sqrt(sum(a * a for a in np.meshgrid(np.fft.fftfreq(n[0]), np.fft.fftfreq(n[1]), np.fft.rfftfreq(n[2]), indexing="ij")))
v = np.fft.irfftn(f * np.exp(-(k / .05) ** 2), n, axes=(0, 1, 2)); ct = np.clip(128 + 45 * v / v.std(), 1, 255).astype(np.uint8)
def zarr(p, a):
    os.makedirs(p, exist_ok=True)
    json.dump(dict(zarr_format=2, shape=a.shape, chunks=a.shape, dtype="|u1", compressor=None, fill_value=0, order="C", filters=None), open(p + "/.zarray", "w"))
    a.tofile(p + "/0.0.0")
tg = np.where(ct > 128, 255, 0).astype(np.uint8); zarr(d + "/ct", ct); zarr(d + "/tg", tg); zarr(d + "/bad", np.roll(tg, 6, 1))
for name, t in (("items", "tg"), ("bad", "bad")): open(f"{d}/{name}.tsv", "w", newline="\n").write(f"blob\t{d}/ct\t{d}/{t}\t-\t-\t1\t9.362\ttest\n")
