"""fragmask.py UW SCAN.zarr/4 OUT.mask [PIC.png]: where a packed fragment's papyrus is. The packing is smooth and grey, its wrapping films are single thin lines; papyrus is rough:
the local deviation (window 5 voxels of 130 um) over the packing's, opened by 2 voxels (films go), closed by 4, small parts dropped. A piece without packing (its smoothest 5 % rougher than 3): all that is not 0. OUT: "mask F NZ NY NX", then bytes (wsm tiles --where)."""
import json, subprocess, sys, os, numpy as np
from scipy import ndimage as N
TH = 5
def papyrus(v):
    v = v.astype(np.float32); in_ = v > 0; m = N.uniform_filter(v, 5); s = np.sqrt(np.maximum(N.uniform_filter(v * v, 5) - m * m, 0))
    s[~N.binary_erosion(in_, iterations=3)] = 0; full = in_ & (s > 0)
    lo = np.percentile(s[full], 5); r = (s > max(2.5 * lo, TH)); r = in_ if lo > 3 else r; r = N.binary_opening(r, N.generate_binary_structure(3, 1), iterations=2); r = N.binary_closing(np.pad(r, 10), N.generate_binary_structure(3, 1), iterations=4)[10:-10, 10:-10, 10:-10]
    l, n = N.label(r); c = np.bincount(l.ravel()); c[0] = 0; return N.binary_dilation(np.isin(l, np.flatnonzero(c > .02 * c.max())), iterations=1) & in_, lo, s
if __name__ == "__main__":
    uw, z, out = sys.argv[1:4]; n = json.load(open(z + "/zarr.json"))["shape"]; t = out + ".u8"; subprocess.run([uw, "box", z, "0", "0", "0", *map(str, n), t], check=True, stdout=subprocess.DEVNULL)
    v = np.fromfile(t, np.uint8).reshape(n); os.remove(t)
    for _ in range(int(os.environ.get("HALVE", 0))): v = np.pad(v, [(0, k % 2) for k in v.shape]); v = np.rint(v.reshape(v.shape[0] // 2, 2, v.shape[1] // 2, 2, v.shape[2] // 2, 2).mean((1, 3, 5), dtype=np.float32)).astype(np.uint8); n = list(v.shape)   # a scan without this level: a finer one, halved
    m, lo, s = papyrus(v); open(out, "wb").write(b"mask 16 %d %d %d\n" % tuple(n) + m.astype(np.uint8).tobytes())
    print(z, "roughness percentiles", np.percentile(s[s > 0], (5, 25, 50, 75, 95)).round(1), "scan not 0: %.1f Gvox, papyrus %.1f Gvox (full resolution); packing's deviation %.2f" % ((v > 0).sum() * 4096 / 1e9, m.sum() * 4096 / 1e9, lo))
    if len(sys.argv) > 4:
        from PIL import Image
        R = [np.stack([a, a, a * (1 - .5 * b)], -1).astype(np.uint8) for a, b in ((v[n[0] * k // 4], m[n[0] * k // 4]) for k in (1, 2, 3))]; R.append(np.stack([v[:, :, n[2] // 2]] * 2 + [v[:, :, n[2] // 2] * (1 - .5 * m[:, :, n[2] // 2])], -1).astype(np.uint8)); h = max(a.shape[0] for a in R)
        Image.fromarray(np.concatenate([np.pad(a, ((0, h - a.shape[0]), (0, 4), (0, 0))) for a in R], 1)).save(sys.argv[4])
