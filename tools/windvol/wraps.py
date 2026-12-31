"""wraps.py UW VOLUME VOTES LINE SENSE Z OUT: a plane of a dense winding volume (VOLUME.wv.d or .d, uw dense) coloured by wrap on its papyrus, Z in voxels: OUT.png the whole plane at half size, OUT-core.png the core at double.
Neighbouring wraps have different colours (seven in turn); grey: kinds 2, 3, 4 (not sure); white: the winding falls outwards there; black: air, film, outside the scroll"""
import os, subprocess, sys, numpy as np, zstandard
from PIL import Image
C = np.array([(230, 80, 80), (80, 200, 80), (90, 120, 255), (230, 200, 60), (200, 90, 220), (70, 210, 210), (240, 150, 60)], "u1")
def papyrus(votes, z, o, n):   # v3's papyrus on the plane at voxel z, n cells from voxel o on
    s = [l.split("\t") for l in open(votes + "/slabs.tsv").read().split("\n")[1:] if l]; s = [r for r in s if int(r[1]) <= z] or s[:1]; s = s[-1]; k = (z - int(s[1])) // 2; m = [int(v) // 2 for v in s[4:7]]; bs = (m[2] + 7) // 8; out = np.zeros(n, bool)
    if not 0 <= k < m[0] - 64: return out
    rd = zstandard.ZstdDecompressor().stream_reader(open(f"{votes}/{s[0]}/pap.zst", "rb")); left = k * m[1] * bs; b = bytearray()
    while left: left -= len(rd.read(min(left, 1 << 24)))
    while len(b) < m[1] * bs: b += rd.read(m[1] * bs - len(b))
    p = np.unpackbits(np.frombuffer(bytes(b), "u1").reshape(m[1], bs), axis=1)[:, :m[2]] > 0; y, x = (int(s[2]) - o[0]) // 2, (int(s[3]) - o[1]) // 2; y0, y1, x0, x1 = max(0, y), min(n[0], y + m[1]), max(0, x), min(n[1], x + m[2]); out[y0:y1, x0:x1] = p[y0 - y:y1 - y, x0 - x:x1 - x]; return out
def plane(uw, vol, z, tmp):   # winding in turns, kinds with their marks, the plane's first voxel
    d = vol + ".d"; f = [x for x in sorted(os.listdir(d)) if x[0] == "z" and int(x[1:]) <= z // 2][-1]; h = np.fromfile(f"{d}/{f}", "<i8", 8); o, n = (int(h[6]), int(h[7])), (int(h[2]), int(h[3]))
    subprocess.run([uw, "unpack", vol, tmp, "--org", f"{z},{o[0]},{o[1]}", "--dim", f"2,{2 * n[0]},{2 * n[1]}"], check=True, capture_output=True); w = np.fromfile(tmp + ".w.i32", "<i4").reshape(n) / 65536; k = np.fromfile(tmp + ".k.u8", "u1").reshape(n); os.remove(tmp + ".w.i32"); os.remove(tmp + ".k.u8"); return w, k, o
def wraps(uw, vol, votes, line, sense, z, out):
    w, k, o = plane(uw, vol, z, out + ".tmp"); n = w.shape; q = k & 7; pap = papyrus(votes, z, o, n) & (q != 5) & (q != 6); L = np.loadtxt(line); cy, cx = ((np.interp(z, L[:, 0], L[:, i]) - o[i - 1] - .5) / 2 for i in (1, 2)); yy, xx = np.mgrid[:n[0], :n[1]]
    N = np.rint(np.where(q == 5, 0, w) - sense * np.arctan2(yy - cy, xx - cx) / (2 * np.pi)).astype(int); im = C[N % 7]; im[np.isin(q, (2, 3, 4))] = 95; im[~pap] = 0; im[pap & ((k & 32) > 0)] = 255; at = np.argwhere(pap)
    if not len(at): return f"z {z}: no papyrus"
    a, b = at.min(0), at.max(0) + 1; Image.fromarray(im[a[0]:b[0], a[1]:b[1]]).save(out + ".png"); r = 330; c = np.pad(im, ((r, r), (r, r), (0, 0)))[max(0, int(cy)):int(cy) + 2 * r, max(0, int(cx)):int(cx) + 2 * r]; Image.fromarray(c).resize((c.shape[1] * 2, c.shape[0] * 2), 0).save(out + "-core.png")
    ok = pap & np.isin(q, (0, 1, 7)); return f"z {z}: papyrus {int(pap.sum())} cells, kinds {({int(v): round(float((q[pap] == v).mean()), 4) for v in np.unique(q[pap])})}, falls outwards {float(((k[pap] & 32) > 0).mean()):.4f}, wraps {N[ok].min() if ok.any() else '-'} to {N[ok].max() if ok.any() else '-'}"
if __name__ == "__main__": print(wraps(*sys.argv[1:5], int(sys.argv[5]), int(sys.argv[6]), sys.argv[7]))
