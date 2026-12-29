"""gppic.py G SET.zarr KNOWN.zarr OUT.png SEG,... [NODES (1)]: the placed canvases of whole segments as the volume has them, read back on the measured face: red ink, blue blank, green what the KNOWN set says there (ink dark), orange
painted ink that gave no voxel (no face, rim, or taken out), grey papyrus. One pixel a mesh node (38 um)."""
import glob, json, os, sys
import numpy as np, tifffile
from PIL import Image, ImageDraw
from numcodecs import Zstd
G, S, K, O, SE = sys.argv[1:6]; Q = []
def look(D, p):
    q = np.rint(p).astype(int); v = np.zeros(len(q), np.uint8); k = q // 128; u, w = np.unique(k @ (1 << 20, 1 << 10, 1), return_inverse=True)
    for i, c in enumerate(u):
        f = f"{D}/{c >> 20}.{c >> 10 & 1023}.{c & 1023}"
        if os.path.exists(f): s = w == i; a = np.frombuffer(Zstd().decode(open(f, "rb").read()), np.uint8).reshape(128, 128, 128); v[s] = a[tuple((q[s] % 128).T)]
    return v
for s in SE.split(","):
    T = [(json.load(open(d + "/record.json")), d) for d in sorted(glob.glob(f"{G}/{s}-*"))]; H = max(r["at"][0] for r, _ in T) // 4 + 512; W = max(r["at"][1] for r, _ in T) // 4 + 512; im = np.full((H, W, 3), 255, np.uint8)
    for r, d in T:
        a = np.stack([tifffile.imread(f"{d}/surface/{c}.tif") for c in "zyx"], -1); ok = (a != -1).all(-1); f = tifffile.imread(d + "/geometry/face_offset.tif"); n = np.cross(np.gradient(a, axis=0), np.gradient(a, axis=1)); n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9); p = a + n * np.nan_to_num(f)[..., None]
        h, w = ok.shape; ink = np.array(Image.open(d + "/ink.png")).reshape(h, 4, w, 4).max((1, 3)) > 0; v = np.zeros(ok.shape, np.uint8); k = v.copy(); v[ok] = look(S, p[ok]); k[ok] = look(K, p[ok]); g = np.full((h, w, 3), 255, np.uint8); g[ok] = 205; g[ink] = (240, 170, 80)
        g[v == 1] = (130, 160, 235); g[v > 2] = (205, 25, 25); g[(k == 1) | (k > 2)] = (170, 220, 170); g[k > 2] = (20, 110, 30); y, x = r["at"][0] // 4, r["at"][1] // 4; im[y:y + h, x:x + w] = g
    m = (im != 255).any(-1); y, x = np.nonzero(m); im = im[y.min():y.max() + 1, x.min():x.max() + 1]; im = np.rot90(im) if im.shape[0] > im.shape[1] and len(SE.split(",")) > 1 else im; e = Image.new("RGB", (im.shape[1] + 8, im.shape[0] + 22), "white"); e.paste(Image.fromarray(np.ascontiguousarray(im)), (0, 18)); ImageDraw.Draw(e).text((3, 3), s, fill=(0, 0, 0)); Q.append(e)
W = max(q.width for q in Q); o = Image.new("RGB", (W, sum(q.height for q in Q)), "white"); y = 0
for q in Q: o.paste(q, (0, y)); y += q.height
o.save(O); print(O, o.size)
