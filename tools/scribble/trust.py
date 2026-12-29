"""trust.py IMP H W: how far a strip's surface is to be trusted, for the map page, from the geometry checker's whole layer (tools/uw/geocheck: imp.u32, a bit a kind and node; .zst as it comes): a line "TRUST K PNG" a stretch, a pixel every 32 of the strip, grey 80 x code: 1 other sheets pressed against it, 2 no papyrus can lie as the surface does there (one node in seven and more within half a millimetre)"""
import base64, io, os, sys, numpy as np
from PIL import Image
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H + "/../uw/geocheck"]; import geocheck
IMP = sum(1 << b for b, i, _ in geocheck.KINDS.values() if i); PRESSED = 1 << geocheck.KINDS["PRESSED"][0]
f, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
if f.endswith(".zst"):
    import zstandard; F = np.frombuffer(zstandard.ZstdDecompressor().decompress(open(f, "rb").read(), max_output_size=4 * h * w), "<u4").reshape(h, w)
else: F = np.memmap(f, "<u4", "r", shape=(h, w))
from scipy import ndimage as ndi
def share(m): return ndi.uniform_filter(np.concatenate([((np.asarray(F[:h // 4 * 4, k:k + 4096][:, :(min(k + 4096, w) - k) // 4 * 4]) & m) > 0).reshape(h // 4, 4, -1, 4).mean((1, 3), dtype="f4") for k in range(0, w, 4096)], 1), 5)
a, p = share(IMP), share(PRESSED)
for k in range(0, w, 1024):
    q = np.s_[:, k // 4:k // 4 + 256]; v = np.where(a[q] > 1 / 7, 2, np.where(p[q] > .5, 1, 0)).astype("u1"); b = io.BytesIO(); Image.fromarray(v * 80).save(b, "PNG", optimize=True); print("TRUST", k // 1024, base64.b64encode(b.getvalue()).decode(), flush=True)
