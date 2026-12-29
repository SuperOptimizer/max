"""ctbox.py ZARR_URL Z Y X NZ NY NX OUT.u8 [CACHE]: a box of a public u8 scan (zarr v2, an http(s) address or a folder, with its level), voxels outside it 0; chunks are kept in CACHE"""
import sys, os, json, urllib.request, urllib.error, numpy as np
from concurrent.futures import ThreadPoolExecutor
import numcodecs
URL, OUT = sys.argv[1].rstrip("/"), sys.argv[8]; o = np.array([int(v) for v in sys.argv[2:5]]); n = np.array([int(v) for v in sys.argv[5:8]]); CA = sys.argv[9] if len(sys.argv) > 9 else None
def get(k):
    if not URL.startswith("http"): p = f"{URL}/{k}"; return open(p, "rb").read() if os.path.exists(p) else None
    c = CA and os.path.join(CA, k.replace("/", "_"))
    if c and os.path.exists(c): return open(c, "rb").read() or None
    for t in range(5):
        try: b = urllib.request.urlopen(urllib.request.Request(f"{URL}/{k}", headers={"User-Agent": "ctbox"}), timeout=60).read(); break
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): b = b""; break
            if t == 4: raise
        except Exception:
            if t == 4: raise
    if c: os.makedirs(CA, exist_ok=True); open(c + ".part", "wb").write(b); os.replace(c + ".part", c)
    return b or None
J = json.loads(get(".zarray")); sh, ch = np.array(J["shape"]), np.array(J["chunks"]); sep = J.get("dimension_separator", "."); assert J["dtype"] in ("|u1", "<u1", "u1") and J["order"] == "C" and not J.get("filters"); co = numcodecs.get_codec(J["compressor"]) if J["compressor"] else None
V = np.zeros(n, "u1"); a, b = np.maximum(o, 0) // ch, (np.minimum(o + n, sh) - 1) // ch
def one(c):
    r = get(sep.join(map(str, c)))
    if r is None: return 0
    q = np.frombuffer(co.decode(r) if co else r, "u1").reshape(ch); s = np.array(c) * ch; l, h = np.maximum(s, o), np.minimum(np.minimum(s + ch, o + n), sh); V[tuple(slice(i, j) for i, j in zip(l - o, h - o))] = q[tuple(slice(i, j) for i, j in zip(l - s, h - s))]; return 1
with ThreadPoolExecutor(int(os.environ.get("CTBOX_THREADS", "8"))) as p: k = list(p.map(one, [(i, j, m) for i in range(a[0], b[0] + 1) for j in range(a[1], b[1] + 1) for m in range(a[2], b[2] + 1)]))
V.tofile(OUT); print(f"{OUT}: {sum(k)} of {len(k)} chunks there, mean {V.mean():.1f}, not 0 {(V > 0).mean():.2f}")
