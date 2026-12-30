"""zr.py: read(zarr, z, y, x, d, h, w) -> u8 numpy, by out/box.exe (nt_arr's codecs)
PLAIN=DIR: chunks of 128^3 are unpacked once and kept there as they are (2 MB each), for work that reads the same ones many times over (sheets on sheets: 150^3 boxes unpack up to 27 chunks each); the same bytes. DIR is the caller's to delete"""
import functools, hashlib, itertools, json, os, subprocess, sys, tempfile
import numpy as np
BOX = os.environ.get("MAX_BOX", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out", "box" + (".exe" if os.name == "nt" else "")))
PLAIN, B = os.environ.get("PLAIN"), 128
@functools.lru_cache(64)
def bare(p):
    """a zarr v3 whose chunks lie there as they are (tools/atlas/ct.py plain()): its shape and chunk; None: any other"""
    try: m = json.load(open(p + "/zarr.json")); g = m["chunk_grid"]["configuration"]["chunk_shape"]; return (tuple(m["shape"]), tuple(g)) if m["data_type"] == "uint8" and [c["name"] for c in m["codecs"]] == ["bytes"] and m["chunk_key_encoding"] == dict(name="default", configuration=dict(separator="/")) and not m["fill_value"] else None
    except (OSError, KeyError, TypeError, ValueError): return None
def files(p, S, B, z, y, x, d, h, w):
    """a box of such a zarr, read here: box takes ten times as long to start as to read one of these"""
    v = np.zeros((d, h, w), np.uint8); o = (z, y, x); e = [min(a + n, s) for a, n, s in zip(o, (d, h, w), S)]
    if any(f <= max(a, 0) for a, f in zip(o, e)): return v   # (it lies wholly off the scan: beside the end of its last chunk the cuts below did not fit)
    for k in itertools.product(*(range(max(a, 0) // b, (f - 1) // b + 1) for a, f, b in zip(o, e, B))):
        try: c = np.fromfile(p + "/c/%d/%d/%d" % k, np.uint8)
        except FileNotFoundError: continue
        q = [i * b for i, b in zip(k, B)]; lo = [max(i, a, 0) for i, a in zip(q, o)]; hi = [min(i + b, f) for i, b, f in zip(q, B, e)]; v[tuple(slice(a - i, f - i) for a, f, i in zip(lo, hi, o))] = c.reshape(B)[tuple(slice(a - i, f - i) for a, f, i in zip(lo, hi, q))]
    return v
def box(p, z, y, x, d, h, w):
    if (m := bare(p)): return files(p, *m, z, y, x, d, h, w)
    fd, t = tempfile.mkstemp(suffix=".raw"); os.close(fd)
    try:
        r = subprocess.run([BOX, p, *map(str, (z, y, x, d, h, w)), t], stderr=subprocess.PIPE, text=True); r.stderr and print(r.stderr.strip(), file=sys.stderr, flush=True)
        if r.returncode: raise OSError(f"box failed ({r.returncode}) on {p} at {z} {y} {x}, {d} {h} {w}: {r.stderr.strip()[-300:]}")   # (its own words in the error: a card's log keeps only the last lines)
        return np.fromfile(t, np.uint8).reshape(d, h, w)
    finally: os.remove(t)
def read(p, z, y, x, d, h, w):
    if not PLAIN or min(z, y, x) < 0: return box(p, z, y, x, d, h, w)
    D = f"{PLAIN}/{hashlib.md5(p.encode()).hexdigest()[:12]}"; o = np.array((z, y, x)); e = o + (d, h, w); a, b = o // B, (e - 1) // B; v = np.empty((d, h, w), np.uint8); K = list(itertools.product(*(range(int(i), int(j) + 1) for i, j in zip(a, b)))); name = lambda k: f"{D}/%d.%d.%d" % k
    if M := [k for k in K if not os.path.exists(name(k))]:
        v_ = os.statvfs(PLAIN if os.path.isdir(PLAIN) else os.path.dirname(PLAIN))
        if v_.f_bavail * v_.f_frsize < 45e9: return box(p, z, y, x, d, h, w)   # (no room to keep more)
        os.makedirs(D, exist_ok=True); lo, hi = np.min(M, 0), np.max(M, 0) + 1; u = box(p, *map(int, lo * B), *map(int, (hi - lo) * B))
        for k in M: q = (np.array(k) - lo) * B; t = f"{name(k)}.{os.getpid()}"; np.ascontiguousarray(u[q[0]:q[0] + B, q[1]:q[1] + B, q[2]:q[2] + B]).tofile(t); os.replace(t, name(k))
    for k in K:
        c = np.array(k) * B; s, f = np.maximum(c, o), np.minimum(c + B, e); m = np.memmap(name(k), np.uint8, "r", shape=(B,) * 3)
        v[tuple(slice(i, j) for i, j in zip(s - o, f - o))] = m[tuple(slice(i, j) for i, j in zip(s - c, f - c))]
    return v
