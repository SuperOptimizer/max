"""ckcheck.py NEW.nwc [OLD.nwc] [--jump R (2)]: is a checkpoint whole? (written for a rented machine with bad memory, 2026-12-25). The file's md5, then again with its pages dropped from the cache, so from the disk; every value finite and under 1e6; no weight tensor's
largest value over R times the older checkpoint's, no optimiser average's (.m, .v: they swing with the last batches, x13 seen) over 100 times; the three largest rises of each, for the eye; names and shapes as before. Ends with 1 if not"""
import ctypes, ctypes.util, hashlib, os, struct, sys
import numpy as np
def zstd(b, n):
    if ctypes.util.find_library("zstd"):
        z = ctypes.CDLL(ctypes.util.find_library("zstd")); z.ZSTD_decompress.restype = ctypes.c_size_t; o = ctypes.create_string_buffer(n); r = z.ZSTD_decompress(o, ctypes.c_size_t(n), b, ctypes.c_size_t(len(b))); assert r == n, "zstd"; return o.raw
    import zstandard; return zstandard.ZstdDecompressor().decompress(b, max_output_size=n)
def raw(b):
    if b[:8] != b"NWCKPTZ1": return b
    n = struct.unpack("<Q", b[8:16])[0]; s = np.frombuffer(zstd(b[20:], n), np.uint8); m = n // 4; return s[:4 * m].reshape(4, m).T.tobytes() + s[4 * m:].tobytes()
def tensors(b):
    b = raw(b); assert b[:6] == b"NWCKPT", "not a checkpoint"; n = struct.unpack("<I", b[12:16])[0]; p = 16; T = {}
    for _ in range(n):
        k = struct.unpack("<I", b[p:p + 4])[0]; name = b[p + 4:p + 4 + k].decode(); p += 4 + k; rk = struct.unpack("<I", b[p + 4:p + 8])[0]; sh = struct.unpack(f"<{rk}q", b[p + 8:p + 8 + 8 * rk]); p += 8 + 8 * rk; c = int(np.prod(sh)); T[name] = np.frombuffer(b, np.float32, c, p).reshape(sh); p += 4 * c
    return T
def rd(f): return open(f, "rb").read()
def fromdisk(f):
    if hasattr(os, "posix_fadvise"):
        d = os.open(f, os.O_RDONLY); os.fsync(d); os.posix_fadvise(d, 0, 0, os.POSIX_FADV_DONTNEED); os.close(d)
    return rd(f)
if __name__ == "__main__":
    a = sys.argv[1:]; R = 2.
    if "--jump" in a: i = a.index("--jump"); R = float(a[i + 1]); del a[i:i + 2]
    b = rd(a[0]); h = hashlib.md5(b).hexdigest(); b2 = fromdisk(a[0]); h2 = hashlib.md5(b2).hexdigest(); bad = h != h2; print(a[0], len(b), "bytes, md5", h, "the same from the disk" if h == h2 else f"BUT {h2} FROM THE DISK")
    N = tensors(b2); nf = [k for k, v in N.items() if not (np.abs(v) < 1e6).all()]; print(len(N), "tensors,", sum(v.size for v in N.values()), "values,", "all finite" if not nf else f"NOT FINITE OR OVER 1e6: {nf[:5]}"); bad |= bool(nf)
    if len(a) > 1:
        O = tensors(rd(a[1])); same = {k: v.shape for k, v in N.items()} == {k: v.shape for k, v in O.items()}; bad |= not same; r = sorted(((float(np.abs(v).max()) / max(float(np.abs(O[k]).max()), 1e-12), k) for k, v in N.items() if k in O and v.size), reverse=True)
        print("against", a[1] + ":", "names and shapes the same" if same else "NAMES OR SHAPES DIFFER")
        for what, opt, lim in (("weights", False, R), ("optimiser averages", True, 100.)):
            q = [x for x in r if x[1].endswith((".m", ".v")) == opt]; j = [x for x in q if x[0] > lim and float(np.abs(N[x[1]]).max()) > 1e-6]; bad |= bool(j); print(f"  {what}, the largest value's rise:", ", ".join(f"{k} x{x:.2f}" for x, k in q[:3]), f"; {len(j)} OVER x{lim:g}" if j else "")
    print("WHOLE" if not bad else "FAILED"); sys.exit(bad)
