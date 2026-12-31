"""wsmunpt.py IN.pt OUT.pt: what wsmextract.py does (a winding surface model's ema_model for src/wsm.c: backbone.* to "teacher" with the Compass RoPE as mix_frequencies, the rest to "decoder"),
without torch: numpy alone. Of the stranger's file only tensors, numbers and words come to life; any other name in it is an error. OUT is a torch zip, not compressed, f32."""
import collections, io, math, pickle, struct, sys, zipfile
import numpy as np
T = {"FloatStorage": "<f4", "DoubleStorage": "<f8", "HalfStorage": "<f2", "LongStorage": "<i8", "IntStorage": "<i4", "ByteStorage": "u1", "BoolStorage": "?"}
Z = zipfile.ZipFile(sys.argv[1]); root = next(n for n in Z.namelist() if n.endswith("data.pkl"))[:-len("data.pkl")]
class Lazy(tuple): pass
class U(pickle.Unpickler):
    def find_class(s, m, n):
        if (m, n) == ("collections", "OrderedDict"): return collections.OrderedDict
        if m == "torch" and n in T: return T[n]
        if m == "torch._utils" and n == "_rebuild_tensor_v2": return lambda st, off, size, stride, *a: Lazy((st[1], st[2], off, tuple(size), tuple(stride)))
        raise pickle.UnpicklingError(f"not allowed: {m}.{n}")
    def persistent_load(s, p): return p
def read(t):
    ty, key, off, size, stride = t; a = np.frombuffer(Z.read(f"{root}data/{key}"), ty)[off:]; assert sum((n - 1) * k for n, k in zip(size, stride)) < max(len(a), 1), "past its end"
    return np.lib.stride_tricks.as_strided(a, size, [k * a.itemsize for k in stride])   # (some weights lie with the channels last)
ck = U(io.BytesIO(Z.read(root + "data.pkl"))).load(); E = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in ck["ema_model"].items()}; te, de, n = {}, {}, 0
for k, v in E.items():
    if not k.startswith("backbone."): de[k] = read(v).astype("<f4"); continue
    if k.endswith(("rope_embed.periods", "rope_embed.angles")): continue
    if k.endswith("rope_embed.radii"):
        r, a = read(v).astype("f8"), read(E[k[:-5] + "angles"]).astype("f8"); P = r.shape[1]; az, po = a[..., 0], a[..., 1]; i = np.arange(P)
        d = np.stack((np.sin(po) * np.cos(az), np.sin(po) * np.sin(az), np.cos(po)), -1); ph = 2 * math.pi / P * i[:, None] * i[None]; M = (np.cos(ph) + np.sin(ph)) / math.sqrt(P)
        te[k[:-5] + "mix_frequencies"] = (M @ (r[..., None] * d)).astype("<f4"); n += 1; continue
    te[k] = read(v).astype("<f4")
def word(s): b = s.encode(); return b"X" + struct.pack("<I", len(b)) + b
def num(i): return b"J" + struct.pack("<i", i)
def tup(v): return b"(" + b"".join(num(int(x)) for x in v) + b"t"
out, blobs = [b"\x80\x02}("], []
for name, D in (("teacher", te), ("decoder", de)):
    out.append(word(name) + b"}(")
    for k, a in D.items():
        st = [int(x) // 4 for x in np.ascontiguousarray(a).strides]
        out.append(word(k) + b"ctorch._utils\n_rebuild_tensor_v2\n((" + word("storage") + b"ctorch\nFloatStorage\n" + word(str(len(blobs))) + word("cpu") + num(a.size) + b"tQ" + num(0) + tup(a.shape) + tup(st) + b"\x89ccollections\nOrderedDict\n)RtR"); blobs.append(a)
    out.append(b"u")
out.append(b"u.")
with zipfile.ZipFile(sys.argv[2], "w", zipfile.ZIP_STORED) as z:
    z.writestr("archive/data.pkl", b"".join(out)); z.writestr("archive/byteorder", "little")
    for i, a in enumerate(blobs): z.writestr(f"archive/data/{i}", np.ascontiguousarray(a).tobytes())
    z.writestr("archive/version", "3\n")
print(f"teacher: {len(te)} tensors ({sum(a.size for a in te.values()) / 1e6:.2f}M), {n} RoPE converted; decoder: {len(de)} ({sum(a.size for a in de.values()) / 1e6:.2f}M); step {ck.get('step')}")
