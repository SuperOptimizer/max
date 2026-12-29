"""lab.py cut DIR OUT.tar [DONE]: of every packed box NAME.syn in DIR (that DONE, a list, does not name) all but its picture, one tar: a sixth to a third of the bytes, and all that cost money to make; the picture lies in the public scan.
lab.py join OUT.tar NAME.syn NEW.syn: the box whole again, its picture taken from NAME.syn, any packed box of the same place (fresh96.py cuts it from the scan).
A .syn: 8 bytes magic, two int64 (bytes of text, number of arrays), the text, 48 bytes an array (name[8], int32 x 2, int64 x 4, the last where its table of chunk ends begins), then the arrays."""
import io, os, struct, sys, tarfile
def parts(b):
    l, n = struct.unpack("<qq", b[8:24]); h = 24 + l; A = []
    for i in range(n):
        r = b[h + 48 * i:h + 48 * i + 48]; d = struct.unpack("<ii4q", r[8:]); c = 1
        for x in d[2:5]: c *= -(-x // 128)
        A.append((r[:8].split(b"\0")[0].decode(), d[5], d[5] + 8 * (c + 1) + struct.unpack(f"<{c + 1}q", b[d[5]:d[5] + 8 * (c + 1)])[-1]))
    return A
def cut(b):
    k, s, e = next(a for a in parts(b) if a[0] == "ct"); return struct.pack("<qq", s, e) + b[:s] + b[e:]
if sys.argv[1] == "cut":
    D, O = sys.argv[2:4]; done = set(open(sys.argv[4]).read().split()) if len(sys.argv) > 4 and os.path.exists(sys.argv[4]) else set(); N = sorted(f for f in os.listdir(D) if f.endswith(".syn") and f[0] != "." and f not in done)
    if N:
        with tarfile.open(O + ".part", "w") as T:
            for f in N: q = cut(open(D + "/" + f, "rb").read()); i = tarfile.TarInfo(f[:-4] + ".lab"); i.size = len(q); T.addfile(i, io.BytesIO(q))
        os.replace(O + ".part", O)
        if len(sys.argv) > 4: open(sys.argv[4], "a").write("".join(f + "\n" for f in N))
    print(len(N), "boxes,", os.path.getsize(O) / 1e9 if N else 0, "GB")
else:
    T, P, O = sys.argv[2:5]; q = tarfile.open(T).extractfile(os.path.basename(P)[:-4] + ".lab").read(); s, e = struct.unpack("<qq", q[:16]); b = open(P, "rb").read(); k, s1, e1 = next(a for a in parts(b) if a[0] == "ct")
    assert e1 - s1 == e - s, "another picture"; open(O, "wb").write(q[16:16 + s] + b[s1:e1] + q[16 + s:])
