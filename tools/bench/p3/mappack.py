"""mappack.py pack OUT FILE [NP] | unpack FILE OUT | cut FILE A B PART: an unwrapped map (surfmap.py's OUT.xyz.f4, .txt and those of .g .two .grit .ct .sup .kind .x .sure .hold .air .held .jump .rim .imp .moved .state that are there, u8; .x, crossings, holds each 4th pixel of each 4th row) as one small file, and back. Positions are kept to 1/32 cell (.6 um); an eighth of the size. FILE: a line of json (what is in it; bytes of each part), then the parts, zstd: xyz in blocks of 4096 columns, int32 less the pixel to the left and less the one above, byte planes apart; the u8 maps whole.
A map: rows (h) x columns (w), a pixel each Q cells of 18.724 um (Q 4: 74.9 um). Row: up the scroll (z rises); column: along the sheet, rising from the core outwards. xyz: z, y, x in cells = 2 voxels of the 9.362 um level (level 2 of the 2.34 um scan), whole scan, counted from its corner: index in level L = xyz * 8 / 2^L - .5 with a voxel's middle at its whole number. nan: nothing there."""
import sys, os, json, hashlib, numpy as np, zstandard as zs
from multiprocessing import Pool
B = 4096; S = 32.
def enc(a): b = np.frombuffer(a.astype("<i4").tobytes(), "u1").reshape(-1, 4).T.tobytes(); return zs.ZstdCompressor(12).compress(b)
def part(t):
    O, h, w, a = t; P = np.asarray(np.memmap(O + ".xyz.f4", "f4", "r", shape=(h, w, 3))[:, a:a + B]); q = np.where(np.isfinite(P), np.rint(P * S), 0).astype("i4"); return enc(np.diff(np.diff(q, axis=1, prepend=0), axis=0, prepend=0))
def small(t): return zs.ZstdCompressor(12).compress(np.fromfile(t, "u1").tobytes())
def pack(O, F, NP=8):
    h, w = [int(v) for v in open(O + ".txt").read().split()[:2]]; ex = [e for e in ("g", "two", "grit", "ct", "sup", "kind", "x", "sure", "hold", "air", "held", "jump", "rim", "imp", "odd", "moved", "state", "seam") if os.path.exists(f"{O}.{e}.u8")]
    with Pool(NP) as p: X = p.map(part, [(O, h, w, a) for a in range(0, w, B)], 1); U = p.map(small, [f"{O}.{e}.u8" for e in ex], 1)
    J = dict(txt=open(O + ".txt").read(), h=h, w=w, block=B, scale=S, xyz=[len(x) for x in X], maps={e: len(u) for e, u in zip(ex, U)})
    with open(F, "wb") as f: f.write((json.dumps(J) + "\n").encode()); [f.write(x) for x in X + U]
    print(F, os.path.getsize(F), "bytes, sha256", hashlib.sha256(open(F, "rb").read()).hexdigest())
def unpack(F, O):
    f = open(F, "rb"); J = json.loads(f.readline()); h, w = J["h"], J["w"]; D = lambda n: zs.ZstdDecompressor().decompress(f.read(n), max_output_size=1 << 31); M = np.memmap(O + ".xyz.f4", "f4", "w+", shape=(h, w, 3)); open(O + ".txt", "w").write(J["txt"])
    for i, n in enumerate(J["xyz"]): b = np.frombuffer(D(n), "u1").reshape(4, -1).T.copy().view("<i4").reshape(h, -1, 3); q = np.cumsum(np.cumsum(b, 0, dtype="i4"), 1, dtype="i4"); M[:, i * B:i * B + q.shape[1]] = np.where((q != 0).any(2, keepdims=True), q / J["scale"], np.nan)
    M.flush()
    for e, n in J["maps"].items(): open(f"{O}.{e}.u8", "wb").write(D(n))
def cut(F, a, b, G):   # columns a .. b (to whole blocks) as a map of its own: column c of it is column c + a of the whole one; u0 goes along
    f = open(F, "rb"); J = json.loads(f.readline()); h, w = J["h"], J["w"]; assert a % B == 0 and 0 <= a < b, "a: a multiple of 4096"; b = min(-(-b // B) * B, w); at = np.r_[0, np.cumsum(J["xyz"])] + f.tell(); X = []; t = J["txt"].split()
    for i in range(a // B, -(-b // B)): f.seek(at[i]); X.append(f.read(J["xyz"][i]))
    f.seek(at[-1]); U = {}
    for e, n in J["maps"].items(): z = np.frombuffer(zs.ZstdDecompressor().decompress(f.read(n), max_output_size=1 << 31), "u1"); q = 4 if e == "x" else 1; U[e] = zs.ZstdCompressor(12).compress(z.reshape(-(-h // q), -(-w // q))[:, a // q:-(-b // q)].tobytes())
    J.update(w=b - a, txt=f"{h} {b - a} {float(t[2]) + a * float(t[4])} {t[3]} {t[4]}\n", xyz=[len(x) for x in X], maps={e: len(u) for e, u in U.items()}, first=a)
    with open(G, "wb") as f: f.write((json.dumps(J) + "\n").encode()); [f.write(x) for x in X]; [f.write(u) for u in U.values()]
    print(G, os.path.getsize(G), "bytes, columns", a, "to", b, "of", w, "sha256", hashlib.sha256(open(G, "rb").read()).hexdigest())
if __name__ == "__main__":
    if sys.argv[1] == "cut": cut(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
    elif sys.argv[1] == "pack": pack(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 8)
    else: unpack(*sys.argv[2:4])
