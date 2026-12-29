"""join.py KNOWN.zarr NEW.zarr OUT.zarr UM [--hand] [--rim FULL.zarr]: a new person's labels added to a merged volume. Where KNOWN says nothing or only a 2, NEW is taken. Where KNOWN has ink it stays, whatever NEW says. Where KNOWN has written-face blank and NEW ink: unknown, or with --hand (KNOWN drawn by hand) blank.
--rim: where FULL (the full paint of a wider pen) has ink, NEW's blank becomes unknown. KNOWN may be - (none). Writes OUT and OUT-c8; prints what NEW adds, the conflicts and the whole."""
import glob, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from numcodecs import Zstd
B = 128; a = sys.argv[1:]; K, N, O, UM = a[0], a[1], a[2], float(a[3]); HAND = "--hand" in a; RIM = a[a.index("--rim") + 1] if "--rim" in a else None
def rd(d, k): f = f"{d}/{k}"; return np.frombuffer(Zstd().decode(open(f, "rb").read()), np.uint8).reshape((B,) * 3).copy() if d and d != "-" and os.path.exists(f) else np.zeros((B,) * 3, np.uint8)
def one(k):
    o, n, r = rd(K, k), rd(N, k), rd(RIM, k); ob = o == 1; oi = o > 2; ni, nb = n > 2, n == 1; rim = nb & (r > 2); n[rim] = 0; nb &= ~rim; bi, ib, ii, bb = ob & ni, oi & nb, oi & ni, ob & nb; t = (o == 0) | (o == 2) & (n > 0); add = [(t & ni).sum(), (t & nb).sum()]; o[t] = n[t]
    if not HAND: o[bi] = 0
    if o.any(): open(f"{O}/{k}", "wb").write(Zstd(5).encode(o.tobytes()))
    return k, o.reshape(16, 8, 16, 8, 16, 8).max((1, 3, 5)), np.array([*add, bi.sum(), ib.sum(), ii.sum(), bb.sum(), rim.sum(), (o > 127).sum(), (o == 1).sum(), (o == 2).sum(), (o > 0).sum() * 200 >= o.size])
if __name__ == "__main__":
    if K != "-" and not os.path.exists(K + "/.zarray"): raise SystemExit(K + " is not there")
    os.makedirs(O); c = O[:-5] + "-c8.zarr"; os.makedirs(c); m = json.load(open(N + "/.zarray")); json.dump(m, open(O + "/.zarray", "w")); m["shape"] = [(s + 7) // 8 for s in m["shape"]]; json.dump(m, open(c + "/.zarray", "w")); C = {}; T = np.zeros(11, np.int64); L = sorted({os.path.basename(f) for d in (K, N) if d != "-" for f in glob.glob(d + "/*.*.*")})
    with ProcessPoolExecutor(int(os.environ.get("JOBS", "6"))) as e:
        for k, s, t in e.map(one, L, chunksize=16): T += t; k = [int(v) for v in k.split(".")]; C.setdefault(tuple(v // 8 for v in k), np.zeros((B,) * 3, np.uint8))[tuple(slice(16 * (v % 8), 16 * (v % 8) + 16) for v in k)] = s
    for k, v in C.items():
        if v.any(): open(f"{c}/%d.%d.%d" % k, "wb").write(Zstd(5).encode(v.tobytes()))
    q = UM ** 2 / 4e8; print("%s: adds ink %d (%.2f cm2), blank %d (%.2f); known blank against new ink %d, known ink against new blank %d, both ink %d, both blank %d; rim %d; now ink %d (%.2f), blank %d (%.2f), by place %d, cells %d" % (os.path.basename(O), T[0], T[0] * q, T[1], T[1] * q, *T[2:7], T[7], T[7] * q, T[8], T[8] * q, T[9], T[10]))
