"""unmap.py FILE PREFIX [NP 16]: tools/bench/p3/mappack.py's map unpacked by many processes: PREFIX.xyz.f4, .txt and the u8 maps"""
import json, os, sys
import numpy as np
from numcodecs import Zstd
from multiprocessing import Pool
F, O = sys.argv[1:3]; f = open(F, "rb"); J = json.loads(f.readline()); at = f.tell(); h, w, B = J["h"], J["w"], J["block"]
def one(a):
    k, o, n = a
    with open(F, "rb") as f: f.seek(o); d = bytes(Zstd().decode(f.read(n)))
    if isinstance(k, str): open(f"{O}.{k}.u8", "wb").write(d); return
    b = np.frombuffer(d, "u1").reshape(4, -1).T.copy().view("<i4").reshape(h, -1, 3); q = np.cumsum(np.cumsum(b, 0, dtype="i4"), 1, dtype="i4"); M = np.memmap(O + ".xyz.f4", "f4", "r+", shape=(h, w, 3)); M[:, k * B:k * B + q.shape[1]] = np.where((q != 0).any(2, keepdims=True), q / J["scale"], np.nan); M.flush()
if __name__ == "__main__":
    np.memmap(O + ".xyz.f4", "f4", "w+", shape=(h, w, 3)).flush(); L = []
    for k, n in [*enumerate(J["xyz"]), *J["maps"].items()]: L.append((k, at, n)); at += n
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 16) as p: p.map(one, L, 1)
    open(O + ".txt", "w").write(J["txt"]); print("UNMAPPED", h, w, sorted(J["maps"]))
