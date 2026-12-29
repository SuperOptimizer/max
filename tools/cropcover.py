"""cropcover.py CTDIR LABELS.zarr UM [--fetch SCROLL/VOLUME.zarr LEVEL OUT]: do the trainer's crops around these labels stay inside the CT that was fetched? The cells and the placing of crops
are src/train.c's for labels alone (crop 192^3 at 9.6 um, centred within a quarter crop of a labelled 8^3 block, the centre kept in the cell). Prints the share of 8 crops a cell that touch a
shard which is neither on disk nor known to be empty (absent.txt), the mean share of such a crop that then reads 0, and the shards any possible crop can need. --fetch gets those that are missing
(prints first how many; refuses over 400)."""
import os, sys
import numpy as np
from numcodecs import Zstd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json
a = sys.argv[1:]; ct, la, um = a[0], a[1], float(a[2]); s = 9.6 / um; R = .5 * s * 191; c8 = la[:-5] + "-c8.zarr"
sh = json.load(open(ct + "/zarr.json"))["shape"]; gone = set(open(ct + "/absent.txt").read().split()) if os.path.exists(ct + "/absent.txt") else set(); r = np.random.default_rng(1)
m = json.load(open(c8 + "/.zarray")); B = m["chunks"][0]; C = []; full = set(); hit = tot = 0; lost = []
have = lambda k: "c/%d/%d/%d" % k in gone or os.path.exists(ct + "/c/%d/%d/%d" % k)
def span(lo, hi): return [range(max(int(lo[i]), 0) // 1024, min(int(np.ceil(hi[i])), sh[i] - 1) // 1024 + 1) for i in range(3)]
memo = {}
def ok(k):
    if k not in memo: memo[k] = have(k)
    return memo[k]
for f in os.listdir(c8):
    if f[0] == ".": continue
    k = np.array([int(t) for t in f.split(".")]) * B; v = np.frombuffer(Zstd().decode(open(c8 + "/" + f, "rb").read()), np.uint8).reshape(B, B, B) > 0
    for z in range(0, B, 16):
        for y in range(0, B, 16):
            for x in range(0, B, 16):
                u = v[z:z + 16, y:y + 16, x:x + 16]
                if u.sum() * 200 < u.size: continue
                b = (k + (z, y, x)) * 8; at = np.argwhere(u); C.append(b)
                g = span(b - R, b + 128 + R); full |= {(i, j, l) for i in g[0] for j in g[1] for l in g[2]}
                for p in at[r.integers(len(at), size=8)]:
                    ce = np.clip(8 * (p + .5) + .5 * s * 192 * (r.random(3) - .5), 0, 128); o = np.maximum(np.minimum(b + ce - R, np.array(sh) - 2 - 2 * R), 0); g = span(o, o + 2 * R); tot += 1; q = 0
                    for i in g[0]:
                        for j in g[1]:
                            for l in g[2]:
                                if not ok((i, j, l)): n = np.array((i, j, l)) * 1024; q += np.prod(np.maximum(np.minimum(o + 2 * R, n + 1024) - np.maximum(o, n), 0)) / (2 * R) ** 3
                    if q: hit += 1; lost.append(q)
miss = sorted(k for k in full if not ok(k)); print("%s: %d cells, %d crops drawn, %d (%.2f%%) reach CT that was not fetched, of such a crop a mean %.2f; %d shards needed at most, %d missing" % (os.path.basename(la), len(C), tot, hit, 100 * hit / max(tot, 1), np.mean(lost) if lost else 0, len(full), len(miss)), flush=True)
if "--fetch" in a and miss:
    import ctget
    vol, lv, out = a[a.index("--fetch") + 1:][:3]
    if len(miss) > 400: raise SystemExit("too many")
    ctget.fetch(out, vol, lv, [(z * 1024, y * 1024, x * 1024, z * 1024 + 1, y * 1024 + 1, x * 1024 + 1) for z, y, x in miss])
