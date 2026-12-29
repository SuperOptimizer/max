"""measure.py DATA [--write]: what the stream has drawn so far (DATA/drawn.tsv), by source and scan: boxes, places refused and why, seconds and MB a box, papyrus known, rays that contradict each other, how far the surfaces lie from their sheets' middles.
--write: DATA/off.json, each source's fixed shift (the middle of its boxes' shifts, in voxels of 2.4 um), which the stream then uses; only from lines drawn with --measure 1 and without a shift"""
import collections, json, os, re, sys
import numpy as np
D = sys.argv[1]; S = collections.defaultdict(list); N = collections.Counter(); C = collections.Counter()
for l in open(D + "/drawn.tsv"):
    f = l.rstrip("\n").split("\t"); k = (f[3], f[4].split("-")[0] + " " + f[5] + " " + f[6]); why = f[12]; N[k[0], re.sub(r"[\d.]+", "#", why)[:60]] += 1; C[f[3], f[11]] += why == "used"
    if why != "used": continue
    g = lambda p: [float(x) for x in re.search(p, f[16]).groups()]; S[k].append([float(f[13]) / 1e6, float(f[14]), float(f[15]), *g(r"known ([\d.]+)"), *g(r"turns ([\d.]+)"), *g(r"contradict ([\d.]+)"), *g(r"sheet to sheet (\d+) um"), *g(r"middle (-?[\d.]+) um \((-?[\d.]+) - (-?[\d.]+)\)"), *g(r"clear at ([\d.]+)")])
off = {}
for k, v in sorted(S.items()):
    v = np.array(v); m = np.median(v, 0); se = 1.25 * v[:, 7].std() / len(v) ** .5; print(f"{k[0]:7s} {k[1]:28s} {len(v):5d} boxes, {v[:, 0].mean():6.1f} MB, {v[:, 1].mean():5.1f} s to fetch, {v[:, 2].mean():5.1f} s in all; known {m[3]:.2f}, turns {m[4]:.1f}, contradict {m[5]:.3f}, sheet to sheet {m[6]:.0f} um; off the middle {m[7]:+.1f} +- {se:.1f} um (places {m[8]:+.0f} to {m[9]:+.0f}), clear at {m[10]:.2f}"); off.setdefault(k[0], []).append(v[:, 7])
for (k, w), n in sorted(N.items()): print(f"  {k:7s} {n:5d} {w}")
if "--write" in sys.argv: json.dump({k: dict(off=round(float(np.median(np.concatenate(v))) / 2.4, 1)) for k, v in off.items()}, open(D + "/off.json", "w")); print(open(D + "/off.json").read())
