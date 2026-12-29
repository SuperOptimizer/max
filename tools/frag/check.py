"""check.py SETDIR NZ NY NX: every sheet opens, its files agree with each other and with sheets.tsv, its points lie in the scan, neighbouring points lie about 5 voxels apart; no paths or addresses in text files"""
import sys, os, glob, json, re, numpy as np
from PIL import Image
d = sys.argv[1]; sh = list(map(int, sys.argv[2:5]))[::-1]; L = [l.split("\t") for l in open(d + "/sheets.tsv").read().split("\n")[1:] if l]; bad = []; A = 0; J = 0; E = 0; far = []; names = sorted(os.path.basename(x) for x in glob.glob(d + "/s[0-9]*") if os.path.isdir(x))
if names != sorted(l[0] for l in L): bad.append("sheets.tsv and the directories differ")
for l in L:
    s = f"{d}/{l[0]}"
    try: P = [np.asarray(Image.open(f"{s}/{c}.tif")) for c in "xyz"]; F = np.asarray(Image.open(s + "/filled.png")); m = json.load(open(s + "/meta.json"))
    except Exception as e: bad.append(f"{l[0]} {e!r}"[:90]); continue
    v = P[2] > 0; ok = all(p.shape == F.shape and p.dtype == np.float32 for p in P) and F.shape == (int(l[2]), int(l[3])) and all((((p > 0) == v).all() and np.isfinite(p).all() and (p[~v] == -1).all() and p[v].max() < n) for p, n in zip(P, sh)) and (np.isin(F, (90, 170, 210)) == v).all() and abs(m["area_cm2"] - float(l[4])) < .011 and m["level"] == 0 and ".zarr" in m["volume"]
    if not ok: bad.append(l[0] + " files disagree or points outside")
    Q = np.stack(P, -1); n = 0
    for ax in (0, 1): D = np.linalg.norm(np.diff(Q, axis=ax), axis=-1); w = np.diff(v.astype(int), axis=ax) == 0; w &= (v[1:] if ax == 0 else v[:, 1:]); E += w.sum(); n += (D[w] > 15).sum()
    J += n; A += m["area_cm2"]
    if n: far.append((int(n), l[0]))
T = [f for f in glob.glob(d + "/**/*", recursive=True) if f.endswith((".json", ".tsv", ".md", ".txt"))]
for f in T:
    if re.search(r"/root|/home|[A-Z]:[\\/]|Users|vast|\d+\.\d+\.\d+\.\d+|@", open(f, encoding="utf8").read()): bad.append("path or address in " + os.path.basename(f))
sz = sum(os.path.getsize(f) for f in glob.glob(d + "/**/*", recursive=True) if os.path.isfile(f)); print(len(L), "sheets, %.1f cm2, %.1f MB; steps over 15 voxels: %d of %d (%.4f %%); most:" % (A, sz / 1e6, J, E, 100 * J / max(E, 1)), sorted(far, reverse=True)[:8]); print("bad:", bad or "none")
