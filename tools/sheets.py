"""sheets.py OUT.png ITEMS [--scale raw|share] [--rows N (6)] [--zoom Z (1)] NAME=ZARR...: labelled sheets laid flat, to judge by eye whether letters can be
read. Only outputs are ever flattened, for viewing; no net sees these pictures.
ITEMS: p4h:P4H_DIR:LOC.tsv (its boxes b0..b3, sheets that run on from box to box joined) or an item directory with surf.bin and vol9.zarr.
A row a sheet (the largest first): the CT on the surface, each NAME's maximum over |t| <= 2 voxels (9.362 um) along the normal, the labels. ZARR: ink (u8) on the scan's
9.6 um grid (p4h only), or on the box's own vol9 grid with {b} for the box (b0..) or, for an item, with nothing in it.
--scale raw: the probability as it is, 0 black to 1 white, for every column alike; share: every column's brightest 5% white and its darker half black."""
import os, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p4h import R, surf, tri
from zr import read
def split(p):
    """each point's sheet: rows of the label grid follow one another; a sheet ends where a row starts far from the rows before"""
    b = np.r_[0, np.nonzero(np.linalg.norm(np.diff(p, axis=0), axis=1) > 3)[0] + 1]; s = np.zeros(len(p), int); k = 0
    for i, j in zip(b[:-1], b[1:]):
        k += np.linalg.norm(p[max(i - 700, 0):j] - p[j], axis=1).min() > 6; s[j:] = k
    return s
def join(P, N, S):
    """sheets (S: label a point) that touch and face the same way become one"""
    n = S.max() + 1; par = list(range(n)); key = [np.unique((P[S == k] // 3).astype(np.int64) @ np.array([1 << 40, 1 << 20, 1])) for k in range(n)]; nm = [N[S == k].mean(0) for k in range(n)]
    def f(i):
        while par[i] != i: i = par[i]
        return i
    near = np.array([[a, b, c] for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]) @ np.array([1 << 40, 1 << 20, 1])
    for i in range(n):
        g = np.unique(key[i][:, None] + near)
        for j in range(i + 1, n):
            if np.isin(key[j], g).sum() > 40 and abs(nm[i] @ nm[j]) / np.linalg.norm(nm[i]) / np.linalg.norm(nm[j]) > .8: par[f(j)] = f(i)
    return np.array([f(i) for i in range(n)])[S]
def show(v, how):
    if how == "raw": return np.clip(v, 0, 255)
    a, b = np.percentile(v, [50, 95]); return np.clip((v - a) / max(b - a, 1e-3), 0, 1) * 255
if __name__ == "__main__":
    a = sys.argv[1:]; o = {"--scale": "raw", "--rows": "6", "--zoom": "1"}
    for k in o:
        if k in a: i = a.index(k); o[k] = a[i + 1]; del a[i:i + 2]
    out, items, specs = a[0], a[1], [x.split("=", 1) for x in a[2:]]; P, N, Y, S, C = [], [], [], [], [[] for _ in range(len(specs) + 1)]; ns = 0
    if items.startswith("p4h:"):
        d, loc = items[4:].rsplit(":", 1); O = {l.split("\t")[0]: np.array(list(map(float, l.split("\t")[1:4]))) for l in open(loc)}
        B = [(b, f"{d}/{b}/p4h-{b}", O[b]) for b in sorted(O)]
    else: B = [("", items, np.zeros(3))]
    for b, dr, org in B:
        pos, nrm, ink = surf(dr); s = split(pos); S.append(s + ns); ns += s.max() + 1; P.append(pos + org / R); N.append(nrm); Y.append(ink)
        for c, (nm, z) in zip(C, [("ct", dr + "/vol9.zarr")] + specs):
            own = nm == "ct" or "{b}" in z or not b; q, st = (pos, 1) if own else (org + pos * R, R); lo = np.maximum(np.floor(q.min(0)).astype(int) - 8, 0)
            v = read(z.replace("{b}", b), *lo, *(np.ceil(q.max(0)).astype(int) + 8 - lo)).astype(np.float32); m = np.zeros(len(q), np.float32)
            for t in ([0] if nm == "ct" else np.arange(-2, 2.1, .5)):
                e = q - lo + t * st * nrm; ok = ((e >= 0) & (e < np.array(v.shape) - 1.001)).all(1); m[ok] = np.maximum(m[ok], tri(v, e[ok]))
            c.append(m)
    P, N, Y = map(np.concatenate, (P, N, Y)); S = join(P, N, np.concatenate(S)); C = [np.concatenate(c) for c in C]; rows = []
    for g in np.unique(S):
        m = S == g
        if m.sum() < 8000: continue
        p = P[m] - P[m].mean(0); n = N[m].mean(0); n /= np.linalg.norm(n); u = np.array([1, 0, 0.]); u -= n * u[0]; u /= np.linalg.norm(u); w = np.cross(n, u)
        i, j = (p @ u).round().astype(int), (p @ w).round().astype(int); i -= i.min(); j -= j.min(); sh = (i.max() + 1, j.max() + 1); im = []
        for k, v in enumerate([c[m] for c in C] + [Y[m] * 200. + 55]):
            if k == 0: a0, b0 = np.percentile(v, [2, 98]); v = np.clip((v - a0) / (b0 - a0), 0, 1) * 254 + 1
            elif k <= len(specs): v = show(v, o["--scale"]) * .9 + 25   # (the sheet's outline stays visible: 0 is dark grey)
            x = np.zeros(sh); x[i, j] = v
            for _ in range(2):
                h = x == 0; x[h] = np.maximum.reduce([np.roll(x, 1, 0), np.roll(x, -1, 0), np.roll(x, 1, 1), np.roll(x, -1, 1)])[h]
            im.append(np.pad(x, 6))
        rows.append((int(m.sum()), np.concatenate(im, 1)))
    rows.sort(key=lambda r: -r[0]); rows = rows[:int(o["--rows"])]; W = max(r[1].shape[1] for r in rows)
    im = Image.fromarray(np.concatenate([np.pad(r[1], ((0, 8), (0, W - r[1].shape[1]))) for r in rows]).astype(np.uint8)); z = float(o["--zoom"])
    im.resize((int(im.width * z), int(im.height * z)), Image.LANCZOS).save(out); print("columns: ct", *[n for n, _ in specs], "labels; points a row:", [r[0] for r in rows], "scale", o["--scale"])
