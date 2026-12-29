"""revnet.py CROPSDIR: the ink training's crops where the net and the labels disagree most (crops.tsv and pictures) laid on the review's canvases: the canvases whose paint passes through a crop (1.84 mm a side), most
paint first, and where it stands on their pictures. Copies the pictures and writes review/net.json for revpage.py."""
import collections, json, os, shutil, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hlabels, labels3d, revrender as r
src = sys.argv[1]; C = collections.defaultdict(list)
for l in open(src + "/crops.tsv").read().splitlines()[1:]: t = l.split("\t"); C[t[1]].append((t[0], np.array(list(map(float, t[2:5]))), t[5:]))
os.makedirs(r.R + "/review/img/net", exist_ok=True); O = {}
for s, L in C.items():
    J = json.load(open(f"{r.R}/review/meta/{s}.json")); hit = collections.defaultdict(list)
    for d in hlabels.canvases(r.S[s][2]):
        n = os.path.basename(d)
        if n not in J: continue
        c = hlabels.Canvas(d); ST = r.ST; I, V = c.ink[::ST, ::ST], c.vou[::ST, ::ST]; h = 96 * 9.6 / c.um; mm = c.pxum * ST / 1000; y, x = np.nonzero((I | V)[::2, ::2]); y *= 2; x *= 2; q = labels3d.up(c.a, y * ST * c.s, x * ST * c.s); B = None; side = c.side if c.side in (1, -1) else 1
        for f, z, v in L:
            k = (np.abs(q - z) < h).all(-1); i = k & I[y, x]
            if k.sum() < 30: continue
            if B is None: B = sorted(r.regions(I | V, round(.8 / mm)), key=lambda b: -I[b[0]:b[2], b[1]:b[3]].sum())
            for e, (y0, x0, y1, x1) in enumerate(B):
                y1, x1 = min(y1, I.shape[0]), min(x1, I.shape[1]); m = k & (y >= y0) & (y < y1) & (x >= x0) & (x < x1)
                if m.sum() < 30: continue
                H, W = y1 - y0, x1 - x0; a, b, c_, d_ = y[m].min() - y0, x[m].min() - x0, y[m].max() - y0 + 2, x[m].max() - x0 + 2
                if side > 0: b, d_ = W - d_, W - b
                if J[n].get("turn"): a, c_, b, d_ = H - c_, H - a, W - d_, W - b
                hit[f].append((int((m & i).sum()), int(m.sum()), n, e, [round(100 * float(t), 2) for t in (b / W, a / (H + 22), (d_ - b) / W, (c_ - a) / (H + 22))]))
    for f, z, v in L:
        g = sorted(hit[f], reverse=True)[:3]; shutil.copyfile(f"{src}/{f}", f"{r.R}/review/img/net/{f}"); print(f, z.astype(int), v[:2], v[4:], [(t[2][-28:], t[3], t[0], t[1]) for t in g])
        for w, t in enumerate(g):
            if w and t[0] < .25 * g[0][0]: continue
            O.setdefault(f"{s}/{t[2]}", []).append(dict(f=f, c=float(v[0]), p=float(v[1]), i=float(v[4]), b=float(v[5]), r=t[3], x=t[4]))
json.dump(O, open(r.R + "/review/net.json", "w"), indent=0)
