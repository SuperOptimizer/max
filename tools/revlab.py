"""revlab.py SET ...: the review's outlines and shares again, after revrender.py and revturn.py: marked places where the set has no written face are unknown to it, many of them specks (revrender.py's own yellow
shows only gaps over .25 mm). Yellow (its own picture): patches of them after a 5 pixel median; the share counts all of them. The meta file gets ink_out and blank_out from it."""
import json, os, sys
import numpy as np
from scipy import ndimage as ndi
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hlabels, labels3d, revrender as r
def draw(b, vou, ink, un, turn):
    """the outlines, and apart from them the unknown; gives the paint's pixels and how many of them lie on dark (air: a hole, a crack or beyond the edge)"""
    H, W = ink.shape; u = ndi.median_filter(un, 5); e = r.edge; p = r.R + "/review/img/" + b
    for x, L in (("-lab.png", [(e(vou | ink), (70, 140, 255)), (e(ink) | e(ndi.binary_dilation(ink)) & ~ink, (255, 45, 45))]), ("-unk.png", [(e(u), (255, 210, 0))])):
        a = r.pal(H, W, L)
        if turn: a.paste(a.crop((0, 0, W, H)).transpose(Image.Transpose.ROTATE_180), (0, 0))
        a.save(p + x, transparency=0, optimize=True)
    c = np.asarray(Image.open(p + "-ct.jpg").convert("L"))[:H]; assert c.shape == ink.shape, b; i = ink[::-1, ::-1] if turn else ink; return int(i.sum()), int((ndi.uniform_filter(c.astype(np.float32), 3)[i] < 70).sum())
for s in sys.argv[1:]:
    f = f"{r.R}/review/meta/{s}.json"; J = json.load(open(f))
    if s in r.F:
        d = r.F[s][0]; z = np.load(d + "/surf.npz"); t = np.isfinite(np.load(d + "/face.npz")["t"]); mk, ink = z["mask"] > .5, z["ink"] > .5; mk, ink, t = (v[::2, ::2] for v in (mk, ink, t)); h, w = (z["mask"].shape[0] // 2, z["mask"].shape[1] // 2); mk, ink, t = (v[:h, :w] for v in (mk, ink, t))
        y0, x0 = [v.min() for v in np.nonzero(mk)]; y1, x1 = [v.max() + 1 for v in np.nonzero(mk)]; w = np.s_[y0:y1, x0:x1]; un = (mk | ink) & ~t; v = J[s]; v["ink_out"] = float((un & ink & mk).sum() / max((ink & mk).sum(), 1) * v["ink"]); v["blank_out"] = float((un & ~ink).sum() / max((mk & ~ink).sum(), 1) * v["blank"]); h_ = draw(v["regions"][0]["b"], mk[w], ink[w], un[w], 0); v["hole"] = h_[1] / max(h_[0], 1); json.dump(J, open(f, "w")); print(s, v["ink_out"] / v["ink"]); continue
    ct, la, zs, mp, carry, left = r.S[s]
    for d in [d for z in zs for d in ([z] if os.path.exists(z + "/record.json") else hlabels.canvases([z]))]:
        n = os.path.basename(d)
        if n not in J or any(l in n for l in left): J.pop(n, None); continue
        c = hlabels.Canvas(d); mm = c.pxum * r.ST / 1000; side = c.side if c.side in (1, -1) else 1; g = labels3d.face(c, False)
        if carry: import edge as ed; g = ed.fill(c, g * c.side, r.C + ct) * c.side
        k = np.isfinite(g); I, V = c.ink[::r.ST, ::r.ST], c.vou[::r.ST, ::r.ST]; B = r.regions(I | V, round(.8 / mm)); A = [0, 0]; Q = []
        for e, (y0, x0, y1, x1) in enumerate(sorted(B, key=lambda b: -I[b[0]:b[2], b[1]:b[3]].sum())):
            y1, x1 = min(y1, I.shape[0]), min(x1, I.shape[1]); w = np.s_[y0:y1, x0:x1]; y, x = np.mgrid[y0:y1, x0:x1] * r.ST; i, v = I[w], V[w]; un = (i | v) & ~k[np.minimum(y // 4, k.shape[0] - 1), np.minimum(x // 4, k.shape[1] - 1)]
            if s == "0358-tschudi": q = c.a[np.minimum((y * c.s).astype(int), c.a.shape[0] - 1), np.minimum((x * c.s).astype(int), c.a.shape[1] - 1), 0]; un |= (i | v) & (q >= 9317)
            A[0] += (un & i).sum(); A[1] += (un & ~i).sum(); p = [t[:, ::-1] for t in (v, i, un)] if side > 0 else (v, i, un); Q.append(draw(J[n]["regions"][e]["b"], *p, J[n].get("turn", 0)))
        J[n]["ink_out"], J[n]["blank_out"] = (float(t * (mm / 10) ** 2) for t in A); J[n]["hole"] = sum(q[1] for q in Q) / max(sum(q[0] for q in Q), 1); json.dump(J, open(f, "w"))
    json.dump(J, open(f, "w")); print(s, len(J), "paint without a face %.2f" % (sum(v["ink_out"] for v in J.values()) / sum(v["ink"] for v in J.values())), flush=True)
