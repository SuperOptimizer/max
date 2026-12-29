"""flatpic.py DIR C0 C1 R0 R1 OUT.png NAME LINES.npz [NAME2 LINES2.npz] [--scale S] [--title T] [--under]: columns C0 .. C1, rows R0 .. R1 of the flat strip: above the scan's grey as sampled (pic<NAME>.u8, only stretched, 1st to 99.5th hundredth), below the same with the fibres of flatlines.py. A fibre is a band as wide as the net says at each place, 32 % opaque, one colour a chain; a join over a break is a white outline, a piece too weak to stand alone, used by a join, an outline in the chain's colour. A second kind (NAME2) is drawn over the same ground in cold colours, the first in warm ones. --under: first kind's ground from NAME2. After band.py"""
import sys, colorsys, numpy as np, cv2
def home(Z, h, w):   # points x, y, width in the strip's own picture (turned and mirrored pictures undone)
    P = Z["P"].astype("f8"); x, y = P[:, 0], P[:, 1]; t, m = (k in Z and bool(Z[k]) for k in ("turn", "mirror"))
    if t: r = h * 8 - 1 - x; c = w * 8 - 1 - y if m else y
    else: r = y; c = w * 8 - 1 - x if m else x
    return np.stack([c, r, P[:, 2]], 1)
def chains(n, J):
    par = list(range(n))
    def root(i):
        while par[i] != i: i = par[i]
        return i
    for a, _, b, _ in J: par[root(a)] = root(b)
    return np.array([root(i) for i in range(n)])
def grey(I, S):
    k = I == 0; lo, hi = np.percentile(I[~k], [1, 99.5]); g = np.clip((I.astype("f4") - lo) * 255 / (hi - lo), 0, 255); g[k] = 0; g = g.astype("u1"); g = cv2.resize(g, None, fx=S, fy=S, interpolation=cv2.INTER_LINEAR if S > 1 else cv2.INTER_AREA) if S != 1 else g; return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
def fibres(B, Z, hw, x0, y0, S, hue):
    P, off, J, good = home(Z, *hw), Z["off"], Z["J"], Z["good"]; R = chains(len(off) - 1, J); H, W = B.shape[:2]; inj = np.zeros(len(good), bool); inj[J[:, 0]] = inj[J[:, 2]] = 1; n = [0, 0]
    def poly(q): d = np.gradient(q[:, :2], axis=0); o = np.stack([-d[:, 1], d[:, 0]], 1) / np.maximum(1e-6, np.hypot(*d.T))[:, None] * q[:, 2:] / 2; return np.rint((np.vstack([q[:, :2] + o, (q[:, :2] - o)[::-1]]) - [x0, y0]) * S * 16).astype("i4")
    seen = lambda q: q[:, 0].max() > x0 and q[:, 0].min() < x0 + W / S and q[:, 1].max() > y0 and q[:, 1].min() < y0 + H / S
    c = lambda i: [int(255 * v) for v in colorsys.hsv_to_rgb((hue[0] + (hue[1] - hue[0]) * (R[i] * .381966 % 1)) % 1, .85, 1)][::-1]
    for i in np.flatnonzero(good | inj):
        q = P[off[i]:off[i + 1]]
        if not seen(q): continue
        k = poly(q)
        if good[i]: t = B.copy(); cv2.fillPoly(t, [k], c(i), cv2.LINE_AA, 4); cv2.addWeighted(t, .32, B, .68, 0, dst=B); n[0] += 1
        cv2.polylines(B, [k], True, c(i), 1, cv2.LINE_AA, 4)
    for a, ea, b, eb in J:
        q = np.stack([P[off[a + 1] - 1 if ea else off[a]], P[off[b + 1] - 1 if eb else off[b]]])
        if seen(q): cv2.polylines(B, [poly(np.stack([q[0], q.mean(0), q[1]]))], True, (255, 255, 255), 1, cv2.LINE_AA, 4); n[1] += 1
    return n
def sheet(rows, mm):   # [(title, picture)], pixels a mm -> one picture with a bar
    lab = lambda t, w: cv2.putText(np.zeros((44, w, 3), "u1"), t, (12, 31), cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2, cv2.LINE_AA); w = rows[0][1].shape[1]; b = 5 if w > 8 * mm else 1; f = np.zeros((50, w, 3), "u1"); f[20:28, 12:12 + int(round(b * mm))] = 255; cv2.putText(f, f"{b} mm", (24 + int(b * mm), 34), cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2, cv2.LINE_AA); return np.vstack([v for t, p in rows for v in (lab(t, w), p)] + [f])
if __name__ == "__main__":
    A = sys.argv[1:]; op = lambda k, d: (A.pop(A.index(k) + 1), A.remove(k))[0] if k in A else d; S = float(op("--scale", 1)); T = op("--title", "PHerc0139"); D = A[0]; x0, x1, y0, y1 = (int(v) * 8 for v in A[1:5]); K = A[6:]; h, w = np.load(D + "/ground.npz")["X"].shape[:2]
    pic = lambda e: grey(np.array(np.memmap(f"{D}/pic{e}.u8", "u1", "r", shape=(h * 8, w * 8))[y0:y1, x0:x1]), S); rows = [(f"Raw CT surface, {T}, front layer" if i == 0 else f"Raw CT surface, back layer, {e} voxels", pic(e)) for i, e in enumerate(K[::2])]; B = rows[0][1].copy(); n = [fibres(B, np.load(f), (h, w), x0, y0, S, ((0, 1) if len(K) == 2 else (-.05, .16) if i == 0 else (.48, .68))) for i, f in enumerate(K[1::2])]
    rows.append(("Fibres the 2D net found, at its width; white: joins over breaks" + ("" if len(K) == 2 else "; warm: level, cold: upright"), B)); cv2.imwrite(A[5], sheet(rows, S / .009362)); print(A[5], "fibres, joins", n)
