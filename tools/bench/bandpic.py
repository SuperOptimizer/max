"""bandpic.py BOX OUT.png [X] [ZOOM: z y size]: an axial cut of a box (z down, y to the right) through box voxel X: the CT plain, with the old surfaces (crossings on horizontal rays, joined from row to row by number) and with the new ones (vsheet.py: level sets of the 3D field). A colour a number, three in turn"""
import sys, numpy as np
from PIL import Image, ImageDraw, ImageFont
D, out = sys.argv[1:3]; B = [int(float(v)) for v in open(D + "/box.txt").read().split()[:6]]; n = (B[1] - B[0], B[3] - B[2], B[5] - B[4]); X = int(sys.argv[3]) if len(sys.argv) > 3 else n[2] // 2; ct = np.memmap(D + "/ct.u8", np.uint8, "r", shape=n)[:, :, X].astype(float); z0, y0, sz = map(int, sys.argv[4:7]) if len(sys.argv) > 6 and sys.argv[4] != "--marks" else (0, 0, max(n[:2])); K = max(1, 1100 // sz); COL = [(255, 90, 60), (60, 200, 255), (255, 215, 0)]; F = ImageFont.load_default(26)
c = ct[z0:z0 + sz, y0:y0 + sz]; lo, hi = np.percentile(c[c > 0], [2, 99.5]); G = Image.fromarray((((c - lo) / (hi - lo)).clip(0, 1) * 255).astype(np.uint8)).resize((c.shape[1] * K, c.shape[0] * K), Image.BICUBIC).convert("RGB"); G2 = G.point(lambda v: int(v * .75)); W, H = G.size; P = [G, G2.copy(), G2.copy()]
O = np.load(D + "/old.npy"); O = O[abs(O[:, 2] - B[4] - X) < 6]; d = ImageDraw.Draw(P[1]); by = {}
for z, y, x, no, t in O: by.setdefault((int(no), int(z) - B[0]), []).append(y - B[2])
for (no, z), ys in by.items():
    y = float(np.median(ys)); nx = by.get((no, z + 8)); a = ((y - y0) * K, (z - z0) * K)
    if nx and abs(float(np.median(nx)) - y) < 28 * 1.5: d.line([a, ((float(np.median(nx)) - y0) * K, (z + 8 - z0) * K)], fill=COL[no % 3], width=2)
    else: d.ellipse((a[0] - 2, a[1] - 2, a[0] + 2, a[1] + 2), fill=COL[no % 3])
Z = np.load(D + "/v3.npz"); num = Z["num"][:, :, X // 2].astype(float); S = np.where(num > -32768, num + Z["phi"][:, :, X // 2] / 254., np.nan); zz, yy = (np.arange(H) + .5) / K + z0, (np.arange(W) + .5) / K + y0; f = lambda v: np.clip(v / 2 - .5, 0, None); a, b = f(zz), f(yy); i, j = np.minimum(a.astype(int), S.shape[0] - 2), np.minimum(b.astype(int), S.shape[1] - 2); u, v = (a - i)[:, None], (b - j)[None]
C = [S[np.ix_(i + p, j + q)] for p in (0, 1) for q in (0, 1)]; sp = np.nanmax(C, 0) - np.nanmin(C, 0); V = (C[0] * (1 - v) + C[1] * v) * (1 - u) + (C[2] * (1 - v) + C[3] * v) * u; V[~(sp < .9)] = np.nan; q = np.floor(V); A = np.array(P[2]); m = np.zeros(V.shape, bool); no = np.zeros(V.shape, int)
for ax in (0, 1):
    p = np.diff(q, axis=ax); e = np.isfinite(p) & (abs(p) == 1); s = (slice(0, -1), slice(None)) if ax == 0 else (slice(None), slice(0, -1)); hiq = np.maximum(q[1:] if ax == 0 else q[:, 1:], q[s]); m[s] |= e; no[s] = np.where(e, np.nan_to_num(hiq).astype(int), no[s])
for k in range(3): r = m & (no % 3 == k); r[1:] |= r[:-1]; A[r] = COL[k]
P[2] = Image.fromarray(A); import os   # faults.py --x X, old and new: one mark for all walks that end within 14 voxels of each other
MK = {"gap": (255, 255, 255), "jump": (255, 0, 255), "dislocation": (0, 255, 0), "tear": (150, 150, 150)}; cnt = ["", "", ""]
for k, nm in ((1, "old"), (2, "new")):
    if not os.path.exists(f"{D}/faults-{nm}-cut.npz") or "--marks" not in sys.argv: continue
    Q = np.load(f"{D}/faults-{nm}-cut.npz"); d = ImageDraw.Draw(P[k]); got = []
    for kd in ("dislocation", "jump", "gap", "tear"):
        c_ = 0
        for z, y, _ in Q["at"][Q["kind"] == kd]:
            if any((z - a) ** 2 + (y - b) ** 2 < 196 for a, b in got): continue
            got.append((z, y)); c_ += 1; r = 4 if kd == "tear" else 8; a, b = (y - y0) * K, (z - z0) * K; d.ellipse((a - r, b - r, a + r, b + r), outline=MK[kd], width=2)
        cnt[k] += f"  {dict(gap='gap', jump='jump', dislocation='sheet lost or added', tear='tear in the CT')[kd]} {c_}"
M = Image.new("RGB", (3 * W + 20, H + 76), (255, 255, 255)); dd = ImageDraw.Draw(M)
for k, t in enumerate(("CT", "surfaces now (horizontal rays)", "new: level sets of the 3D field")): M.paste(P[k], (k * (W + 10), 40)); dd.text((k * (W + 10) + 4, 4), t, fill=(20, 20, 20), font=F)
for k in (1, 2):
    if cnt[k]: dd.text((k * (W + 10) + 4, H + 44), "marked:" + cnt[k], fill=(20, 20, 20), font=ImageFont.load_default(20))
M.save(out); print(M.size)
