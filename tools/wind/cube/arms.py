"""arms.py GROUP ..: the arms of docs/nets.md. GROUP: NAME=SAVE,SAVE,.. (figure: the mean of its saves), the first is the control. Share of pairs over half a turn off at .23 / .61 / 1.23 mm on the taught and the unseen boxes (cube middle's files, tb/SAVE-{taught,unseen}), mean of scrolls and its error;
the difference to the control box by box, meaned over each scroll's boxes, error by the scrolls' spread. UNW=1: --phase's own answer is counted too (its steps from cell to cell, each taken to the nearest of the running phase's, joined by weighted least squares), as SAVE*. VIEW=1: only the boxes that have a 2.4 um view of their own"""
import os, subprocess, sys, shutil, numpy as np
from scipy.fft import dctn, idctn
src = open("/root/spot/job/v/bins/say.py").read().split("Z = np.indices")[0]; A0 = sys.argv; exec(src)
GR = [(a.split("=")[0], a.split("=")[1].split(",")) for a in A0[1:]]; UNW = os.environ.get("UNW") == "1"; kinds = os.environ.get("KINDS", "taught unseen").split(); E = {}
k1 = 2 - 2 * np.cos(np.pi * np.arange(H) / H); LAM = k1[:, None, None] + k1[None, :, None] + k1[None, None, :]; LAM[0, 0, 0] = 1
def unw(V, c, s):
    L = np.hypot(c, s) + 1e-4; th = np.arctan2(s, c) / (2 * np.pi); W, D = [], []
    for x in range(3):
        a, b = [slice(None)] * 3, [slice(None)] * 3; a[x], b[x] = slice(1, None), slice(0, -1); a, b = tuple(a), tuple(b); p = V[a] - V[b]; d = th[a] - th[b] - p; W.append(np.minimum(L[a], L[b]) ** 2 + 1e-3); D.append(p + d - np.rint(d))
    def div(F): o = np.zeros((H,) * 3); [(np.add(o[(slice(None),) * x + (slice(1, None),)], F[x], out=o[(slice(None),) * x + (slice(1, None),)]), np.subtract(o[(slice(None),) * x + (slice(0, -1),)], F[x], out=o[(slice(None),) * x + (slice(0, -1),)])) for x in range(3)]; return o
    def Ax(u): return div([W[x] * np.diff(u, axis=x) for x in range(3)])
    def pre(r): z = dctn(r, norm="ortho") / LAM; z[0, 0, 0] = 0; return idctn(z, norm="ortho")
    u = V - V.mean(); r = div([W[x] * D[x] for x in range(3)]) - Ax(u); z = pre(r); p = z; rz = (r * z).sum(); r0 = np.linalg.norm(r)
    for _ in range(60):
        q = Ax(p); al = rz / (p * q).sum(); u = u + al * p; r = r - al * q
        if np.linalg.norm(r) < 1e-3 * r0: break
        z = pre(r); n = (r * z).sum(); p = z + n / rz * p; rz = n
    return u
def err(V, P, ok):
    o = []
    for g in C:
        D = [], []
        for x in range(3): a, b = pairs(ok, g, x); e = a & b; u, v = pairs(V, g, x); D[0].append((u - v)[e]); u, v = pairs(P, g, x); D[1].append((u - v)[e])
        d, t = map(np.concatenate, D); o.append(100 * min((abs(d - t) > .5).mean(), (abs(d + t) > .5).mean()))
    return o
def m(S, v): Q = sorted(set(S)); M = np.array([np.mean(v[[s == q for s in S]], 0) for q in Q]); return M.mean(0), M.std(0, ddof=1) / np.sqrt(len(Q))
for kind in kinds:
    F = [p for p in open(J + f"v/{kind}.lst").read().split()]; S = [p.split("/")[-1].split("-")[0] for p in F]; T = {n: [] for n, _ in GR}; U = {n: [] for n, _ in GR}
    Q = [(i, p) for i, p in enumerate(F) if os.environ.get("VIEW") != "1" or os.path.exists(J + "fine/" + p.split("/")[-1].replace(".syn", "") + ".fine")]; S = [S[i] for i, _ in Q]
    for i, p in Q:
        P, ok, _ = lab(p)
        for n, sv in GR:
            a = []; b = []
            for q in sv:
                f = f"{J}tb/{q}-{kind}/t{i:07d}.bin"; V = np.fromfile(f, "<i2", H ** 3).reshape(H, H, H) / 2048.; a.append(err(V, P, ok))
                if UNW and os.path.getsize(f) > 5 * H ** 3: c, s = np.fromfile(f, "i1", offset=4 * H ** 3).reshape(2, H, H, H) / 127.; b.append(err(unw(V, c, s), P, ok))
            T[n].append(np.mean(a, 0)); U[n].append(np.mean(b, 0) if b else [np.nan] * 3)
    print(f"{kind}: {len(Q)} boxes, {len(set(S))} scrolls; over half a turn off at .23 / .61 / 1.23 mm, %"); c = np.array(T[GR[0][0]])
    for X, st in ((T, ""), (U, "*")):
        for n, _ in GR:
            v = np.array(X[n])
            if np.isnan(v).any(): continue
            a, e = m(S, v); l = f"  {n + st:14s}" + " / ".join(f"{x:5.1f} +-{y:4.1f}" for x, y in zip(a, e))
            if n + st != GR[0][0]: a, e = m(S, v - c); l += "   less " + GR[0][0] + " " + " / ".join(f"{x:+5.1f} +-{y:4.1f}" for x, y in zip(a, e))
            print(l)
