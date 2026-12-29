"""v3val.py LIST WSM V3CKPT BIGNET NET.nwc SIDE: the boxes held back from the stream (their labels are unwraps, not traces) read by WSM v3 and by a net of ours: the same pairs, in windows of 1.23 mm cut alike.
v3 reads the box at 9.6 um in tiles of 192 (1.84 mm, so it sees more round a window than a net of 512^3 does), the net SIDE^3 at 2.4 um. Pairs of labelled papyrus along the axes, 12, 32, 64 cells of 9.6 um apart: the share over half a turn off; kept: turns counted for one, 32 cells apart.
What it answers: is the ground itself, or its labels, what a net fails on, or the net?"""
import os, shutil, subprocess, sys
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
def score(p, t, ok):
    s = 0; out = []; q = 0.; tt = 0.
    for d in (12, 32, 64):
        n = b = 0
        for a in range(3):
            i = [slice(None)] * 3; j = list(i); i[a] = slice(None, -d); j[a] = slice(d, None); i, j = tuple(i), tuple(j); k = ok[i] & ok[j]; dp, dt = (p[j] - p[i])[k], (t[j] - t[i])[k]
            out.append((d, dp, dt))
    s = np.sign(sum((x[1] * x[2]).sum() for x in out if x[0] == 12)) or 1.; r = []
    for d in (12, 32, 64): e = np.concatenate([abs(s * x[1] - x[2]) for x in out if x[0] == d]); r += [e.size, float((e > .5).sum())]
    for x in out:
        if x[0] == 32: k = abs(x[2]) > 1; tt += abs(x[2][k]).sum(); q += (s * x[1][k] * np.sign(x[2][k])).sum()
    g = np.random.default_rng(1); c = np.argwhere(ok); m = np.zeros(4)   # along one sheet, .8 to 1.1 mm: how far the turn drifts there, as the judge's fibres ask
    if len(c) > 1000: i, j = c[g.integers(0, len(c), (2, 3000000))]; d = np.linalg.norm(i - j, axis=1); k = (d > 83) & (d < 115); i, j = tuple(i[k].T), tuple(j[k].T); k = abs(t[i] - t[j]) < .1; e = abs(p[i] - p[j])[k]; m = np.array([1, np.median(e), np.mean(e > .5), 0]) if k.sum() > 200 else m
    return np.array(r + [tt, q, *m])
def trio(p, v, t, ok):
    """the same pairs seen by net p, v3 v and the label t: n; both off the label but together (the label stands alone); the net alone; v3 alone; all three apart"""
    out = np.zeros(15)
    for u, d in enumerate((12, 32, 64)):
        D = [[], [], []]
        for a in range(3):
            i = [slice(None)] * 3; j = list(i); i[a] = slice(None, -d); j[a] = slice(d, None); i, j = tuple(i), tuple(j); k = ok[i] & ok[j]
            for q, x in zip(D, (p, v, t)): q.append((x[j] - x[i])[k])
        P, W, L = map(np.concatenate, D)
        if u == 0: sp, sv = np.sign((P * L).sum()) or 1., np.sign((W * L).sum()) or 1.
        P, W = sp * P, sv * W; a, b, c = abs(P - W) < .5, abs(P - L) < .5, abs(W - L) < .5; out[5 * u:5 * u + 5] = len(L), (a & ~b & ~c).sum(), (c & ~b).sum(), (b & ~c).sum(), (~a & ~b & ~c).sum()
    return out
def main():
    L, wsm, ck, big, net, S = sys.argv[1:7]; S = int(S); T = "/dev/shm/v3val"; h = S // 4; tot = {"v3": {}, "net": {}}
    for b in open(L).read().split():
        shutil.rmtree(T, ignore_errors=True); os.makedirs(T); ct = np.fromfile(b + "/ct.u8", "u1").reshape(1024, 1024, 1024); c = np.empty((256,) * 3, "u1")
        for z in range(256): x = ct[4 * z:4 * z + 4].reshape(4, 256, 4, 256, 4).astype("f4"); n = (x > 0).sum((0, 2, 4)); c[z] = np.where(n > 31, np.rint(x.sum((0, 2, 4)) / np.maximum(n, 1)).clip(1, 255), 0)
        c.tofile(T + "/c.u8"); t = np.fromfile(b + "/T.f32", "<f4").reshape(c.shape); ok = (np.fromfile(b + "/m.u8", "u1").reshape(c.shape) > 0) & (np.fromfile(b + "/see.u8", "u1").reshape(c.shape) > 127)
        at = np.array([(z, y, x) for z in range(0, 256, h) for y in range(0, 256, h) for x in range(0, 256, h)]); np.savetxt(T + "/at", at * 4 + S // 2, "%d")
        for cmd in ([wsm, "tiles", ck, T + "/c.u8", "256", "256", "256", T + "/v", "--overlap", "128", "--minfg", "0", "--pack", "0"], [big, "tiles", net, b + "/ct.u8", "1024", "1024", "1024", T + "/n", "--side", str(S), "--um", "2.4", "--at", T + "/at", "--tile", str(S), "--minfg", "0"]):
            os.makedirs(cmd[7], exist_ok=True); q = subprocess.run(cmd, capture_output=True, text=True)
            if q.returncode: raise SystemExit(q.stdout[-500:] + q.stderr[-800:])
        V = {}
        for l in open(next(f"{T}/v/{f}" for f in os.listdir(T + "/v") if f.endswith(".tsv"))):
            if l[0].isdigit(): l = [int(x) for x in l.split()]; V[tuple(l[4:7])] = zoom(np.fromfile(f"{T}/v/t{l[0]:07d}.bin", "u1")[:2 * 96 ** 3].view("<i2").reshape(96, 96, 96) / 2048., 2, order=1, mode="nearest", grid_mode=True)
        r = {"v3": np.zeros(12), "net": np.zeros(12)}; R = np.zeros(15)
        for k, a in enumerate(at):
            w = tuple(slice(i, i + h) for i in a); o = tuple(int(i >= 128) * 64 for i in a); q = np.fromfile(f"{T}/n/t{k:07d}.bin", "u1")[:2 * h ** 3].view("<i2").reshape(h, h, h) / 2048.
            z3 = V[o][tuple(slice(i - j, i - j + h) for i, j in zip(a, o))]; r["net"] += score(q, t[w], ok[w]); r["v3"] += score(z3, t[w], ok[w]); R += trio(q, z3, t[w], ok[w])
        src = b.rsplit("-", 1)[1]; ALL.setdefault(src, []).append(R); print(f"{os.path.basename(b):18s} odd one out:" + "".join(f"  {d}: label {R[5 * i + 1] / max(R[5 * i], 1):.3f} net {R[5 * i + 2] / max(R[5 * i], 1):.3f} v3 {R[5 * i + 3] / max(R[5 * i], 1):.3f} all {R[5 * i + 4] / max(R[5 * i], 1):.3f}" for i, d in enumerate((12, 32, 64))), flush=True)
        for n, x in r.items(): tot[n][src] = tot[n].get(src, 0) + x / max(x[0], 1); tot[n]["all"] = tot[n].get("all", 0) + x / max(x[0], 1); print(f"{os.path.basename(b):18s} {n:4s}" + "".join(f" {d}: {x[2 * i + 1] / max(x[2 * i], 1):.3f}" for i, d in enumerate((12, 32, 64))) + f" kept {x[7] / max(x[6], 1):.2f} | along a sheet, 1 mm: off by {x[9] / max(x[8], 1):.2f}, over half {x[10] / max(x[8], 1):.3f}", flush=True)
    for s in tot["v3"]:
        for n in tot: x = tot[n][s]; print(f"{s:18s} {n:4s}" + "".join(f" {d}: {x[2 * i + 1] / x[2 * i]:.3f}" for i, d in enumerate((12, 32, 64))) + f" kept {x[7] / x[6]:.2f} | along a sheet, 1 mm: off by {x[9] / max(x[8], 1e-9):.2f}, over half {x[10] / max(x[8], 1e-9):.3f}")
    for src, x in ALL.items(): m = np.mean([[R[5 * i + j] / max(R[5 * i], 1) for i in range(3) for j in range(1, 5)] for R in x], 0); print(f"{src:18s} odd one out:" + "".join(f"  {d}: label {m[4 * i]:.3f} net {m[4 * i + 1]:.3f} v3 {m[4 * i + 2]:.3f} all {m[4 * i + 3]:.3f}" for i, d in enumerate((12, 32, 64))))
    shutil.rmtree(T)
ALL = {}
main()
