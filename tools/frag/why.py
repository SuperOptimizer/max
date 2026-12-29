"""why.py SEGDIR CT/0 CTDIR TILEDIR ZA ZB [N 40000] [SHEETS all]: why the sheets of SEGDIR end where they end. N border points (grid points beside an empty one; z in [ZA, ZB), all tiles of whose
place are in TILEDIR, wsm's files). From each a point Q is reached 24 voxels outwards, by six steps along the CT's sheet direction. In this order:
  ends      no papyrus at Q: under 25 % of the voxels within 6 in y are over the packing's grey by 3 deviations
  turned    the CT's direction there is not sure (planeness under .2) or turns by over 35 degrees on the way
  noband    no window sees a sheet at Q (band under 1/3 within 5 voxels in y, in every window)
  disagree  windows that hold both points put different steps between them (by over half a turn)
  hop       all windows agree that Q is not on this sheet (|step| over .4)
  taken     windows agree the sheet goes on, and another sheet of the set lies there (within 5 voxels in y): the join was not made
  open      windows agree the sheet goes on, and nothing of the set is there
Beside them, whether the border lies on a window's edge: distance of P to the nearest edge of any window in z and x, against the same for points inside sheets."""
import sys, os, glob, json, subprocess, numpy as np
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import measure as M
a = sys.argv; za, zb = float(a[5]), float(a[6]); NP = int(a[7]) if len(a) > 7 else 40000; UW = os.environ.get("UW", "/root/uw"); rng = np.random.default_rng(1)
S = M.load(a[1], za, zb); nrm = M.ctnormal(a[3]); T = [list(map(int, l.split())) for f in glob.glob(a[4] + "/tiles-z*.tsv") for l in open(f) if l[0] != "#"]; T = {tuple(t[1:4]): t for t in T}.values(); T = np.array(sorted(T))
P, D, sid, isin = [], [], [], []
for i, (n, X, Y, Z, v, f) in enumerate(S):
    G = np.stack([Z, Y, X], -1); p = np.pad(v, 1); w = p[1:-1, 1:-1]; nb = [p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]]; din = np.zeros(G.shape, np.float32); ok = np.zeros(v.shape, bool)
    for (di, dj), e in zip(((-1, 0), (1, 0), (0, -1), (0, 1)), nb):
        b = np.argwhere(w & ~e); q = b - np.array([di, dj]) * 4; k = (q >= 0).all(1) & (q[:, 0] < v.shape[0]) & (q[:, 1] < v.shape[1]); b, q = b[k], q[k]; k = v[q[:, 0], q[:, 1]]; b, q = b[k], q[k]; din[b[:, 0], b[:, 1]] += G[b[:, 0], b[:, 1]] - G[q[:, 0], q[:, 1]]; ok[b[:, 0], b[:, 1]] = True
    P.append(G[ok]); D.append(din[ok]); sid.append(np.full(ok.sum(), i)); k = np.argwhere(v & ~ok); k = k[rng.integers(len(k), size=min(len(k), ok.sum()))]; isin.append(G[k[:, 0], k[:, 1]])
P, D, sid, isin = map(np.concatenate, (P, D, sid, isin)); tot = len(P); k = rng.permutation(tot)[:NP]; P, D, sid = P[k], D[k], sid[k]; isin = isin[rng.permutation(len(isin))[:NP]]
def edge(p):   # to the nearest window edge, z and x
    r = np.full(len(p), 1e9)
    for c, k in ((0, 4), (2, 6)):
        e = np.unique(np.concatenate([T[:, k], T[:, k] + 192])); j = np.searchsorted(e, p[:, c]); r = np.minimum(r, np.minimum(np.abs(p[:, c] - e[np.clip(j, 0, len(e) - 1)]), np.abs(p[:, c] - e[np.clip(j - 1, 0, len(e) - 1)])))
    return r
Q = P.copy(); u = D / np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-6); n0, w0 = nrm(P); mw = w0.copy(); n1 = n0
for _ in range(6):
    n1, w = nrm(Q); t = u - (u * n1).sum(1, keepdims=True) * n1; t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-6); Q += 4 * t; mw = np.minimum(mw, w)
turn = np.degrees(np.arccos(np.clip((n0 * n1).sum(1), -1, 1)))
# the CT at Q
def bx(q):   # 96 voxels in y, 32 in x about a border point: papyrus and packing
    f = "/tmp/whyb%d.u8" % os.getpid(); subprocess.run([UW, "box", a[2], *map(str, (q[0], max(q[1] - 200, 0), q[2], 1, 400, 32)), f], check=True, stdout=subprocess.DEVNULL); r = np.fromfile(f, np.uint8); os.remove(f); return r
pap = np.zeros(len(P)); zi = np.rint(Q[:, 0]).astype(int); shp = json.load(open(a[2] + "/zarr.json"))["shape"]; g = None; o = np.argsort(zi)
for z in np.unique(zi // 16):
    k = np.flatnonzero(zi // 16 == z); y0, y1 = int(Q[k, 1].min()) - 8, int(Q[k, 1].max()) + 9; x0, x1 = int(Q[k, 2].min()), int(Q[k, 2].max()) + 2; f = "/tmp/why%d.u8" % os.getpid()
    subprocess.run([UW, "box", a[2], *map(str, (z * 16, y0, x0, 16, y1 - y0, x1 - x0)), f], check=True, stdout=subprocess.DEVNULL); v = np.fromfile(f, np.uint8).reshape(16, y1 - y0, x1 - x0)
    if g is None: b_ = Q[rng.permutation(len(Q))[:64]].astype(int); c = np.concatenate([bx(q) for q in b_]); g, sd = M.grey(c[c > 0].astype(np.float32)); print('grey', g, sd)
    yy = np.rint(Q[k, 1]).astype(int)[:, None] - y0 + np.arange(-6, 7); pap[k] = (v[(zi[k] - z * 16)[:, None], yy, (np.rint(Q[k, 2]).astype(int) - x0)[:, None]] > g + 3 * sd).mean(1)
os.remove(f)
# the windows
rec = defaultdict(list); H = 96; near = np.zeros(len(P), int)
for t in T:
    o_ = t[4:7]; k = np.flatnonzero(((P >= o_ + 2) & (P < o_ + 190) & (Q >= o_ + 2) & (Q < o_ + 190)).all(1))
    if not len(k): continue
    b = np.fromfile(f"{a[4]}/t{t[0]:07d}.bin", np.uint8); ph = b[:2 * H ** 3].view(np.int16).reshape(H, H, H) / 2048.; bd = b[2 * H ** 3:3 * H ** 3].reshape(H, H, H); s = np.sign((ph[:, 8:-8:4] * 0 + ph[:, 12:-4:4] - ph[:, 4:-12:4])[bd[:, 8:-8:4] > 60].sum() or 1)
    ip, iq = (np.clip(np.rint((p[k] - o_) / 2 - .25).astype(int), 0, H - 1) for p in (P, Q)); st = s * (ph[tuple(iq.T)] - ph[tuple(ip.T)]); yy = np.clip(iq[:, 1][:, None] + np.arange(-2, 3), 0, H - 1); bq = bd[iq[:, 0][:, None], yy, iq[:, 2][:, None]].max(1)
    for j, x, y in zip(k, st, bq): rec[j].append((x, y))
C = M.columns(S); key = np.rint(C[1] / 5).astype(np.int64) * 4000 + np.rint(C[3] / 5).astype(np.int64); o = np.argsort(key); key, cy, cs = key[o], C[2][o], C[0][o]
R = np.array(["" for _ in P], dtype="U10")
for j in range(len(P)):
    r = rec.get(j)
    if not r: R[j] = "nowindow"; continue
    st, bq = map(np.array, zip(*r))
    if pap[j] < .25: R[j] = "ends"
    elif mw[j] < .2 or turn[j] > 35: R[j] = "turned"
    elif bq.max() < 85: R[j] = "noband"
    elif np.ptp(st) > .5: R[j] = "disagree"
    elif abs(np.median(st)) > .4: R[j] = "hop"
    else:
        hit = False
        for dz in (-1, 0, 1):
            for dx in (-1, 0, 1):
                c = (int(np.rint(Q[j, 0] / 5)) + dz) * 4000 + int(np.rint(Q[j, 2] / 5)) + dx; i0, i1 = np.searchsorted(key, [c, c + 1]); hit |= bool(((np.abs(cy[i0:i1] - Q[j, 1]) < 5) & (cs[i0:i1] != sid[j])).any())
        R[j] = "taken" if hit else "open"
nw = np.array([len(rec.get(j, ())) for j in range(len(P))]); ok = R != "nowindow"; print(f"{tot} border points, {ok.sum()} looked at")
for part, m in (("all", ok), ("largest 6 sheets", ok & (sid < 6)), ("the others", ok & (sid >= 6))):
    print(part, " ".join(f"{c} {100 * (R[m] == c).mean():.1f}%" for c in ("ends", "turned", "noband", "disagree", "hop", "taken", "open")))
E = edge(P[ok]); I = edge(isin); print("distance to a window's edge under 4 / 8 / 19 voxels: border", [(E < k).mean().round(3) for k in (4, 8, 19)], "inside", [(I < k).mean().round(3) for k in (4, 8, 19)])
for c in ("ends", "turned", "noband", "disagree", "hop", "taken", "open"): m = R[ok] == c; print("  ", c, "within 8 of an edge %.3f" % (E[m] < 8).mean(), "windows a point %.2f" % nw[ok][m].mean())
np.savez(os.environ.get("OUT", "/root/why.npz"), P=P, Q=Q, R=R, sid=sid, turn=turn, pap=pap, mw=mw)
