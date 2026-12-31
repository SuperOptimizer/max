"""uwspiral.py UW DIR: a made scroll whose turn numbers are known, with holes, pressed turns, turned pieces of ground and wrong ties, through uw pair and uw quick: all but 1 % of the strip must get its true number.
Then the dense field (uw fill --rise): how far from the true winding, and does it fall outwards anywhere."""
import os, subprocess, sys
import numpy as np
U, D = os.path.abspath(sys.argv[1]), sys.argv[2]; os.makedirs(D, exist_ok=True); rng = np.random.default_rng(1)
NZ, NY, NX = 2976, 1300, 1300; CY, CX, R0, SP, TURNS = 652., 648., 90., 13., 38
s = [0.]
while s[-1] < TURNS: s.append(s[-1] + 8 / (2 * np.pi * (R0 + SP * s[-1])))
s = np.array(s); NC, H = len(s), NZ // 8
C, R = np.meshgrid(np.arange(NC), np.arange(H), indexing="ij"); z = R * 8. + 3.5; S = s[C]; th = -2 * np.pi * S
def warp(rr, th, z):   # one smooth, order-keeping map of the whole section: oval, waves, and a side pressed to 6 voxels a turn
    f = 1 + .12 * np.cos(2 * th + z / 300) + .03 * np.sin(7 * th + z / 90) - .28 * np.exp(-((np.cos(th - 1.1) - 1) / .12) ** 2) * (1 / (1 + np.exp(-(rr - 280) / 40)))
    return rr * f
rr = warp(R0 + SP * S, th, z); y, x = CY + rr * np.sin(th), CX + rr * np.cos(th); a = np.arctan2(y - CY, x - CX); I = np.rint(S + a / (2 * np.pi)).astype(int)
have = np.ones((NC, H), bool)   # holes, of 1 to 40 mm along the strip
for _ in range(560): c, r = rng.integers(NC), rng.integers(H); w, h = rng.integers(8, 260), rng.integers(8, 70); have[max(0, c - w // 2):c + w // 2, max(0, r - h // 2):r + h // 2] = False
off = (S * 1.).copy(); T = (C // 64) * ((H + 63) // 64) + R // 64; T[~have] = -1
u, inv = np.unique(T[have], return_inverse=True); comp = np.full((NC, H), -1); comp[have] = inv; nc = len(u)
num = np.full(nc, 10 ** 6); np.minimum.at(num, comp[have], I[have]); m = np.where(have, I - num[comp], 0)
N = np.zeros(int(have.sum()), np.dtype([("p", "3f4"), ("th", "f4"), ("comp", "i4"), ("m", "i4"), ("c", "i4"), ("r", "i4")]))
N["p"] = np.stack([z, y, x], -1)[have] + rng.normal(0, .4, (len(N), 3)); N["th"] = a[have]; N["comp"] = comp[have]; N["m"] = m[have]; N["c"] = C[have]; N["r"] = R[have]
E = {}; wrong = 0
for dc, dr in ((1, 0), (0, 1)):
    p, q = comp[:NC - dc, :H - dr], comp[dc:, dr:]; k = (p >= 0) & (q >= 0) & (p != q)
    for i, j in zip(p[k], q[k]): E[(i, j)] = E.get((i, j), 0) + 1
L = []
for (i, j), w in E.items():
    k = num[j] - num[i]
    if rng.random() < .08: L.append((i, j, k + rng.choice([-1, 1]), max(1, int(w * rng.uniform(.3, 1.6))))); wrong += 1   # a shortcut onto the next sheet, often stronger than the truth
    L.append((i, j, k, w))
L = np.array(L, "f8"); G = np.zeros(len(L), np.dtype([("a", "i4"), ("b", "i4"), ("k", "i4"), ("w", "f4")])); G["a"], G["b"], G["k"], G["w"] = L.T
with open(D + "/s.nodes", "wb") as f: np.array([len(N), nc, len(G), H], "i8").tofile(f); N.tofile(f); G.tofile(f)
with open(D + "/umb.txt", "w") as f: [f.write(f"{q} {CY} {CX}\n") for q in range(-8, NZ + 9, 8)]
def uw(*a):
    r = subprocess.run([U, *a], capture_output=True, text=True); print(r.stdout[-700:] if a[0] == "fill" else r.stdout.strip().split("\n")[-1])
    if r.returncode: sys.exit(r.stderr)
o = ["--org", "0,0,0", "--dim", f"{NZ},{NY},{NX}", "--umb", D + "/umb.txt"]
uw("pair", D + "/s", "-", D + "/g", *o, *sys.argv[4:]); uw("quick", D + "/g.g", D + "/g.n"); q = np.fromfile(D + "/g.n", "i4"); n = np.bincount(N["comp"], minlength=nc); d = q - num; d -= int(np.median(np.repeat(d, n)))
nz = n > 0; print(f"{nc} pieces, {have.mean():.3f} of the strip there, {wrong} of {len(E)} ties given a wrong one beside: wrong numbers on {int((d != 0).sum())} pieces, {n[d != 0].sum() / n.sum():.5f} of the nodes")
if "count" in sys.argv: sys.exit()
NZ = 744; o[3] = f"{NZ},{NY},{NX}"; (num if "true" in sys.argv else q - int(np.median(np.repeat(q - num, n)))).astype("i4").tofile(D + "/t.n");
if "true" in sys.argv: cc = np.bincount(N["comp"], N["c"], nc) / n; print("wrong by, along the strip:", [(int(b), int(np.median(np.repeat(d, n)[np.repeat(cc // (NC / 12) == b, n)]))) for b in range(12)])
uw("pair", D + "/s", D + "/t.n", D + "/w", *o); uw("fill", D + "/w.w.i32", D + "/f", *o, "--rise", "100")
W = np.fromfile(D + "/f.w.i32", "i4").reshape(NZ // 2, NY // 2, NX // 2)[::93] / 65536; K = np.fromfile(D + "/f.k.u8", "u1").reshape(NZ // 2, NY // 2, NX // 2)[::93]
zz, yy, xx = np.meshgrid(np.arange(0, NZ // 2, 93) * 2 + .5, np.arange(NY // 2) * 2 + .5 - CY, np.arange(NX // 2) * 2 + .5 - CX, indexing="ij"); t = np.arctan2(yy, xx); g = np.hypot(yy, xx); f = warp(1000., t, zz) / 1000   # (the true winding: the map turned round, a few steps)
v = g / f
for _ in range(25): v += .7 * (g - warp(v, t, zz)) / f
true = (v - R0) / SP; k = (true > .5) & (true < TURNS - 1.5); e = abs(W - true)[k]; r = (K[k] & 15) == 1
print(f"dense winding against the true one: within .1 turn {np.mean(e < .1):.4f} (read {np.mean(e[r] < .1):.4f}, filled {np.mean(e[~r] < .1):.4f}), .25 {np.mean(e < .25):.4f} ({np.mean(e[r] < .25):.4f}, {np.mean(e[~r] < .25):.4f}), .5 {np.mean(e < .5):.4f} ({np.mean(e[~r] < .5):.4f} of the filled)")
bad = (K & 32) > 0; print("falls outwards in these planes:", int(bad.sum()), "by true winding:", [(b, int((bad & (true // 5 == b)).sum())) for b in range(-3, 11)])
sys.exit(1 if n[d != 0].sum() > .01 * n.sum() or np.mean(e[r] < .25) < .99 else 0)   # (a piece whose wrong ties weigh more than all else cannot be told)
