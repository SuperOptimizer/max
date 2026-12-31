"""uwgiven.py UW DIR [SENSE -1]: patches known to be good (uw given) in the solve of a made scroll whose turn numbers are known, with holes, wrong ties and one ring where every tie of the strip counts a turn too many over a gap in the strip, so that without the patches all that lies outside it gets a wrong number.
Patches with an absolute number, with numbers relative to one another, with none, over more than a turn, off the sheet, and where there is no strip: every one must come out where it was given and with its number, through uw given, pair, quick, loop, dense and cut; patches that contradict each other must stop the run, or, with --aside, be set aside (one that leads from sheet to sheet) or lose the places where they touch another; those lie in zip files and on another grid."""
import os, subprocess, sys, zipfile
import numpy as np
U, D = os.path.abspath(sys.argv[1]), sys.argv[2]; os.makedirs(D, exist_ok=True); SN = int(sys.argv[3]) if len(sys.argv) > 3 else -1; rng = np.random.default_rng(3); ok = True
NZ, NY, NX = 744, 896, 896; CY, CX, R0, SP, TURNS = 452., 446., 60., 13., 22; P2 = 2 * np.pi; ZERO = 7   # (ZERO: what the numbers given as absolute are ahead of the model's)
s = [0.]
while s[-1] < TURNS: s.append(s[-1] + 8 / (P2 * (R0 + SP * s[-1])))
s = np.array(s); NC, H = len(s), NZ // 8
def warp(rr, th, z): return rr * (1 + .1 * np.cos(2 * th + z / 300) + .02 * np.sin(5 * th + z / 90))   # one smooth, order-keeping map of the whole section
def at(S, z, off=0.): th = SN * P2 * S; rr = warp(R0 + SP * S + off, th, z); return np.stack([z + 0 * rr, CY + rr * np.sin(th), CX + rr * np.cos(th)], -1)
def ang(p): return np.arctan2(p[..., 1] - CY, p[..., 2] - CX)
def turn(S, p): return np.rint(S - SN * ang(p) / P2).astype(int)   # its number: W = number + sense angle / 2 pi
C, R = np.meshgrid(np.arange(NC), np.arange(H), indexing="ij"); z = R * 8. + 3.5; S = s[C]; X = at(S, z); I = turn(S, X)
have = np.ones((NC, H), bool)
for _ in range(60): c, r = rng.integers(NC), rng.integers(H); w, h = rng.integers(8, 120), rng.integers(8, 50); have[max(0, c - w // 2):c + w // 2, max(0, r - h // 2):r + h // 2] = False
have[(S > 16.2) & (S < 16.7) & (R > 20) & (R < 70)] = False   # a hole that a patch fills
have[(S > 9) & (S < 12)] = False; RING = 10.5; T = (C // 48) * ((H + 47) // 48) + R // 48 + 100000 * (S > RING); T[~have] = -1; u, inv = np.unique(T[have], return_inverse=True); comp = np.full((NC, H), -1); comp[have] = inv; nc = len(u)
num = np.full(nc, 10 ** 6); np.minimum.at(num, comp[have], I[have]); m = np.where(have, I - num[comp], 0)
N = np.zeros(int(have.sum()), np.dtype([("p", "3f4"), ("th", "f4"), ("comp", "i4"), ("m", "i4"), ("c", "i4"), ("r", "i4")]))
N["p"] = X[have] + rng.normal(0, .3, (len(N), 3)); N["th"] = ang(X)[have]; N["comp"] = comp[have]; N["m"] = m[have]; N["c"] = C[have]; N["r"] = R[have]; NS = S[have]
E = {}; L = []
for dc, dr in ((1, 0), (0, 1)):
    p, q = comp[:NC - dc, :H - dr], comp[dc:, dr:]; k = (p >= 0) & (q >= 0) & (p != q)
    for i, j in zip(p[k], q[k]): E[(i, j)] = E.get((i, j), 0) + 1
for r in range(0, H, 48):   # over the gap: each piece at its inner edge tied to the one at its outer edge
    a, b = comp[:, r][(S[:, r] <= 9) & have[:, r]], comp[:, r][(S[:, r] >= 12) & have[:, r]]; E[(a[-1], b[0])] = 40
out = np.array([NS[N["comp"] == c].mean() > RING for c in range(nc)])
for (i, j), w in E.items():
    k = num[j] - num[i] + (1 if out[j] and not out[i] else 0)
    if rng.random() < .05: L.append((i, j, k + rng.choice([-1, 1]), max(1, int(w * rng.uniform(.3, 1.2)))))
    L.append((i, j, k, w))   # the ring: every tie over it a turn too many
L = np.array(L, "f8"); G = np.zeros(len(L), np.dtype([("a", "i4"), ("b", "i4"), ("k", "i4"), ("w", "f4")])); G["a"], G["b"], G["k"], G["w"] = L.T
with open(D + "/s.nodes", "wb") as f: np.array([len(N), nc, len(G), H], "i8").tofile(f); N.tofile(f); G.tofile(f)
with open(D + "/umb.txt", "w") as f: [f.write(f"{q} {CY} {CX}\n") for q in range(-8, NZ + 9, 8)]
def tif(p, a):
    a = np.ascontiguousarray(a, "<f4"); h, w = a.shape; b = a.tobytes(); e = [(256, 4, w), (257, 4, h), (258, 3, 32), (259, 3, 1), (262, 3, 1), (273, 4, 8), (277, 3, 1), (278, 4, h), (279, 4, len(b)), (339, 3, 3)]
    with open(p, "wb") as f: f.write(b"II*\0" + np.uint32(8 + len(b)).tobytes() + b + np.uint16(len(e)).tobytes() + b"".join(np.array([t, y], "<u2").tobytes() + np.array([1, v], "<u4").tobytes() for t, y, v in e) + b"\0\0\0\0")
def rtif(p, t): b = open(p, "rb").read(); w, h = np.frombuffer(b, "<u4", 2, int.from_bytes(b[4:8], "little") + 2 + 8)[0], None; d = {int(np.frombuffer(b, "<u2", 1, o)[0]): int(np.frombuffer(b, "<u4", 1, o + 8)[0]) for o in [int.from_bytes(b[4:8], "little") + 2 + 12 * i for i in range(int(np.frombuffer(b, "<u2", 1, int.from_bytes(b[4:8], "little"))[0]))]}; return np.frombuffer(b, t, d[256] * d[257], d[273]).reshape(d[257], d[256])
def patch(d, name, S0, S1, z0, z1, off=0., step=5., tilt=0., back=False, gap=None, bump=None, put=None):
    n = max(3, int(P2 * (R0 + SP * (S0 + S1) / 2) * (S1 - S0) / step)); q = np.linspace(S0, S1, n); zz = np.arange(z0, z1, step); a, b = np.meshgrid(q, zz); X = at(a, b, off + tilt * (a - S0) / (S1 - S0)); T = turn(a, at(a, b)); X, T = (X[:, ::-1], T[:, ::-1]) if back else (X, T);   # (back: the grid runs the other way round the scroll)
    if bump: X = at(a, b, off + tilt * (a - S0) / (S1 - S0) + bump[2] * np.exp(-((a - bump[0]) / .012) ** 2 - ((b - bump[1]) / 14) ** 2))   # (pressed on the sheet beside it)
    if put is not None: X = X @ put[:, :3].T + put[:, 3]   # (on another grid)
    os.makedirs(f"{d}/{name}", exist_ok=True)
    if gap: X[:, (q > gap[0]) & (q < gap[1])] = -1   # (in two pieces)
    for i, c in enumerate("zyx"): tif(f"{d}/{name}/{c}.tif", X[..., i])
    open(f"{d}/{name}/meta.json", "w").write('{"format": "tifxyz", "type": "seg", "scale": [%g, %g]}' % (1 / step, 1 / step)); return X, T
def uw(*a, fail=False):
    global ok; r = subprocess.run([U, *a], capture_output=True, text=True, encoding="utf-8", errors="replace"); t = r.stdout + r.stderr; open(f"{D}/{a[0]}.txt", "a").write(" ".join(a) + "\n" + t)
    if (r.returncode != 0) != fail: print(t[-3000:]); sys.exit(f"uw {a[0]}: rc {r.returncode}, " + ("a contradiction went through" if fail else "failed"))
    return t
for f in ("given", "pair", "quick", "loop", "dense", "cut"): open(f"{D}/{f}.txt", "w").close()
O = ["--org", "0,0,0", "--dim", f"{NZ},{NY},{NX}"]; B = ["--umb", D + "/umb.txt", "--sense", str(SN)]
def true(a): return NS[None] if a is None else a
def check(name, nums, zero=0):   # share of the strip with its true number, inside and outside the ring
    d = nums[N["comp"]] + N["m"] - (I[have] + zero); d = d - (0 if zero else int(np.median(d[NS < RING]))); i = NS < RING; print(f"{name}: wrong numbers on {np.mean(d[i] != 0):.4f} of the strip inside the ring, {np.mean(d[~i] != 0):.4f} outside"); return np.mean(d[i] != 0), np.mean(d[~i] != 0)
# without patches: the ring wins
uw("pair", D + "/s", "-", D + "/g0", *O, *B); uw("quick", D + "/g0.g", D + "/g0.n"); a0 = check("without patches", np.fromfile(D + "/g0.n", "i4"))
# the good patches
G1 = D + "/good"; os.makedirs(G1, exist_ok=True); M = {}; M["inner"] = patch(G1, "inner", 4.1, 4.5, 100, 400); M["long"] = patch(G1, "long", 12.1, 13.6, 300, 420, back=True); M["low"] = patch(G1, "low", 8.05, 8.3, 450, 640, back=True); M["high"] = patch(G1, "high", 14.05, 14.3, 450, 640)
M["split"] = patch(G1, "split", 19.1, 19.8, 500, 640, gap=(19.35, 19.5)); M["loose"] = patch(G1, "loose", 18.2, 18.6, 80, 300); M["off"] = patch(G1, "off", 7.2, 7.5, 80, 260, off=3.); M["hole"] = patch(G1, "hole", 16.3, 16.6, 200, 500)
t = "# name  number\nsplit abs %d\ninner abs %d\nlong abs %d\nlow rel a 0\nhigh rel a %d\nloose\noff\nhole\n" % (M["split"][1][0, 0] + ZERO, M["inner"][1][0, 0] + ZERO, M["long"][1][0, 0] + ZERO, M["high"][1][0, 0] - M["low"][1][0, 0]); open(D + "/good.txt", "w").write(t)
print(uw("given", D + "/s", G1, D + "/good.txt", D + "/p", *B).strip()[-900:])
uw("pair", D + "/p", "-", D + "/g", *O, *B); print(uw("quick", D + "/g.g", D + "/g.n", "--given", D + "/p").strip().split("\n")[-1]); q = np.fromfile(D + "/g.n", "i4"); a1 = check("with patches", q[:nc], ZERO); ok &= a0[1] > .9 and max(a1) < .02
uw("loop", D + "/p", D + "/g.n", D + "/g.g", D + "/l", *O, *B, "--rounds", "3"); q = np.fromfile(D + "/l.n", "i4"); a2 = check("with patches, after uw loop", q[:nc], ZERO); ok &= max(a2) < .02
open(D + "/slabs.tsv", "w").write("slab z\ns0 0\n"); [os.remove(D + "/v.wv.d/" + f) for f in (os.listdir(D + "/v.wv.d") if os.path.isdir(D + "/v.wv.d") else [])]; os.path.exists(D + "/tail") and os.remove(D + "/tail")   # two slabs that share planes, with patches across the seam
print(uw("dense", D + "/p", D + "/l.n", D + "/v.wv", *O, *B, "--all", D, "--coarse", D + "/l.f32", "--rise", "10", "--parts", "2", "--tail", D + "/tail").strip()[-900:])
print(uw("cut", D + "/v.wv", D + "/umb.txt", D + "/turns", "--sense", str(SN), "--given", D + "/p", D + "/l.n").strip()[-2600:])
for l in open(D + "/turns/given.tsv").read().strip().split("\n")[1:]:
    c = l.split("\t"); w = M[c[0]][1][0, 0 if c[1] == "1" else -1] + ZERO; good = int(c[3]) == w and float(c[10]) < .15 and float(c[12]) < .6 and c[15] == c[16] == "0"; ok &= good; print(f"{c[0]:6} {c[1]}/{c[2]} number {c[3]} (true {w}), from {c[4]}: {c[10]} voxels off in the volume, {c[12]} on the surfaces{'' if good else '   WRONG'}")
# patches alone, without a strip: given ground and what lies evenly between (split has no number here, and nothing to tell it by)
ALL = open(D + "/all.txt", "w"); [ALL.write(f"{k} abs {v[1][0, 0] + ZERO}\n") for k, v in M.items() if k != "split"]; ALL.close(); E1 = D + "/q"; uw("given", "-", G1, D + "/all.txt", E1, *B); uw("pair", E1, "-", D + "/qg", *O, *B); uw("quick", D + "/qg.g", D + "/qg.n", "--given", E1)
uw("loop", E1, D + "/qg.n", D + "/qg.g", D + "/ql", *O, *B, "--rounds", "2"); uw("slab", E1, D + "/ql.n", D + "/qv.wv", *O, *B, "--coarse", D + "/ql.f32", "--rise", "10", "--last", "1"); uw("cut", D + "/qv.wv", D + "/umb.txt", D + "/qturns", "--sense", str(SN), "--given", E1, D + "/ql.n")
c = [l.split("\t") for l in open(D + "/qturns/given.tsv").read().strip().split("\n")[1:]]; top = max(float(l[10]) for l in c); good = all(l[0] == "split" or int(l[3]) == M[l[0]][1][0, 0] + ZERO for l in c) and top < .15; ok &= good; print(f"patches alone: {len(c)} parts, {top} voxels off in the volume at the most{'' if good else '   WRONG'}")
# many patches as a program makes them, in zip files, on another grid (stretched along z, shifted): what contradicts goes aside, and the run goes on
G2 = D + "/many"; os.makedirs(G2, exist_ok=True); [os.remove(f"{G2}/{f}") for f in os.listdir(G2) if f.endswith(".zip")]; A = np.array([[1.004, 2e-4, 0, -30], [0, 1, 1e-4, .4], [0, 0, .999, 1.5]]); V = np.linalg.inv(A[:, :3]); put = np.c_[V, -V @ A[:, 3]]; np.savetxt(D + "/map.txt", A)
B2 = D + "/loose"; Q = {k: patch(B2, k, *a, put=put, **b) for k, a, b in (("near", (7.9, 8.6, 480, 660), {}), ("ramp", (8.05, 8.45, 500, 620), dict(tilt=13.)), ("beside", (8.9, 9.6, 480, 660), {}), ("under", (13.9, 14.5, 100, 400), {}), ("press", (14.95, 15.4, 120, 380), dict(bump=(15.2, 250, -12.5))), ("alone", (18.2, 18.6, 80, 300), {}))}
for i, (f, k) in enumerate((("a.zip", ("near", "ramp", "press")), ("b.zip", ("beside", "under", "alone")))):
    with zipfile.ZipFile(f"{G2}/{f}", "w", zipfile.ZIP_DEFLATED if i else zipfile.ZIP_STORED) as o: [o.write(f"{B2}/{n}/{c}", f"some/{n}/{c}") for n in k for c in ("x.tif", "y.tif", "z.tif", "meta.json")]
t = uw("given", D + "/s", G2, "-", D + "/m", *B, "--map", D + "/map.txt", "--aside", "1"); print(t.strip()[-700:]); W = {l.split("\t")[0]: l.rstrip("\n").split("\t") for l in open(D + "/m.aside").read().strip().split("\n")[1:]}
uw("pair", D + "/m", "-", D + "/mg", *O, *B); uw("quick", D + "/mg.g", D + "/mg.n", "--given", D + "/m"); q = np.fromfile(D + "/mg.n", "i4"); T = {l[1]: l for l in (l.split("\t") for l in open(D + "/m.given").read().strip().split("\n")[1:])}; a3 = check("many patches", q[:nc]); i = NS < RING; base = int(np.median((q[:nc][N["comp"]] + N["m"] - I[have])[i])); out_ = int(np.median((q[:nc][N["comp"]] + N["m"] - I[have])[~i]))
g = set(W) == {"ramp", "press"} and W["ramp"][4] == "1.0000" and 0 < float(W["press"][4]) < .05 and set(T) == {"near", "beside", "under", "press", "alone"}
for k, l in T.items(): x = np.array([float(v) for v in l[9:12]]); r = np.hypot(x[1] - CY, x[2] - CX); w = Q[k][1]; have_ = q[int(l[7])]; s_ = np.linspace(0, TURNS, 200001); s_ = s_[np.linalg.norm(at(s_, x[0]) - x, axis=-1).argmin()]; e = have_ - turn(s_, x[None])[0] - (base if s_ < RING else out_); g &= e == 0; print(f"{k:6} number {have_}, {e} turns off")
ok &= bool(g) and a3[0] < .02; print("many patches:", "the ramp is set aside, the pressed one stands without its bump, all others stand" if g else f"WRONG: {W}")
# contradictions, each by itself
def bad(name, table, want, **k): global ok; t = uw("given", D + "/s", f"{D}/{name}", table, D + "/bad", *B, fail=True); hit = "CONTRADICTION" in t and want in t; ok &= hit; print(f"{name}: {'stopped' if hit else 'NOT SEEN'}: " + ([l for l in t.split(chr(10)) if 'CONTRADICTION' in l] + [t[-300:]])[0])
def table(name, t): p = f"{D}/{name}.txt"; open(p, "w").write(t); return p
d = D + "/twice"; x = patch(d, "a", 5.1, 5.4, 100, 300)[1][0, 0]; patch(d, "b", 5.2, 5.6, 200, 400); bad("twice", table("twice", f"a abs {x}\nb abs {x + 1}\n"), "two numbers at one place")
d = D + "/cross"; patch(d, "a", 6.1, 6.4, 100, 300, off=-5); patch(d, "b", 6.1, 6.4, 100, 300, off=-9, tilt=8.); bad("cross", table("cross", f"a abs {x}\nb abs {x + 1}\n"), "")
d = D + "/cross2"; patch(d, "a", 6.1, 6.4, 100, 300, off=-2); patch(d, "b", 6.1, 6.4, 100, 300, off=-9, tilt=16.); bad("cross2", "-", "")
d = D + "/ring"; q = np.arange(0, 1.1, .01); a, b = np.meshgrid(q, np.arange(100, 200, 5.)); th = SN * P2 * a; os.makedirs(d + "/a", exist_ok=True); [tif(f"{d}/a/{c}.tif", v) for c, v in zip("zyx", (b, CY + 150 * np.sin(th), CX + 150 * np.cos(th)))]; open(d + "/a/meta.json", "w").write("{}"); bad("ring", "-", "itself")
d = D + "/tight"; patch(d, "a", 5.1, 5.4, 100, 300); patch(d, "b", 6.1, 6.4, 100, 300); bad("tight", table("tight", f"a abs {x}\nb abs {x + 9}\n"), "no room")
d = D + "/order"; patch(d, "a", 5.1, 5.4, 100, 300); patch(d, "b", 6.1, 6.4, 100, 300); bad("order", table("order", f"a abs {x + 1}\nb abs {x}\n"), "")
print("all as given" if ok else "NOT all as given"); sys.exit(0 if ok else 1)
