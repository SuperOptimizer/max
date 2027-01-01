"""holdmask.py DIR [wide]: tools/windvol/holdmask.py on a made scroll with two slips. Cubes put anywhere, not only on its blocks, and every sheet looked at one by one: no free cube of 512 or of 1024 voxels may hold sheets of two of the places above a cut, below it and beyond its ends, and none a place of --boxes;
and enough of the scroll must stay free. The cuts are given to it as heights and as ranges of heights (wide: one of them the strip's whole height)"""
import os, subprocess, sys
import numpy as np, zstandard
D = sys.argv[1]; os.makedirs(D, exist_ok=True); rng = np.random.default_rng(6); P2 = 2 * np.pi; n = (6000, 4800, 4800); T, CM = 60, .03; H = n[0] // 32
ph = [0.]; rad = lambda p: 300 + 30 * p / P2
while ph[-1] < P2 * T: ph.append(ph[-1] + 32 / rad(ph[-1]))
ph = np.array(ph); W = len(ph); C, R = np.meshgrid(np.arange(W), np.arange(H)); L = W * CM; z = 32. * R + 10; r = rad(ph[C]); y = 2400 + 300 * np.sin(z / 1900) + r * np.sin(ph[C]); x = 2400 + 1.25 * r * np.cos(ph[C]) * (1 + .1 * np.sin(z / 700)); ok = np.ones((H, W), bool)   # a bent and squeezed one
for _ in range(80): a, b = rng.integers(0, H), rng.integers(0, W); ok[a:a + rng.integers(5, 50), b:b + rng.integers(20, 400)] = False
N = np.zeros(int(ok.sum()), np.dtype([("p", "3f4"), ("th", "f4"), ("comp", "i4"), ("m", "i4"), ("c", "i4"), ("r", "i4")])); N["p"] = np.stack([z, y, x], 2)[ok]; N["th"] = np.arctan2(np.sin(ph[C]), np.cos(ph[C]))[ok]; N["c"] = C[ok]; N["r"] = R[ok]
with open(D + "/s.nodes", "wb") as f: np.array([len(N), 1, 0, H], "i8").tofile(f); N.tofile(f)
box = (700, 2000, 300, 1100, 2300, 700); open(D + "/never.tsv", "w").write("not_for\tz0\ty0\tx0\tz1\ty1\tx1\tround_um\twhy\nwind,v3\t" + "\t".join(map(str, box)) + "\t0\ta box\nink\t0\t0\t0\t6000\t4800\t4800\t0\tanother net's\n")
S = [(.3 * L, .5 * L, [20, 24, 22], "", ["20", "24", "22"]), (.7 * L, L, [30, 30], ":out", ["33-38", "30-37"])] if len(sys.argv) < 3 else [(.3 * L, .5 * L, [20, 24, 22], "", ["22-29", "0-9999", "24-30"]), (.7 * L, L, [30, 30], ":out", ["30", "30"])]; a = [v for s in S for v in ("--slip", f"{s[0]:.1f}:{s[1]:.1f}:{','.join(s[4])}{s[3]}")]
o = subprocess.run([sys.executable, os.path.dirname(os.path.abspath(__file__)) + "/../tools/windvol/holdmask.py", D + "/s.nodes", str(CM), D + "/m.u8.zst", "--shape", ",".join(map(str, n)), "--boxes", D + "/never.tsv", "--near", "8", "--up", "2", *a], capture_output=True, text=True); print(o.stdout.strip(), o.stderr.strip()); assert o.returncode == 0
b = tuple(-(-v // 64) for v in n); M = np.frombuffer(zstandard.decompress(open(D + "/m.u8.zst", "rb").read()), "u1").reshape(b).astype(bool); c = N["c"] * CM; h = N["r"] * CM * 10; part = []
for s0, s1, mm, *_ in S: e = np.linspace(s0, s1, len(mm) + 1); d = h - 5 - np.interp(c, (e[1:] + e[:-1]) / 2, mm); part.append(np.where((c > s0) & (c < s1), np.where(d < 0, 1, 2), 3))
part = np.array(part); q = np.argsort(N["p"][:, 0], kind="stable"); N = N[q]; part = part[:, q]; zs = N["p"][:, 0]; free = held = 0
for t in range(30000):
    P = 512 if t % 3 else 1024; at = np.array([rng.integers(0, v - P) for v in n]); lo, hi = at // 64, (at + P - 1) // 64 + 1
    if M[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].any(): continue
    free += 1; assert not all(at[i] < box[i + 3] and at[i] + P > box[i] for i in range(3)), "FAILED: a free cube in a box"; i, j = np.searchsorted(zs, at[0]), np.searchsorted(zs, at[0] + P); k = ((N["p"][i:j, 1:] >= at[1:]) & (N["p"][i:j, 1:] < at[1:] + P)).all(1)
    held += k.any(); assert not k.any() or all(len(np.unique(v[i:j][k])) == 1 for v in part), f"FAILED: a free cube of {P} at {at} holds two sides of a slip"
print(f"{free} of 30000 cubes are free, {held} of them hold sheets"); assert held > 1000, "FAILED: hardly anything is free"; print("ok")
