"""uwline.py UW DIR: a made strip whose rows run aslant round a wandering centre, with holes, as an unroll.map: the line uw line finds must lie inside its innermost turn at every height, where a line 60 voxels beside misses turns.
Then the same strip with its six innermost turns lost over the upper half of the heights: there the line must lie inside the innermost turn that is left. And which way it is wound, for the strip and for its mirror picture"""
import sys, os, json, subprocess, numpy as np, zstandard
U, D = sys.argv[1:3]; os.makedirs(D, exist_ok=True); H, T, B, SC = 420, 14, 1024, 64; rng = np.random.default_rng(3)
cy = lambda z: 900 + 180 * np.sin(z / 700); cx = lambda z: 700 + .12 * z + 60 * np.cos(z / 400)
ph = [0.]; r = lambda p: 40 + 13 * p / (2 * np.pi)
while ph[-1] < 2 * np.pi * T: ph.append(ph[-1] + 8 / r(ph[-1]))
ph = np.array(ph); W = len(ph); z = 8. * np.arange(H)[:, None] + 200 - .1 * 8 * np.arange(W)[None]   # a column further out lies .8 voxel deeper
p = np.stack([z, cy(z) + r(ph) * np.sin(ph), cx(z) + r(ph) * 1.6 * np.cos(ph)], 2); ok = np.ones((H, W), bool)
for _ in range(60): a, b = rng.integers(0, H), rng.integers(0, W); ok[a:a + rng.integers(5, 60), b:b + rng.integers(2, 25)] = False
def write(name, ok):
    q = np.round((p + .5) / 2 * SC).astype("<i4"); q[~ok | (z < 1)] = 0; Z = zstandard.ZstdCompressor(3); L = []
    for b in range(0, W, B):
        d = np.diff(np.diff(q[:, b:b + B], axis=1, prepend=0), axis=0, prepend=0).astype("<i4"); L.append(Z.compress(np.ascontiguousarray(d.reshape(-1).view("u1").reshape(-1, 4).T).tobytes()))
    open(D + name, "wb").write((json.dumps(dict(h=H, w=W, scale=SC, block=B, xyz=[len(x) for x in L], maps={})).replace('": ', '":') + "\n").encode() + b"".join(L))
write("/m.map", ok); zz = np.arange(0., 4000, 50); np.savetxt(D + "/beside.txt", np.c_[zz, cy(zz) + 60, cx(zz)], "%.1f")
o = subprocess.run([U, "line", D + "/m.map", D + "/line.txt", "--old", D + "/beside.txt"], capture_output=True, text=True); print(o.stdout.strip(), o.stderr.strip()); l = np.loadtxt(D + "/line.txt")
y, x = l[:, 1] - cy(l[:, 0]), (l[:, 2] - cx(l[:, 0])) / 1.6; a = np.hypot(y, x); m = (l[:, 0] > 300) & (l[:, 0] < 8 * H - .8 * W * .5); print("from the true centre, in radii of the innermost turn: median %.2f, most %.2f of %d heights" % (np.median(a[m]) / 40, a[m].max() / 40, m.sum()))
old = float(o.stdout.split("turns missed ")[-1].split(",")[0]); assert o.returncode == 0 and (a[m] < 38).all() and old > .8, "FAILED"
top, left = 1700, 40 + 13 * 6; write("/lost.map", ok & ~((z > top) & (ph[None] < 2 * np.pi * 6))); o = subprocess.run([U, "line", D + "/lost.map", D + "/lost.txt", "--inner", "300"], capture_output=True, text=True); print(o.stdout.strip(), o.stderr.strip()); assert o.returncode == 0
l = np.loadtxt(D + "/lost.txt"); a = np.hypot(l[:, 1] - cy(l[:, 0]), (l[:, 2] - cx(l[:, 0])) / 1.6); lo = (l[:, 0] > 300) & (l[:, 0] < top - 40); hi = (l[:, 0] > top + 40) & (l[:, 0] < 8 * H - .8 * W * .5); print("core lost above %d: most %.0f of 40 below, %.0f of %d above, over %d and %d heights" % (top, a[lo].max(), a[hi].max(), left, lo.sum(), hi.sum()))
assert (a[lo] < 38).all() and (a[hi] < left - 2).all() and hi.sum() > 60, "FAILED: core lost"; assert "is wound +1:" in o.stdout, "FAILED: wound which way"
p[..., 2] = 2400 - p[..., 2]; write("/turned.map", ok); o = subprocess.run([U, "line", D + "/turned.map", D + "/turned.txt"], capture_output=True, text=True); assert "is wound -1:" in o.stdout, "FAILED: the mirrored strip is not wound the other way"; print("ok")
