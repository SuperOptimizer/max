# tests/uwlay.py [UW]: uw lay on two made shapes whose flat form is known. A sheet rolled into an oval spiral, the roll leaning by 12 degrees, cut into turns by rows that are heights of the scan, with holes and a slit: laid flat it must have its true lengths back, everywhere at once
# The second is long and low and finely pleated: coarse cells do not see the pleats and come out too short, and the finer ones have to lengthen the strip as a whole (until 31 December 2026 they did not)
import sys, os, json, math, shutil, struct, subprocess, tempfile; import numpy as np
uw = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else ("out/uw.exe" if os.name == "nt" else "out/uw")); st = 8.; lean = math.radians(12)
def tiff(p, a):   # float32, one strip
    h, w = a.shape; d = a.astype("<f4").tobytes(); e = [(256, 4, 1, w), (257, 4, 1, h), (258, 3, 1, 32), (259, 3, 1, 1), (262, 3, 1, 1), (273, 4, 1, 8), (277, 3, 1, 1), (278, 4, 1, h), (279, 4, 1, len(d)), (339, 3, 1, 3)]
    open(p, "wb").write(struct.pack("<2sHI", b"II", 42, 8 + len(d)) + d + struct.pack("<H", len(e)) + b"".join(struct.pack("<HHII", *x) for x in e) + b"\0\0\0\0")
def case(turns, R, pleat, holes, near):
    # the roll's own frame: a point t along the spiral at height s of the roll, s along the leaning axis; true flat place: (length along the spiral, s)
    T = tempfile.mkdtemp(); t = np.linspace(0, turns * 2 * np.pi, 80000 * turns + 1); r = 300 + 22 * t / (2 * np.pi); r = r + pleat * np.sin(t * r / 25); X, Y = r * np.cos(t), .7 * r * np.sin(t); L = np.r_[0, np.cumsum(np.hypot(np.diff(X), np.diff(Y)))]
    # axis (cos, 0, sin) in (z, y, x): z = s cos - X sin, x = s sin + X cos. A row is a height z: s = (z + X sin) / cos
    z = 200 + st * np.arange(R)[:, None]; rng = np.random.default_rng(1); first = [0]; true = []
    for k in range(turns):
        a, b = np.interp([2 * np.pi * k, 2 * np.pi * (k + 1)], t, L); l = np.linspace(a, b, int((b - a) / 8) + 1); x0, y0 = np.interp(l, L, X)[None], np.interp(l, L, Y)[None]; s = (z + x0 * math.sin(lean)) / math.cos(lean); P = np.stack(np.broadcast_arrays(z, y0 + 0 * s, s * math.sin(lean) + x0 * math.cos(lean))).astype("f8"); ok = np.ones(s.shape, bool)
        for _ in range(holes): a, b = rng.integers(20, R - 60), rng.integers(10, s.shape[1] - 50); ok[a:a + 30, b:b + 25] = False
        if holes: ok[:100, s.shape[1] // 2] = False
        d = f"{T}/in/w{k+1:03d}"; os.makedirs(d); [tiff(f"{d}/{n}.tif", np.where(ok, v, -1)) for n, v in zip("zyx", P)]; n = s.shape[1] - (k < turns - 1); first.append(first[-1] + n); true.append(np.stack([np.broadcast_to(l[None], s.shape), s])[:, :, :n])
    subprocess.run([uw, "lay", T + "/in", T + "/o", "--step", "8"], check=True, stdout=subprocess.DEVNULL); J = json.load(open(T + "/o/lay.json")); m = np.load(T + "/o/map.npy"); true = np.concatenate(true, 2); C = true.shape[2]
    assert J["first"] == first, (J["first"], first); g = np.isfinite(m[0]) & (m[0] >= 1) & (m[0] <= C - 2) & (m[1] >= 1) & (m[1] <= R - 2); i, j = np.nonzero(g); c, q = m[0][g], m[1][g]; a, b = c.astype(int), q.astype(int); fx, fy = c - a, q - b
    t2 = (true[:, b, a] * (1 - fx) + true[:, b, a + 1] * fx) * (1 - fy) + (true[:, b + 1, a] * (1 - fx) + true[:, b + 1, a + 1] * fx) * fy; p = np.stack([J["u0"] + j * J["step"], J["v0"] + i * J["step"]]); A = p - p.mean(1, keepdims=True); B = t2 - t2.mean(1, keepdims=True); U, _, V = np.linalg.svd(A @ B.T); K = V.T @ np.diag([1, np.linalg.det(V.T @ U.T)]) @ U.T; e = np.hypot(*(K @ A - B)); W = np.ptp(t2[0])
    print("%d turns, %d rows: %d flat points, strip %.0f voxels long: off their true place by %.2f voxels in the middle, 95 in 100 within %.2f, at most %.2f; length %.4f of the true one; s1/s2 %s, before %s; folded %g" % (turns, R, len(e), W, *np.percentile(e, (50, 95, 100)), np.ptp(A[0]) / W, J["laid"]["s1_s2"], J["before"]["s1_s2"], J["laid"]["folded"]))
    assert np.percentile(e, 95) < near * W and J["laid"]["s1_s2"][1] < 1.03 and J["laid"]["folded"] < 1e-4 and J["before"]["s1_s2"][1] > 1.1; shutil.rmtree(T)
case(5, 400, 0, 4, .002); case(20, 400, 2.5, 0, .0015); print("uw lay: ok")
