"""uwslip.py UW DIR: a made strip that has run from a sheet to the next one across a crack, as an unroll.map: between two places along the strip everything above the crack lies one turn further out (or in) than what is below it, and the strip's own ties across the crack know nothing of it.
Without --slip the numbers must be a turn off there; with the places told (in stretches, each with some rows to either side) every node must get its true number, but for some at the bridges over the crack, and the cut must keep to it where it is open"""
import json, os, subprocess, sys
import numpy as np, zstandard
U, D = sys.argv[1:3]; os.makedirs(D, exist_ok=True); H, T, B, SC = 300, 12, 1024, 64; rng = np.random.default_rng(4); P2 = 2 * np.pi; CY, CX = 700., 760.
ph = [0.]; rad = lambda p: 60 + 13 * p / P2
while ph[-1] < P2 * (T + 1): ph.append(ph[-1] + 8 / rad(ph[-1]))
ph = np.array(ph); W = int(np.searchsorted(ph, P2 * T)); ph = ph[:W]; C, R = np.meshgrid(np.arange(W), np.arange(H)); crack = (140 + 12 * np.sin(np.arange(W) / 90)).astype(int)
def run(*a): r = subprocess.run([U, *a], capture_output=True, text=True); assert r.returncode == 0, r.stdout + r.stderr; return r.stdout
def numbers(name, truth, *more):   # the strip's nodes, their pieces and the ties between them: what numbers does the least sum give?
    o = run("strip", D + "/m.map", D + "/umb.txt", "-", D + "/" + name, "--org", "0,0,0", "--dim", "2432,1472,1536", "--sense", "1", *more); f = D + f"/{name}.nodes"; n, nc, m, h = np.fromfile(f, "i8", 4); N = np.fromfile(f, np.dtype([("p", "3f4"), ("th", "f4"), ("comp", "i4"), ("m", "i4"), ("c", "i4"), ("r", "i4")]), n, offset=32); E = np.fromfile(f, "V16", m, offset=32 + 32 * n)
    with open(D + "/g.g", "wb") as q: q.write(b"uwv1 %d %d\n" % (nc, m)); np.zeros(nc, "i4").tofile(q); E.tofile(q)
    run("quick", D + "/g.g", D + "/g.n"); d = np.fromfile(D + "/g.n", "i4")[N["comp"]] + N["m"] - truth[N["r"], N["c"]]; d -= np.bincount(d - d.min()).argmax() + d.min(); return o, np.mean(d != 0), d, N
np.savetxt(D + "/umb.txt", [[z, CY, CX] for z in range(-8, 2500, 8)], "%.1f")
for k, a, b in ((1, W // 4, 3 * W // 4), (-1, W // 3, W)):   # a slip inside the strip; one that runs to its outer end, the other way
    off = k * ((C >= a) & (C < b) & (R < crack)); th = ph[C]; r = rad(th + P2 * off); p = np.stack([8. * R + 20, CY + r * np.sin(th), CX + r * np.cos(th)], 2); ok = np.ones((H, W), bool)
    for _ in range(25): y, x = rng.integers(0, H), rng.integers(0, W); ok[y:y + rng.integers(5, 40), x:x + rng.integers(2, 25)] = False
    ok[(np.abs(R - crack) < 3) & (C % 400 > 60)] = False   # the crack: open most of the way, and bridged every 400 columns
    for e in (a, b): ok[(R < crack) & (np.abs(C - e) < 3)] = False   # its ends: a tear upwards
    q = np.round((p + .5) / 2 * SC).astype("<i4"); q[~ok] = 0; Z = zstandard.ZstdCompressor(3); L = []
    for c in range(0, W, B): d = np.diff(np.diff(q[:, c:c + B], axis=1, prepend=0), axis=0, prepend=0).astype("<i4"); L.append(Z.compress(np.ascontiguousarray(d.reshape(-1).view("u1").reshape(-1, 4).T).tobytes()))
    M = [Z.compress(x.astype("u1").tobytes()) for x in (3 * ok, 0 * ok)]; open(D + "/m.map", "wb").write((json.dumps(dict(h=H, w=W, scale=SC, block=B, xyz=[len(x) for x in L], maps=dict(g=len(M[0]), two=len(M[1])))).replace('": ', '":') + "\n").encode() + b"".join(L + M))
    y = p[..., 1] - CY; x = p[..., 2] - CX; truth = np.rint((th + P2 * off - np.arctan2(y, x)) / P2).astype(int); _, was, _, _ = numbers("plain", truth)
    with open(D + "/slip.tsv", "w") as f: f.write("slip\tc0\tc1\tr0\tr1\tk\tw\n"); [f.write(f"1\t{c}\t{min(c + 200, b)}\t{crack[min(c + 100, W - 1)] - 20}\t{crack[min(c + 100, W - 1)] + 20}\t{k}\t50\n") for c in range(a, b, 200)]
    o, now, d, N = numbers("slip", truth, "--slip", D + "/slip.tsv", "--slipped", D + "/cut.tsv"); cut = np.loadtxt(D + "/cut.tsv", skiprows=1); cut = cut[(cut[:, 1] % 400 > 64) & (cut[:, 1] % 400 < 395)].astype(int); far = max(int(ok[min(r, crack[c]):max(r, crack[c]), c].sum()) for _, c, r, *_ in cut)   # in rows that are followed: in a hole or a tear the cut may lie anywhere
    print(f"{k:+d} turn above the crack, columns {a} to {b} of {W}: wrong numbers on {was:.3f} of the strip as it is, {now:.5f} with --slip; between the cut and the crack at most {far} followed rows where that is open\n  {o.splitlines()[0]}")
    assert was > .1 and now < .005 and far <= 4, "FAILED"; w = N[d != 0]; assert (np.abs(w["r"] - crack[w["c"]]) < 24).all() and ((w["c"] % 400 < 66) | (w["c"] % 400 > 394)).all(), "FAILED: wrong numbers away from the bridges"   # on a bridge nothing tells the cut its row
print("ok")
