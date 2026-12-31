"""uwmask.py UW DIR (uwspiral.py's, after it): two slabs of the made scroll through uw slab, with the scroll's mask and without. Inside, what lies near the strip must not change; outside there is no winding; with --hold the first shared planes are the slab before's. uw dense makes the same bytes in one go."""
import os, subprocess, sys
import numpy as np
from scipy import ndimage as nd
U, D = os.path.abspath(sys.argv[1]), sys.argv[2]; NZ, NY, NX = 1360, 1300, 1300
def uw(*a):
    r = subprocess.run([U, *a], capture_output=True, text=True)
    if r.returncode: sys.exit(r.stdout[-500:] + r.stderr)
    return r.stdout
h = np.fromfile(D + "/s.nodes", "i8", 4); P = np.fromfile(D + "/s.nodes", np.dtype([("p", "3f4"), ("q", "5i4")]), h[0], offset=32)["p"]; P = P[(P[:, 0] < NZ - 1) & (P[:, 1:] > 0).all(1) & (P[:, 1] < NY - 1) & (P[:, 2] < NX - 1)]
m = np.zeros([(n + 31) // 32 + 3 for n in (NZ, NY, NX)], bool); m[tuple((P / 32).astype(int).T)] = True; m[-3:] = m[-4]; m = nd.binary_closing(np.pad(m, 4, "edge"), iterations=3)[4:-4, 4:-4, 4:-4] | m; m = nd.binary_dilation(m, iterations=1)
open(D + "/mask32", "wb").write(np.array([32, 0, 0, 0, *m.shape, 0], "i8").tobytes() + m.astype("u1").tobytes())
R = {}
for name, extra in (("whole", []), ("masked", ["--mask", D + "/mask32"]), ("held", ["--mask", D + "/mask32", "--hold", "32"])):
    v = D + "/m-" + name; [os.remove(v + ".d/" + f) for f in (os.listdir(v + ".d") if os.path.isdir(v + ".d") else [])]; t = D + "/m-tail"; os.path.exists(t) and os.remove(t)
    for i, z in enumerate((0, 616)): out = uw("slab", D + "/s", D + "/t.n", v, "--org", f"{z},0,0", "--dim", f"744,{NY},{NX}", "--umb", D + "/umb.txt", "--rise", "10", "--tail", t, *(["--last", "1"] if i else []), *extra); print(name, "slab", i, *[l[:200] for l in out.split("\n") if "elsewhere" in l or "uw slab: box" in l], sep=" | ")
    uw("unpack", v, v, "--org", "0,0,0", "--dim", f"{NZ},{NY},{NX}"); s = (NZ // 2, NY // 2, NX // 2); R[name] = np.fromfile(v + ".w.i32", "i4").reshape(s), np.fromfile(v + ".k.u8", "u1").reshape(s); print("  bytes", sum(os.path.getsize(v + ".d/" + f) for f in os.listdir(v + ".d")))
(a, ka), (b, kb), (c, kc) = R["whole"], R["masked"], R["held"]; near = np.zeros(a.shape, bool); near[tuple(np.floor((P + .5) / 2).astype(int).T)] = True; near = nd.binary_dilation(near, iterations=2); bad = 0
I = m[np.ix_(*[np.minimum((np.arange(n) * 2 + 1) // 32, m.shape[k] - 1) for k, n in enumerate(a.shape)])]; o = kb == 5; print("outside: cells", o.mean(), "of the mask's own", (~I).mean(), "; with a winding there:", int((b[o] != -2 ** 31).sum()), "; near the strip:", int((o & near).sum())); bad += (b[o] != -2 ** 31).any() or (o & near).any() or abs(o.mean() - (~I).mean()) > .02
d = abs(b.astype("i8") - a) / 65536; r = ((ka & 31) == 1) & ((kb & 31) == 1); print("read and not eased: moved by the mask by over .001 turn:", (d[r] > .001).mean(), "; most", d[r].max()); bad += not (d[r] > .001).mean() < 1e-4
N = np.fromfile(D + "/s.nodes", np.dtype([("p", "3f4"), ("th", "f4"), ("comp", "i4"), ("m", "i4"), ("c", "i4"), ("r", "i4")]), h[0], offset=32); N = N[(N["p"][:, 0] < NZ - 1) & (N["p"][:, 1:] > 0).all(1) & (N["p"][:, 1] < NY - 1) & (N["p"][:, 2] < NX - 1)]; T = np.fromfile(D + "/t.n", "i4"); T = T[N["comp"]] + N["m"] - N["th"] / (2 * np.pi); i = tuple(np.floor((N["p"] + .5) / 2).astype(int).T)
e = [float((abs(w[i] / 65536 - T) > .25).mean()) for w in (a, b, c)]; print("strip's nodes over a quarter turn from their own winding: whole, masked, held:", *e); bad += not max(e[1:]) <= e[0] * 1.02
q = P[::max(1, len(P) // 20000)].copy(); q[:200, 1:] = 2.; q.astype("f4").tofile(D + "/m-p"); uw("at", D + "/m-held", D + "/m-p", D + "/m-o"); r = np.fromfile(D + "/m-o", np.dtype([("w", "f4"), ("k", "u1"), ("e", "3u1")])); print("at points: outside", int(np.isnan(r["w"]).sum()), "of", len(r)); bad += not np.isnan(r["w"][:200]).all() or np.isnan(r["w"][200:]).any()
open(D + "/slabs.tsv", "w").write("slab z\ns0 0\ns1 616\n"); F = lambda v: {f: open(f"{v}.d/{f}", "rb").read() for f in os.listdir(v + ".d")}   # uw dense: both slabs in one process, one after the other and side by side: the same bytes
for ah in "01":
    v = D + "/m-dense"; [os.remove(v + ".d/" + f) for f in (os.listdir(v + ".d") if os.path.isdir(v + ".d") else [])]; uw("dense", D + "/s", D + "/t.n", v, "--org", "0,0,0", "--dim", f"744,{NY},{NX}", "--all", D, "--ahead", ah, "--umb", D + "/umb.txt", "--rise", "10", "--mask", D + "/mask32", "--hold", "32")
    same = F(v) == F(D + "/m-held"); print("uw dense --ahead", ah, ": the same bytes" if same else ": OTHER BYTES"); bad += not same
print("uwmask:", "FAIL" if bad else "ok"); sys.exit(int(bad))
