"""uwmask.py UW DIR (uwspiral.py's, after it): two slabs of the made scroll through uw slab, with the scroll's mask and without. Inside, what lies near the strip must not change; outside there is no winding; with --hold the first shared planes are the slab before's. uw dense makes the same bytes in one go. Slabs in parts, the marks beyond the strip and the film round the scroll."""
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
def vol(v, s=(NZ // 2, NY // 2, NX // 2)): return np.memmap(v + ".w.i32", "i4", "r", shape=s), np.memmap(v + ".k.u8", "u1", "r", shape=s)   # (from the files, plane by plane: whole in memory this test once took 13 GB)
def moved(u, ku, w, kw, by, own=None):   # of the cells read and not eased in both: the share that lies over so many turns apart, in the planes own says; the most
    n = m = 0; top = 0.
    for z in range(len(u)) if own is None else np.flatnonzero(own):
        r = ((ku[z] & 31) == 1) & ((kw[z] & 31) == 1); d = abs(u[z][r].astype("i8") - w[z][r]) / 65536; n += len(d); m += int((d > by).sum()); top = max(top, float(d.max()) if len(d) else 0.)
    return m / max(1, n), top
R = {}
for name, extra in (("whole", []), ("masked", ["--mask", D + "/mask32"]), ("held", ["--mask", D + "/mask32", "--hold", "32"])):
    v = D + "/m-" + name; [os.remove(v + ".d/" + f) for f in (os.listdir(v + ".d") if os.path.isdir(v + ".d") else [])]; t = D + "/m-tail"; os.path.exists(t) and os.remove(t)
    for i, z in enumerate((0, 616)): out = uw("slab", D + "/s", D + "/t.n", v, "--org", f"{z},0,0", "--dim", f"744,{NY},{NX}", "--umb", D + "/umb.txt", "--rise", "10", "--tail", t, *(["--last", "1"] if i else []), *extra); print(name, "slab", i, *[l[:200] for l in out.split("\n") if "elsewhere" in l or "uw slab: box" in l], sep=" | ")
    uw("unpack", v, v, "--org", "0,0,0", "--dim", f"{NZ},{NY},{NX}"); s = (NZ // 2, NY // 2, NX // 2); R[name] = vol(v); print("  bytes", sum(os.path.getsize(v + ".d/" + f) for f in os.listdir(v + ".d")))
(a, ka), (b, kb), (c, kc) = R["whole"], R["masked"], R["held"]; near = np.zeros(a.shape, bool); near[tuple(np.floor((P + .5) / 2).astype(int).T)] = True; near = nd.binary_dilation(near, iterations=2); bad = 0
I = m[np.ix_(*[np.minimum((np.arange(n) * 2 + 1) // 32, m.shape[k] - 1) for k, n in enumerate(a.shape)])]; o = kb == 5; print("outside: cells", o.mean(), "of the mask's own", (~I).mean(), "; with a winding there:", int((b[o] != -2 ** 31).sum()), "; near the strip:", int((o & near).sum())); bad += (b[o] != -2 ** 31).any() or (o & near).any() or abs(o.mean() - (~I).mean()) > .02
e = moved(a, ka, b, kb, .001); print("read and not eased: moved by the mask by over .001 turn:", e[0], "; most", e[1]); bad += not e[0] < 1e-4
N = np.fromfile(D + "/s.nodes", np.dtype([("p", "3f4"), ("th", "f4"), ("comp", "i4"), ("m", "i4"), ("c", "i4"), ("r", "i4")]), h[0], offset=32); N = N[(N["p"][:, 0] < NZ - 1) & (N["p"][:, 1:] > 0).all(1) & (N["p"][:, 1] < NY - 1) & (N["p"][:, 2] < NX - 1)]; T = np.fromfile(D + "/t.n", "i4"); T = T[N["comp"]] + N["m"] - N["th"] / (2 * np.pi); i = tuple(np.floor((N["p"] + .5) / 2).astype(int).T)
e = [float((abs(w[i] / 65536 - T) > .25).mean()) for w in (a, b, c)]; print("strip's nodes over a quarter turn from their own winding: whole, masked, held:", *e); bad += not max(e[1:]) <= e[0] * 1.02
q = P[::max(1, len(P) // 20000)].copy(); q[:200, 1:] = 2.; q.astype("f4").tofile(D + "/m-p"); uw("at", D + "/m-held", D + "/m-p", D + "/m-o"); r = np.fromfile(D + "/m-o", np.dtype([("w", "f4"), ("k", "u1"), ("e", "3u1")])); print("at points: outside", int(np.isnan(r["w"]).sum()), "of", len(r)); bad += not np.isnan(r["w"][:200]).all() or np.isnan(r["w"][200:]).any()
open(D + "/slabs.tsv", "w").write("slab z\ns0 0\ns1 616\n"); F = lambda v: {f: open(f"{v}.d/{f}", "rb").read() for f in os.listdir(v + ".d")}   # uw dense: both slabs in one process, one after the other and side by side: the same bytes
for ah in "01":
    v = D + "/m-dense"; [os.remove(v + ".d/" + f) for f in (os.listdir(v + ".d") if os.path.isdir(v + ".d") else [])]; uw("dense", D + "/s", D + "/t.n", v, "--org", "0,0,0", "--dim", f"744,{NY},{NX}", "--all", D, "--ahead", ah, "--umb", D + "/umb.txt", "--rise", "10", "--mask", D + "/mask32", "--hold", "32")
    same = F(v) == F(D + "/m-held"); print("uw dense --ahead", ah, ": the same bytes" if same else ": OTHER BYTES"); bad += not same
# the marks: +128 beyond the outermost read cell of its direction (720 a plane, the middle of five neighbours), +8 besides on papyrus; uw beyond sets the same ones in a volume that is there
import zstandard; s = (NZ // 2, NY // 2, NX // 2); L = np.loadtxt(D + "/umb.txt"); pap = np.random.default_rng(3).random((s[0], s[1] + 9, s[2] - 5), dtype="f4") < .3; open(D + "/slabs.tsv", "w").write("".join(f"{q}\t{v}\n" for q, v in (("folder", "z\ty\tx\tnz\tny\tnx"), *((f"slab{i}", f"{616 * i}\t-10\t4\t744\t{2 * pap.shape[1]}\t{2 * pap.shape[2]}") for i in (0, 1)))))
for i in (0, 1): os.makedirs(D + f"/slab{i}", exist_ok=True); q = np.zeros((308, *pap.shape[1:]), bool); v = pap[308 * i:308 * i + 308]; q[:len(v)] = v; open(D + f"/slab{i}/pap.zst", "wb").write(zstandard.compress(np.packbits(q, axis=2).tobytes()))
def marks(v, say):
    uw("unpack", v, v, "--org", "0,0,0", "--dim", f"{NZ},{NY},{NX}"); k = np.fromfile(v + ".k.u8", "u1").reshape(s); wrong = n = 0; on = np.zeros(s, bool); on[:, :s[1], 2:min(s[2], pap.shape[2] + 2)] = pap[:, 5:5 + s[1], :s[2] - 2]; on[616:] = False   # (the last 64 planes of the last slab have no papyrus of their own)
    for z in range(0, s[0], 7):
        cy, cx = (np.interp(2 * z + .5, L[:, 0], L[:, j]) - .5 for j in (1, 2)); y, x = np.mgrid[:s[1], :s[2]] * 2.; r = (y - cy) ** 2 + (x - cx) ** 2; d = ((np.arctan2(y - cy, x - cx) / 2 / np.pi + .5) * 720).astype(int).clip(0, 719); read = k[z] & 7 == 1; top = np.zeros(720); np.maximum.at(top, d[read], r[read])
        far = np.median([np.roll(top, j) for j in range(-2, 3)], 0)[d]; m = (k[z] != 5) & ~read & (r > far); wrong += int((m != (k[z] & 128 > 0)).sum()) + int(((k[z] & 8 > 0) != (m & on[z] if say == "with papyrus" else 0 * m)).sum()); n += int(m.sum())
    print("marks", say, ": cells beyond", n, "marked otherwise", wrong); return wrong > n * 1e-3 or not n
v = D + "/m-dense"; bad += marks(v, "without papyrus"); f = F(v); print(uw("beyond", v, D + "/umb.txt", "-")); bad += F(v) != f; uw("beyond", v, D + "/umb.txt", D); bad += marks(v, "with papyrus"); uw("beyond", v, D + "/umb.txt", "-"); print("set twice and taken off again: the same bytes", F(v) == f); bad += F(v) != f
# slabs in parts that share 64 planes of cells as whole ones do. The strip's own windings do not change but in the planes shared
for name, words, starts in (("half", ["--half", "1"], (152, 460)), ("thirds", ["--parts", "3"], (100, 204, 408, 512))):
    v = D + "/m-" + name; [os.remove(v + ".d/" + f) for f in (os.listdir(v + ".d") if os.path.isdir(v + ".d") else [])]; uw("dense", D + "/s", D + "/t.n", v, "--org", "0,0,0", "--dim", f"744,{NY},{NX}", "--all", D, *words, "--umb", D + "/umb.txt", "--rise", "10", "--mask", D + "/mask32", "--hold", "32"); uw("unpack", v, v, "--org", "0,0,0", "--dim", f"{NZ},{NY},{NX}")
    g, kg = vol(v); own = np.ones(s[0], bool)
    for q in starts: own[q:q + 64] = False
    x = sum(int(((g[z] == -2 ** 31) != (c[z] == -2 ** 31)).sum()) for z in range(s[0])); e = [moved(g, kg, c, kc, .004, o)[0] for o in (own, ~own)]
    print(f"slabs in parts, {name}: read cells moved by over .004 turn, away from the shared planes and in them:", *e, "; inside for the one and outside for the other:", x); bad += not e[0] < 1e-3 or not e[1] < .02 or x > 0; del g, kg; bad += marks(v, "without papyrus")
# the film round a scroll: a band of five cells of even grey eight cells outside it, rough stuff outside it; papyrus is a weave. Kind 6, and nothing of the strip
import json; rng = np.random.default_rng(5); G = np.full(s, 60, "f4"); sheet = nd.binary_dilation(near, iterations=1); G[sheet] = 130 + 28 * rng.standard_normal(int(sheet.sum()), dtype="f4"); far = np.zeros(s, "f4")
for z in range(s[0]):   # cells outside the outermost sheet of the direction, its outline smoothed
    cy, cx = (np.interp(2 * z + .5, L[:, 0], L[:, j]) / 2 - .25 for j in (1, 2)); y, x = np.mgrid[:s[1], :s[2]]; r = np.hypot(y - cy, x - cx); d = ((np.arctan2(y - cy, x - cx) / 2 / np.pi + .5) * 720).astype(int).clip(0, 719); top = np.zeros(720); np.maximum.at(top, d[sheet[z]], r[sheet[z]]); far[z] = r - nd.gaussian_filter1d(nd.maximum_filter1d(top, 41, mode="wrap"), 8, mode="wrap")[d]
skin = (far > 8) & (far <= 13); dust = (far > 18) & (far <= 21); G[skin] = 118; G[dust] = 130 + 28 * rng.standard_normal(int(dust.sum()), dtype="f4"); del far; G = np.stack([(g + 4 * rng.standard_normal(g.shape, dtype="f4")).clip(0, 255).astype("u1") for g in G]); Z = D + "/scan.zarr"
os.makedirs(Z, exist_ok=True); json.dump(dict(zarr_format=2, shape=list(s), chunks=[128] * 3, dtype="|u1", compressor=None, fill_value=0, order="C", filters=None, dimension_separator="."), open(Z + "/.zarray", "w"))
for q in np.ndindex(*[(n + 127) // 128 for n in s]): o = np.zeros((128,) * 3, "u1"); w = G[tuple(slice(128 * i, 128 * i + 128) for i in q)]; o[tuple(slice(0, n) for n in w.shape)] = w; o.tofile(Z + "/" + ".".join(map(str, q)))
P1 = np.zeros((s[0], *pap.shape[1:]), bool); w = (G >= 85)[:, :, 2:]; P1[:, 5:5 + s[1], :min(w.shape[2], P1.shape[2])] = w[:, :P1.shape[1] - 5, :P1.shape[2]]
for i in (0, 1): q = np.zeros((308, *pap.shape[1:]), bool); w = P1[308 * i:308 * i + 308]; q[:len(w)] = w; open(D + f"/slab{i}/pap.zst", "wb").write(zstandard.compress(np.packbits(q, axis=2).tobytes()))
v = D + "/m-dense"; print(uw("beyond", v, D + "/umb.txt", D, "--list", D + "/rim.txt", "--scan", Z)); f = F(v); uw("beyond", v, D + "/umb.txt", D, "--scan", Z); one = F(v) == f; uw("beyond", v, D + "/umb.txt", D); one &= F(v) == f; uw("beyond", v, "-", "-", "--list", D + "/rim2.txt"); one &= F(v) == f and open(D + "/rim.txt").read() == open(D + "/rim2.txt").read(); print("the film marked twice, and the marks without the scan after it: the same bytes", one); bad += not one; uw("unpack", v, v, "--org", "0,0,0", "--dim", f"{NZ},{NY},{NX}"); k = np.fromfile(v + ".k.u8", "u1").reshape(s); own = np.zeros(s, bool); own[4:612, 2:-2, 3:-2] = True; own &= (k != 5) & (G >= 85); six = k & 7 == 6
e = [float(six[own & m].mean()) if (own & m).any() else -1. for m in (skin, dust, sheet)]; print("kind 6: of the film, of the stuff outside it, of the strip:", *e, "; chunks at the rim", sum(1 for _ in open(D + "/rim.txt"))); bad += not e[0] > .9 or not (e[1] > .9 or e[1] < 0) or not e[2] < 1e-3
print("uwmask:", "FAIL" if bad else "ok"); sys.exit(int(bad))
