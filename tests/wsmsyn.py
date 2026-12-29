"""wsmsyn.py make DIR | plant DIR | sync DIR FIELD | grid LOG GRID | fuse DIR FUSED: known answers for tools/uw's sync and `wsm fuse` (no GPU, no weights). A spiral scroll of 40 voxels a turn is cut into int16
tiles as `wsm tiles` writes them (locked: whole turns on the sheets, as the net gives them), each with a random sign and offset; DIR/k1..k3 hold the same tiles again, signs, offsets and noise their own.
plant: two tiles get a whole turn too much on one side of their middle, over 8 voxels; grid: uw field's grid against the truth; polar: the same for uw sheets."""
import sys, os, numpy as np
c, D = sys.argv[1:3]; LOCKED = len(sys.argv) > 3 and sys.argv[3] == "locked"; N, S, OV, P, H = (346, 808, 808), 192, 38, 40., 96; U0 = 400.
def turns(z, y, x, tc=0.): th = np.arctan2(y - U0, x - U0); return np.hypot(y - U0, x - U0) / P - (tc + (th - tc + np.pi) % (2 * np.pi) - np.pi) / (2 * np.pi)
org = [list(range(0, n - S + 1, S - OV)) for n in N]; rng = np.random.default_rng(1)
tiles = [(i, z, y, x) for i, (z, y, x) in enumerate((z, y, x) for z in range(len(org[0])) for y in range(len(org[1])) for x in range(len(org[2])))]
def grid(o): return np.meshgrid(*[v + 2 * np.arange(H) + .5 for v in o], indexing="ij")
def rd(f): r = np.fromfile(f, np.int16, H ** 3); return r / 2048.
if c == "make":
    for k in range(4):
        d = D if k == 0 else f"{D}/k{k}"; os.makedirs(d, exist_ok=True); L = [f"# idx gz gy gx oz oy ox (side {S}, overlap {OV}, crop {N[0]} {N[1]} {N[2]}, org 0 0 0)"]
        for i, a, b, e in tiles:
            o = (org[0][a], org[1][b], org[2][e]); z, y, x = grid(o); u = turns(z, y, x, np.arctan2(o[1] + S / 2 - U0, o[2] + S / 2 - U0)); r = np.hypot(y - U0, x - U0); fg = (r < 390) & (r > 24)
            p = rng.choice([-1, 1]) * (u - np.rint(u.mean())) + (rng.integers(-2, 3) if LOCKED else rng.uniform(-2, 2)) + (rng.normal(size=u.shape) * .05 if k else 0); b_ = np.clip(255 * np.exp(-((u - np.rint(u)) * P / 3) ** 2), 0, 255).astype(np.uint8) * fg
            with open(f"{d}/t{i:07d}.bin", "wb") as f: f.write(np.rint(p * 2048).astype(np.int16).tobytes() + b_.tobytes() + fg.astype(np.uint8).tobytes())
            L.append(f"{i}\t{a}\t{b}\t{e}\t{o[0]}\t{o[1]}\t{o[2]}")
        open(f"{d}/tiles-z000-{len(org[0]):03d}.tsv", "w").write("\n".join(L) + "\n")
elif c == "plant":
    for i in (12, 31):
        f = f"{D}/t{i:07d}.bin"; b = np.fromfile(f, np.uint8); p = b[:2 * H ** 3].view(np.int16).reshape(H, H, H).astype(float) / 2048; p += np.clip((np.arange(H) - 46) / 4., 0, 1)[None, None, :]; b[:2 * H ** 3] = np.rint(p * 2048).astype(np.int16).view(np.uint8).ravel(); b.tofile(f)
elif c == "grid":
    import re
    m = re.search(r"(\d+) x (\d+) x (\d+) from cell (\d+) (\d+) (\d+)", open(D).read()); n = [int(v) for v in m.groups()]; X = np.fromfile(sys.argv[3], np.float32).reshape(n[:3]); z, y, x = np.meshgrid(*[(np.arange(n[k]) + n[3 + k]) * 8. + 4 for k in range(3)], indexing="ij")
    r = np.hypot(y - U0, x - U0); k = (r > 60) & (r < 370) & (z < 330); d = X[k] - r[k] / P; d -= np.median(d); bad = (np.abs(d) > .25).mean(); print(f"field: {100 * bad:.3f} % of cells over a quarter turn off, p99 of the rest {np.percentile(np.abs(d[np.abs(d) < .25]), 99):.3f}"); sys.exit(not bad < float(sys.argv[4]))
elif c == "polar":   # DIR S.npy LIMIT: a field on tools/wsmfull.py's grid (the box's z 0 at the grid's 616) against the spiral, all round the centre line
    S = np.array(np.load(sys.argv[3], mmap_mode="r")[1:41]); r = 3. * np.arange(601); k = (r > 60) & (r < 370); d = S[:, :, k] - r[k] / P; f = np.isfinite(d); d -= np.nanmedian(d); bad = (np.abs(d[f]) > .25).mean(); turn = np.nanmedian(S[:, :, 120] - S[:, :, 25]) / ((r[120] - r[25]) / P)
    print(f"sheets: {100 * bad:.3f} % of nodes over a quarter turn off, {f.mean():.3f} have a value, turns kept {turn:.3f}"); sys.exit(not (bad < float(sys.argv[4]) and f.mean() > .99 and abs(turn - 1) < .02))
elif c == "sync":
    F = np.fromfile(sys.argv[3], np.float32).reshape([n // 2 for n in N]); z, y, x = np.meshgrid(*[2. * np.arange(n // 2) + .5 for n in N], indexing="ij"); r = np.hypot(y - U0, x - U0); m = np.isfinite(F) & (r > 60) & (r < 380)
    m &= ~((np.abs(y - U0) < 24) & (x > U0)); T = turns(z, y, x, np.pi)   # (uw's branch cut is at angle 0 about the umbilicus it finds, some voxels off the true one: the strip along it is left out)
    # differences over 20 voxels along x and y, in turns: no gauge
    e = 0.; n = 0; sg = None
    for ax in (1, 2):
        d = np.roll(F, -10, ax) - F; t = np.roll(T, -10, ax) - T; k = m & np.roll(m, -10, ax); k[tuple(slice(-10, None) if a == ax else slice(None) for a in range(3))] = False
        d, t = d[k], t[k]; q = np.abs(t) < .9; d, t = d[q], t[q]; sg = sg or (1 if np.sum(d * t) > 0 else -1); e += (np.abs(sg * d - t) > .1).sum(); n += len(d)
    print(f"sync: {m.mean():.3f} of the box, {100 * e / n:.4f} % of steps over .1 turn off"); sys.exit(not (e / n < .002 and m.mean() > .6))
elif c == "fuse":
    w = 0.
    for i, *_ in tiles:
        p, q = rd(f"{D}/t{i:07d}.bin"), rd(f"{sys.argv[3]}/t{i:07d}.bin"); g = np.fromfile(f"{D}/t{i:07d}.bin", np.uint8)[3 * H ** 3:] > 0
        if g.sum() < 1000: continue
        w = max(w, min(np.percentile(np.abs(v - np.median(v)), 99) for v in ((p - s * q)[g] for s in (1, -1))))
    print(f"fuse: the worst tile's 99th percentile is {w:.4f} turns off (one copy's noise: .13)"); sys.exit(not w < .1)
elif c == "keep":   # DIR BACK Q BQ: tiles after uw keep and unkeep: the phase within Q / 2, the band near, the mask the same
    e = [0, 0, 0]
    for i, *_ in tiles:
        a, b = (np.fromfile(f"{d}/t{i:07d}.bin", np.uint8) for d in (D, sys.argv[3])); M = H ** 3; e[0] = max(e[0], np.abs(a[:2 * M].view(np.int16).astype(int) - b[:2 * M].view(np.int16)).max()); e[1] = max(e[1], np.abs(a[2 * M:3 * M].astype(int) - b[2 * M:3 * M]).mean()); e[2] += ((a[3 * M:] > 0) != (b[3 * M:] > 0)).sum()
    f = f"tiles-z000-{len(org[0]):03d}.tsv"; same = open(f"{D}/{f}").read().split() == open(f"{sys.argv[3]}/{f}").read().split()
    print(f"keep: phase at most {e[0]} / 2048 off, band {e[1]:.2f} on average, {e[2]} mask cells differ, tables {'the same' if same else 'DIFFER'}"); sys.exit(not (e[0] <= float(sys.argv[4]) / 2 and e[1] < float(sys.argv[5]) and e[2] == 0 and same))
elif c == "tall":   # DIR OUT: four of DIR's tiles over five rows, so that uw keep writes two tables; tallcheck DIR BACK: after uw keep and unkeep over all five rows at once
    os.makedirs(sys.argv[3], exist_ok=True); L = [f"# idx gz gy gx oz oy ox (side {S}, overlap {OV}, crop {S + 4 * (S - OV)} {N[1]} {N[2]}, org 0 0 0)"]; w = len(org[2])
    for i in range(20): a, b, e = i // 4, i // 2 % 2, i % 2; t = (a % 2 * len(org[1]) + b + 1) * w + e + 1; open(f"{sys.argv[3]}/t{i:07d}.bin", "wb").write(open(f"{D}/t{t:07d}.bin", "rb").read()); L.append(f"{i}\t{a}\t{b}\t{e}\t{a * (S - OV)}\t{org[1][b]}\t{org[2][e]}")
    open(f"{sys.argv[3]}/tiles-z000-005.tsv", "w").write("\n".join(L) + "\n")
elif c == "tallcheck":
    B = sys.argv[3]; T = open(f"{D}/tiles-z000-005.tsv").read().splitlines()[1:]; got = [l for f in ("000-003", "003-005") for l in open(f"{B}/tiles-z{f}.tsv").read().splitlines()[1:]]; M = 2 * H ** 3; f = lambda d, i: np.fromfile(f"{d}/t{i:07d}.bin", np.uint8)[:M].view(np.int16).astype(int)
    e = max(np.abs(f(D, i) - f(B, i)).max() for i in range(20)); print(f"keep, five rows in one call: tables {'the same' if got == T else 'DIFFER'}, phase at most {e} / 2048 off"); sys.exit(not (got == T and e <= 32))
elif c == "planes":   # DIR: flat sheets 12 voxels apart, as a zarr v2 array DIR/0 of 256^3
    os.makedirs(f"{D}/0", exist_ok=True); n = np.array([.3, .8, .5]); n /= np.linalg.norm(n); z, y, x = np.meshgrid(*[np.arange(256.)] * 3, indexing="ij"); v = np.rint(128 + 60 * np.sin(2 * np.pi * (n[0] * z + n[1] * y + n[2] * x) / 12)).astype(np.uint8)
    import json; json.dump({"zarr_format": 2, "shape": [256] * 3, "chunks": [128] * 3, "dtype": "|u1", "compressor": None, "fill_value": 0, "order": "C", "filters": None, "dimension_separator": "."}, open(f"{D}/0/.zarray", "w"))
    for i in range(8): a, b, e = (i >> 2) * 128, (i >> 1 & 1) * 128, (i & 1) * 128; v[a:a + 128, b:b + 128, e:e + 128].tofile(f"{D}/0/{a // 128}.{b // 128}.{e // 128}")
    open(f"{D}/umb.txt", "w").write("0 100 100\n256 164 132\n")
elif c == "normals":   # DIR F.f32: uw normpolar's directions lead along the same plane, one step on in angle and in z (the centre line leans)
    n = np.array([.3, .8, .5]); n /= np.linalg.norm(n); s = np.fromfile(sys.argv[3], np.float32).reshape(3, 9, 1024, 31); r = 3. * np.arange(31); z = 96 + 8. * np.arange(9); th = 2 * np.pi * np.arange(1024) / 1024; Z, T, R = np.meshgrid(z, th, r, indexing="ij")
    def at(z, t, r): return n[0] * z + n[1] * (100 + z / 4 + r * np.sin(t)) + n[2] * (100 + z / 8 + r * np.cos(t))
    P0 = at(Z, T, R); k = (s[2] > .2) & (R > 9) & (R < 80); a = np.abs(at(Z, T + 2 * np.pi / 1024, R + s[0]) - P0)[k]; b = np.abs(at(Z + 8, T, R + s[1]) - P0)[:-1][k[:-1]]
    print(f"normals: {k.mean():.2f} of nodes sure; off the plane after a step: angle p99 {np.percentile(a, 99):.3f}, z p99 {np.percentile(b, 99):.3f} voxels"); sys.exit(not (k.mean() > .3 and np.percentile(a, 99) < .1 and np.percentile(b, 99) < .5))
elif c == "seam":   # DIR PRE UMB: uw vote --sense 1 --keep 1 of DIR: which side of the cut behind the centre line each patch lies on, by PRE.s, and by joinslabs.py from an old PRE.s (places by the cells' corners: 2048 on both sides)
    F, u = sys.argv[3], np.loadtxt(sys.argv[4]); h = [n // 2 for n in N]; b = open(F + ".labt", "rb").read(); i = b.index(b"\n") + 1; bz, by, bx = map(int, b[:i].split()[1:]); at = np.frombuffer(b, "i8", bz * by * bx + 1, i); tb = np.frombuffer(b[i + 8 * len(at):], "i4"); l = np.fromfile(F + ".lab.u8", np.uint8).reshape(h).astype("i8")
    q = np.nonzero(l); p = tb[at[(q[0] // 16 * by + q[1] // 16) * bx + q[2] // 16] + l[q] - 1]; n = p.max() + 1; m = np.maximum(np.bincount(p), 1); f = np.unique(p, return_index=True)[1]; mid = np.stack([np.bincount(p, v + .5) / m for v in q], 1); cen = lambda z, k: np.interp(z * 2, u[:, 0], u[:, k]) / 2
    def by_(d): z, y, x = (v[f] + d for v in q); return y - cen(z, 1), x - cen(z, 2)
    s = np.fromfile(F + ".s", "i4"); y, x = by_(.5); near = (abs(s[:n] - 2048) < 1024) & (x < 0); up = y < 0; y, x = by_(0.); a = np.arctan2(y, x) / 2 / np.pi; old = s.copy(); old[:n] = ((a - np.floor(a)) * 4096).astype("i4") & 4095
    g = open(F + ".g", "rb"); nn, ne = map(int, g.readline().split()[1:]); g.seek(4 * nn, 1); E = np.fromfile(g, [("a", "i4"), ("b", "i4"), ("k", "i4"), ("w", "f4")], ne); E = E[(E["a"] < n) & (E["b"] < n)]; E = E[near[E["a"]] & near[E["b"]] & (up[E["a"]] != up[E["b"]])]
    open(f"{os.path.dirname(F)}/slabs.txt", "w").write("0 0 0 808 0 808\n"); R = os.path.abspath("tools/bench/p3"); os.chdir(os.path.dirname(F)); sys.path.insert(0, R); import joinslabs as J; bad = 0
    for nm, v in (("uw vote's file", s), ("an old file, put right", J.sided(old, mid, m, u)), ("an old file as it is", old)):
        o = v >= 2048; w = (o[:n] != up)[near].sum(); t = (E["k"] - (o[E["b"]].astype(int) - o[E["a"]]) == 0).mean(); print(f"seam: {nm}: {w} of {near.sum()} patches near the cut on the wrong side, {t:.3f} of {len(E)} links over it run along the sheet"); bad += nm[-5:] != "it is" and (w > 0 or t < .97)
    sys.exit(bool(bad) or not (near.sum() > 1000 and len(E) > 150 and (old[:n][near & ~up] >= 2048).any()))
