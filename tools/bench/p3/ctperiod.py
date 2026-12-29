"""ctperiod.py TILEDIR FITZARR SCANZARR UMB Z0: who counts the turns right, the tiles or the fit field? CT boxes of 96^3 voxels inside tiles; the CT is averaged over planes across the tile's mean normal (coherent places only),
and its spectrum along the normal compared at the two periods: the tile's (from the coherent gradient) and the fit field's; also the strongest period and the count of peaks."""
import numpy as np, glob, subprocess, os, sys
td, fit, scan, umb, Z = sys.argv[1:]; Z = int(Z); H = 96; N = H ** 3; UW = os.environ.get("UW", "./uw"); L = [l.split() for l in open(glob.glob(td + "/*.tsv")[0]) if l[0].isdigit()]; pos = {int(a[0]): tuple(map(int, a[4:7])) for a in L}; U = np.loadtxt(umb); rng = np.random.default_rng(1)
box = lambda z, o, n: (subprocess.run([UW, "box", z, *map(str, o), *map(str, n), "cp.box"], check=True, stdout=subprocess.DEVNULL), np.fromfile("cp.box", np.uint8).reshape(n))[1]
wr = lambda a: a - np.rint(a); W = 28; PW = float(os.environ.get('PW', '1')); o = []; ids = rng.permutation([i for i in pos if pos[i][0] == Z])[:700]
for i in ids:
    z, y, x = pos[i]; b = np.fromfile(f"{td}/t{i:07d}.bin", np.uint8); p = b[:2 * N].view(np.int16).reshape(H, H, H) / 2048.; m = b[3 * N:].reshape(H, H, H) > 0; c = 48; s = slice(c - W // 2, c + W // 2)   # the middle: 56 voxels a side
    if m[s, s, s].mean() < .995: continue
    q = p[s, s, s]; g = np.array([wr(np.diff(q, axis=a)).mean() for a in range(3)]); f = np.linalg.norm(g) / 2   # coherent winding density a voxel
    J = np.mgrid[:W, :W, :W] - (W - 1) / 2; coh = abs(np.exp(2j * np.pi * (q - np.tensordot(g, J, 1))).mean())
    if coh < .6 or f < .02: continue   # flat, evenly spaced sheets only
    n = g / np.linalg.norm(g); C = box(scan, (z + 48, y + 48, x + 48), (96, 96, 96)).astype(np.float32)
    if (C > 0).mean() < .98: continue
    K = np.mgrid[:96, :96, :96] - 47.5; d = np.tensordot(n, K, 1); lat = np.sqrt((K ** 2).sum(0) - d * d); w = lat < 24; e = np.rint(d[w] + 40).astype(int); k = (e >= 0) & (e < 81); pr = np.bincount(e[k], C[w][k], 81) / np.maximum(np.bincount(e[k], minlength=81), 1); pr = (pr - pr.mean()) * np.hanning(81)
    fr = np.arange(.045, .17, .001); sp = fr ** PW * np.abs(np.exp(-2j * np.pi * np.outer(fr, np.arange(81))) @ pr); r = box(fit + "/sp", ((z + 96) // 2 - 12, (y + 96) // 2 - 12, (x + 96) // 2 - 12), (24, 24, 24)); r = r[r > 0]
    if len(r) < 1000: continue
    u = (4 / r.astype(float)).mean(); cy, cx = (np.interp(z + 96, U[:, 0], U[:, a]) for a in (1, 2)); o.append((np.hypot(y + 96 - cy, x + 96 - cx), f, u, fr[sp.argmax()], np.interp(f, fr, sp) / sp.max(), np.interp(u, fr, sp) / sp.max(), coh))
os.remove("cp.box"); O = np.array(o); print(len(O), "places of", len(ids)); 
for a, b in ((0, 6000), (0, 1000), (1000, 2000), (2000, 3000), (3000, 6000)):
    w = (O[:, 0] >= a) & (O[:, 0] < b); q = O[w]
    if len(q) > 4: print(f"r {a}-{b}: {len(q)}; turns a 100 voxels, median: tile {np.median(q[:, 1]) * 100:.2f} fit field {np.median(q[:, 2]) * 100:.2f} CT's strongest {np.median(q[:, 3]) * 100:.2f}; tile / CT p25/50/75 {np.percentile(q[:, 1] / q[:, 3], [25, 50, 75]).round(2)}, fit / CT {np.percentile(q[:, 2] / q[:, 3], [25, 50, 75]).round(2)}; within 10 %: tile {(abs(q[:, 1] / q[:, 3] - 1) < .1).mean():.2f} fit {(abs(q[:, 2] / q[:, 3] - 1) < .1).mean():.2f}; CT's power at the tile's period {np.mean(q[:, 4]):.2f}, at the fit field's {np.mean(q[:, 5]):.2f}")
