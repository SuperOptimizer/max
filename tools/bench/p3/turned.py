"""Does the net lose turns because the sheets lean? docs/unroll.md has the rule. Single tiles of PHercParis3 as they are and turned.
turned.py pick SCAN UMB FITDIR OUT NORMS.uwn...   the tiles: OUT/tiles.npz, OUT/vol.u8 (K x 192, 192, 192: every tile of every arm, for `wsm tiles ... --overlap 0`)
turned.py merge OUT OUT2 BOTH                     two draws as one (CL: the tilts, PER, SEED, TRY of a draw by environment)
turned.py score OUT TILEDIR FITDIR                windows along the tile's normal and along the ray, arm by arm; OUT/win.npz
turned.py pics SCAN OUT TILEDIR FITDIR            the eye's 52 places: OUT/eyeN.jpg, OUT/eye.json (the key: not to be read before the counts are written)
turned.py eye OUT COUNTS.txt                      `number count` or `number ?` a line, against the key
UW: the uw binary"""
import sys, os, subprocess, numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.ndimage import map_coordinates
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from tilt import Norms
UW = os.environ.get("UW", "./uw"); S = 192; TAU = 2 * np.pi; SPB = [8, 11, 14, 18, 24]; PER = int(os.environ.get("PER", 30)); CL = eval(os.environ.get("CL", "[(0, 15), (30, 45), (45, 90.1)]")); OFF = np.arange(S) - (S - 1) / 2
def rot(a, b):   # least turn that brings unit a to unit b
    v, c = np.cross(a, b), a @ b; K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + K + K @ K / (1 + c)
def about(k, t): K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K
def box(p, o, n, tmp): subprocess.run([UW, "box", p, *map(str, o), *map(str, n), tmp], check=True, stdout=subprocess.DEVNULL); d = np.fromfile(tmp, np.uint8).reshape(n); os.remove(tmp); return d
def fit(fd, z, tmp): return {k: box(f"{fd}/{k}", (z // 2, 0, 0), (1, 5301, 5301), tmp)[0] for k in ("sp", "t1", "t2", "t3", "t4", "t5", "pc", "ps")}
def dens(T, y, x, u):   # ufsm: turns a voxel along the unit line u (z y x), 0: none; t0..t5 = zz yy xx zy zx yx, the last three + .5
    y, x = np.rint(y / 2).astype(int).clip(0, 5300), np.rint(x / 2).astype(int).clip(0, 5300); g = lambda k: T[k][y, x] / 255.; sp = T["sp"][y, x].astype(float)
    q = u[0] ** 2 * (1 - g("t1") - g("t2")).clip(0, 1) + u[1] ** 2 * g("t1") + u[2] ** 2 * g("t2") + 2 * (u[0] * u[1] * (g("t3") - .5) + u[0] * u[2] * (g("t4") - .5) + u[1] * u[2] * (g("t5") - .5)); return np.where(sp > 0, 4 / np.maximum(sp, 1) * np.sqrt(q.clip(0, 1)), 0), np.hypot(T["pc"][y, x] - 128., T["ps"][y, x] - 128.) / 127
def cut(a):
    scan, c, R, tmp = a; P = np.stack(np.meshgrid(OFF, OFF, OFF, indexing="ij")).reshape(3, -1); Q = (R @ P if R is not None else P) + c[:, None]   # scan point = c + R tile point
    o = np.floor(Q.min(1)).astype(int) - 1; n = np.ceil(Q.max(1)).astype(int) + 3 - o; V = box(scan, o, n, tmp)
    if R is None: q = np.rint(Q - o[:, None]).astype(int); return V[q[0], q[1], q[2]].reshape(S, S, S)
    w = map_coordinates(V.astype("f4"), Q - o[:, None], order=1); e = map_coordinates((V > 0).astype("f4"), Q - o[:, None], order=1) > .5; return np.where(e, np.rint(w).clip(1, 255), 0).astype(np.uint8).reshape(S, S, S)   # (0 stays: outside the scroll)
def pick(scan, umb, fd, out, *N):
    os.makedirs(out, exist_ok=True); U = np.loadtxt(umb); rng = np.random.default_rng(int(os.environ.get("SEED", 77))); got = {(c, b): [] for c in range(len(CL)) for b in range(4)}; quota = -(-PER // len(N)); per = {}
    for p in N:
        M = Norms(p); z = M.za + 128; T = fit(fd, z, out + "/b"); cy, cx = (np.interp(z, U[:, 0], U[:, k]) for k in (1, 2)); cnt = {k: 0 for k in got}; block = np.array(M.m[10:22]); yy, xx = (block[:, c].astype("f4") for c in (0, 1))
        for _ in range(int(os.environ.get("TRY", 60000))):
            if all(v >= quota for v in cnt.values()): break
            y, x = cy + rng.uniform(-5200, 5200), cx + rng.uniform(-5200, 5200); r = np.hypot(y - cy, x - cx); j, i = int(y / 4), int(x / 4)
            if not (150 < r < 5200) or min(j, i) < 48 or max(j, i) > M.ny - 48: continue
            s = (slice(None), slice(j - 12, j + 12), slice(i - 12, i + 12)); w = np.where(block[:, 3][s] > 0, block[:, 2][s] / 255., 0); ok = w > .5
            if ok.mean() < .6 or T["sp"][int(y / 2), int(x / 2)] == 0: continue
            a, b = (yy[s][ok] - 1) / 127 - 1, (xx[s][ok] - 1) / 127 - 1; n = np.stack([1 - abs((a + b) / 2) - abs((a - b) / 2), (a + b) / 2, (a - b) / 2]); n /= np.linalg.norm(n, axis=0); w = w[ok]; ev, V = np.linalg.eigh((n * w) @ n.T / w.sum())
            if ev[2] < .75: continue
            n = V[:, 2]; ur = np.array([0, (y - cy) / r, (x - cx) / r]); n = n * (1 if n @ ur >= 0 else -1); tl = np.degrees(np.arcsin(min(1, abs(n[0])))); cl = next((k for k, (lo, hi) in enumerate(CL) if lo <= tl < hi), None)
            if cl is None: continue
            t = np.arange(-60, 61, 4.); d, v = dens(T, y + t * n[1], x + t * n[2], n); sp = 1 / d.mean() if (d > 0).all() else 0; b = next((k for k in range(4) if SPB[k] <= sp < SPB[k + 1]), None)
            if b is None or cnt[cl, b] >= quota or len(got[cl, b]) >= PER: continue
            cnt[cl, b] += 1; got[cl, b].append((np.array([z, round(y), round(x)], float), n, ur, tl, sp, v.mean(), ev[2]))
        print("z", z, {k: v for k, v in cnt.items()}, flush=True)
    L = [(c, b, *g) for (c, b), v in got.items() for g in v]; lean = np.array([g[5] for g in L if CL[g[0]][0] > 0]); jobs = []; meta = []; ez = np.array([1., 0, 0])
    for k, (c, b, ctr, n, ur, tl, sp, v, ev) in enumerate(L):
        cc = ctr - .5   # (tile points lie at half voxels about it: whole voxels for A)
        ang = tl if CL[c][0] else float(rng.choice(lean)); e = ez - n[0] * n; e /= np.linalg.norm(e); R = {"A": None, "D": about(ez, np.radians(ang) * rng.choice([-1, 1]))}
        if CL[c][0]: R["B"] = rot(ez, e)
        else: t = np.cross(n, e); R["C"] = about(t / np.linalg.norm(t), np.radians(ang) * rng.choice([-1, 1]))
        for arm, r in R.items(): jobs.append((scan, cc, r, f"{out}/b{len(jobs)}")); meta.append((k, "ABCD".index(arm), c, b, ang, *cc, *(np.eye(3) if r is None else r).ravel(), *n, *ur, tl, sp, v))
    with ProcessPoolExecutor(12) as ex, open(out + "/vol.u8", "wb") as f:
        for t in ex.map(cut, jobs, chunksize=4): f.write(t.tobytes())
    np.savez(out + "/tiles.npz", M=np.array(meta, float)); print(len(L), "places", len(jobs), "tiles; class x spacing:", {k: len(v) for k, v in got.items()})
def merge(a, b, o):   # two draws as one; the second's places from 1000 on
    os.makedirs(o, exist_ok=True); A, B = (np.load(x + "/tiles.npz")["M"] for x in (a, b)); B[:, 0] += 1000; np.savez(o + "/tiles.npz", M=np.concatenate([A, B]))
    with open(o + "/vol.u8", "wb") as f:
        for x in (a, b): f.write(open(x + "/vol.u8", "rb").read())
    print(len(A) + len(B), "tiles")
def both(a, ta, b, tb, o):   # two draws already run, as one: places of the second from 1000 on, its tiles after the first's
    os.makedirs(o + "/t", exist_ok=True); A, B = (np.load(x + "/tiles.npz")["M"] for x in (a, b)); B[:, 0] += 1000; np.savez(o + "/tiles.npz", M=np.concatenate([A, B])); f = open(o + "/t/tiles.tsv", "w"); k = 0
    for td, n in ((ta, len(A)), (tb, len(B))):
        for l in (l.split() for g in sorted(os.listdir(td)) if g.endswith(".tsv") for l in open(f"{td}/{g}") if l[0].isdigit()):
            i = int(l[4]) // S + k; os.path.exists(f"{o}/t/t{i:07d}.bin") or os.link(f"{td}/t{int(l[0]):07d}.bin", f"{o}/t/t{i:07d}.bin"); f.write(f"{i}\t{i}\t0\t0\t{i * S}\t0\t0\n")
        k += n
    f.close(); print(k, "tiles")
def score(out, td, fd):
    M = np.load(out + "/tiles.npz")["M"]; tsv = [l.split() for f in sorted(os.listdir(td)) if f.endswith(".tsv") for l in open(f"{td}/{f}") if l[0].isdigit()]; idx = {int(l[4]) // S: int(l[0]) for l in tsv}; H = S // 2; Nn = H ** 3; Tz = {}; W = []; s = np.arange(-22.5, 22.51, 1.5)
    for k in np.unique(M[:, 0]).astype(int):
        rows = np.nonzero(M[:, 0] == k)[0]; m = M[rows[0]]; c = m[5:8]; n, ur, v = m[17:20], m[20:23], m[25]; z = int(round(c[0] + .5)); Tz.setdefault(z, None)
        if Tz[z] is None: Tz[z] = fit(fd, z, out + "/b")
        rng = np.random.default_rng(k); P = rng.uniform(-85, 85, (4000, 3)); P = P[(np.linalg.norm(P + 22.5 * n, axis=1) < 85) & (np.linalg.norm(P - 22.5 * n, axis=1) < 85) & (np.linalg.norm(P + 22.5 * ur, axis=1) < 85) & (np.linalg.norm(P - 22.5 * ur, axis=1) < 85)][:200]; good = np.ones(len(P), bool); out_ = {}
        for i in rows:
            R = M[i, 8:17].reshape(3, 3); b = np.fromfile(f"{td}/t{idx[i]:07d}.bin", np.uint8) if i in idx else None
            if b is None: good[:] = False; break
            p = b[:2 * Nn].view(np.int16).reshape(H, H, H) / 2048.; fg = b[3 * Nn:].reshape(H, H, H) > 0; e = np.exp(2j * np.pi * p); q = []
            for u in (n, ur):
                X = (P[:, None] + s[None, :, None] * u) @ R; X = (X + (S - 1) / 2 - .5) / 2; X = np.moveaxis(X, -1, 0); g = map_coordinates(e.real, X, order=1) + 1j * map_coordinates(e.imag, X, order=1); d = np.angle(g[:, 1:] * np.conj(g[:, :-1])) / TAU; q.append(d.sum(1)); good &= fg[tuple(np.rint(X).astype(int).clip(0, H - 1))].all(1)
            sg = np.sign(np.median(q[0])) or 1; out_[int(M[i, 1])] = [sg * a for a in q]
        ref = []
        for u in (n, ur): L = c[1:] + P[:, None, 1:] + s[None, :, None] * u[1:]; d, _ = dens(Tz[z], L[..., 0], L[..., 1], u); ref.append(d.mean(1) * 45); good &= (d > 0).all(1)
        if good.sum() < 20: print("place", k, "left out:", good.sum()); continue
        for arm, q in out_.items(): W.append(np.column_stack([np.full(good.sum(), k), np.full(good.sum(), arm), np.full(good.sum(), m[23]), np.full(good.sum(), v), np.full(good.sum(), m[24]), q[0][good], ref[0][good], q[1][good], ref[1][good], P[good]]))
    W = np.concatenate(W); np.savez_compressed(out + "/win.npz", W=W.astype("f4"))
    for j, nm in ((5, "along the normal"), (7, "along the ray")):
        ok = W[:, j + 1] > .5; q = W[:, j] / np.maximum(W[:, j + 1], .5); K = np.unique(W[:, 0]); print(nm)
        def per(arm, f, sel): return np.array([[f(q[w]).mean()] if (w := ok & (W[:, 0] == k) & (W[:, 1] == arm)).sum() > 10 else [np.nan] for k in sel])[:, 0]
        lo, ad = (lambda x: x < .75), (lambda x: x > 1.25); cls = {k: W[W[:, 0] == k][0, 2] for k in K}; vec = {k: W[W[:, 0] == k][0, 3] for k in K}; spc = {k: W[W[:, 0] == k][0, 4] for k in K}
        for name, sel, arms in [("upright 0 - 15", [k for k in K if cls[k] < 15], "ADC"), ("leaning, all of the first draw", [k for k in K if cls[k] > 15 and k < 360], "ADB"), ("  30 - 45", [k for k in K if 15 < cls[k] < 45], "ADB"), ("  over 45, first draw", [k for k in K if cls[k] >= 45 and k < 360], "ADB"), ("  45 - 60, both draws", [k for k in K if 45 <= cls[k] < 60], "ADB"), ("  60 - 75, both draws", [k for k in K if 60 <= cls[k] < 75], "ADB"), ("  75 - 90, both draws", [k for k in K if cls[k] >= 75], "ADB"), ("  leaning, ufsm sure (.2)", [k for k in K if cls[k] > 15 and vec[k] >= .2], "ADB"), ("  leaning, not sure", [k for k in K if cls[k] > 15 and vec[k] < .2], "ADB"), ("  leaning, spacing under 14", [k for k in K if cls[k] > 15 and spc[k] < 14], "ADB"), ("  leaning, 14 and over", [k for k in K if cls[k] > 15 and spc[k] >= 14], "ADB")]:
            if len(sel) < 5: continue
            print(f" {name}, {len(sel)} places"); r = {a: (per("ABCD".index(a), lo, sel), per("ABCD".index(a), ad, sel)) for a in arms}; D = r["D"]
            for a in arms:
                l, g = r[a]; t = l + g; f = lambda x: f"{np.nanmean(x):.3f}+-{np.nanstd(x) / np.isfinite(x).sum() ** .5:.3f}"; dt = lambda x: f"{np.nanmean(x):+.3f}+-{np.nanstd(x) / np.isfinite(x).sum() ** .5:.3f}"; print(f"   {a}: lost {f(l)} added {f(g)} sum {f(t)}" + ("" if a == "D" else f"   against D: lost {dt(l - D[0])} added {dt(g - D[1])} sum {dt(t - D[0] - D[1])}"))
def pics(scan, out, td, fd):
    import json; from PIL import Image, ImageDraw; from scipy.ndimage import zoom
    M = np.load(out + "/tiles.npz")["M"]; tsv = [l.split() for f in sorted(os.listdir(td)) if f.endswith(".tsv") for l in open(f"{td}/{f}") if l[0].isdigit()]; idx = {int(l[4]) // S: int(l[0]) for l in tsv}; H = S // 2; Nn = H ** 3; s = np.arange(-30, 30.01, 1.5); dif, same = [], []; rng = np.random.default_rng(78)
    for k in rng.permutation(np.unique(M[M[:, 23] > 15, 0]).astype(int)):
        rows = [i for i in np.nonzero(M[:, 0] == k)[0] if M[i, 1] in (1, 3)]; m = M[rows[0]]; c, n = m[5:8], m[17:20]; P = np.random.default_rng(k + 1000).uniform(-85, 85, (6000, 3)); P = P[(np.linalg.norm(P + 30 * n, axis=1) < 85) & (np.linalg.norm(P - 30 * n, axis=1) < 85)][:200]; good = np.ones(len(P), bool); q = {}
        if any(i not in idx for i in rows): continue
        for i in rows:
            b = np.fromfile(f"{td}/t{idx[i]:07d}.bin", np.uint8); p = b[:2 * Nn].view(np.int16).reshape(H, H, H) / 2048.; fg = b[3 * Nn:].reshape(H, H, H) > 0; e = np.exp(2j * np.pi * p); X = np.moveaxis(((P[:, None] + s[None, :, None] * n) @ M[i, 8:17].reshape(3, 3) + (S - 1) / 2 - .5) / 2, -1, 0); g = map_coordinates(e.real, X, order=1) + 1j * map_coordinates(e.imag, X, order=1); d = (np.angle(g[:, 1:] * np.conj(g[:, :-1])) / TAU).sum(1); good &= fg[tuple(np.rint(X).astype(int).clip(0, H - 1))].all(1); q["ABCD"[int(M[i, 1])]] = d * (np.sign(np.median(d)) or 1)
        D = q["B"] - q["D"]; rec = lambda j: dict(place=int(k), c=(c + P[j]).tolist(), n=n.tolist(), B=float(q["B"][j]), D=float(q["D"][j]), cls=int(m[2]), tilt=float(m[23]))
        j = np.nonzero(good & (abs(D) >= .7))[0]
        if len(j) and len(dif) < 40: dif.append(rec(int(rng.choice(j)))); continue
        j = np.nonzero(good & (abs(D) < .3))[0]
        if len(j) and len(same) < 12: same.append(rec(int(rng.choice(j))))
    L = [dict(r, ctrl=0) for r in dif] + [dict(r, ctrl=1) for r in same]; L = [L[i] for i in rng.permutation(len(L))]; Z = 9; ims = []
    for i, r in enumerate(L):
        c, n = np.array(r["c"]), np.array(r["n"]); e = np.array([1., 0, 0]) - n[0] * n; e /= np.linalg.norm(e); v = 36 - (np.arange(72 * Z) + .5) / Z; u = (np.arange(72 * Z) + .5) / Z - 36; Q = c[:, None, None] + v[None, :, None] * n[:, None, None] + u[None, None] * e[:, None, None]; o = np.floor(Q.min((1, 2))).astype(int) - 3; w = np.ceil(Q.max((1, 2))).astype(int) + 4 - o; V = box(scan, o, w, out + "/b").astype("f4"); im = map_coordinates(V, Q - o[:, None, None], order=3); lo, hi = np.percentile(im, [1, 99.7]); G = Image.fromarray(((im - lo) / (hi - lo)).clip(0, 1).__mul__(255).astype(np.uint8)).convert("RGB"); d = ImageDraw.Draw(G); y0, y1 = 6 * Z, 66 * Z
        for y in (y0, y1): d.line((0, y, 60, y), fill=(255, 60, 60), width=3); d.line((72 * Z - 60, y, 72 * Z, y), fill=(255, 60, 60), width=3)
        x = 36 * Z; [d.line((x, y, x, y + 6), fill=(90, 160, 255), width=1) for y in range(y0, y1, 24)]; d.text((8, 66), str(i + 1), fill=(255, 255, 0), font_size=48); ims.append(G)
    json.dump(L, open(out + "/eye.json", "w"))
    for a in range(0, len(ims), 4): G = Image.new("RGB", (2 * 72 * Z + 10, 2 * 72 * Z + 10)); [G.paste(g, (k % 2 * (72 * Z + 10), k // 2 * (72 * Z + 10))) for k, g in enumerate(ims[a:a + 4])]; G.save(f"{out}/eye{a // 4 + 1}.jpg", quality=90)
    print(len(dif), "where they differ,", len(same), "where they agree")
def eye(out, cnt):
    import json; L = json.load(open(out + "/eye.json")); C = {int(a): b for a, b in (l.split()[:2] for l in open(cnt) if l.strip())}; R = [(float(C[i + 1]), r) for i, r in enumerate(L) if C[i + 1] != "?"]; d = [(c, r) for c, r in R if not r["ctrl"]]; k = [c - (r["B"] + r["D"]) / 2 for c, r in R if r["ctrl"]]; off = np.mean(k); print(f"cannot tell {sum(v == '?' for v in C.values())} of {len(L)}; where they agree the eye counts {off:+.2f} +- {np.std(k) / len(k) ** .5:.2f} more ({len(k)})")
    for nm, o in (("as counted", 0), ("less that", off)): b = [abs(c - o - r["B"]) for c, r in d]; e = [abs(c - o - r["D"]) for c, r in d]; print(f"{nm}: nearer to B {sum(x < y - .2 for x, y in zip(b, e))}, to D {sum(y < x - .2 for x, y in zip(b, e))}, even {sum(abs(x - y) <= .2 for x, y in zip(b, e))} of {len(d)}; mean miss B {np.mean(b):.2f}, D {np.mean(e):.2f}")
    print(f"B above D in {sum(r['B'] > r['D'] for c, r in d)} of {len(d)}")
if __name__ == "__main__": {"pick": pick, "score": score, "merge": merge, "both": both, "pics": pics, "eye": eye}[sys.argv[1]](*sys.argv[2:])
