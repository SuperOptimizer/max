"""read24.py prep DIR WAYS.npz CTDIR | read DIR CUBE CKPT NAME [--own] [cube's options ..] | say DIR NAME .. : the winding judge at 2.4 um: pairs of fibre traces (pairs24.py) on two scrolls no winding net of ours has learnt from.
prep: DIR/box/NAME (what `cube middle` opens), DIR/box.lst, DIR/at (the windows: 192 voxels of 9.6 um about each window of tools/wind/judge.py, S = 512), DIR/win.npz; the views by v/fine96.py DIR/box.lst DIR/fine
read: with the scan's own 2.4 um view; --own: with the 9.6 um picture enlarged. say: a pair is wrong where both traces say, the same way, that the net slips over half a turn; turns brought to v3's by the median step across a sheet (DIR/v3.npy of judge.py v3); pairs within .4 mm count as one place; errors: boxes drawn anew within each scroll"""
import os, subprocess, sys, tempfile, numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
S, H = 192, 96; c, D = sys.argv[1:3]
if c == "prep":
    os.environ["WAYS"] = "ways.npz"; sys.path.insert(0, os.environ.get("WIND", "/root/spot/job/v/max/tools/wind")); import judge
    Z = dict(np.load(sys.argv[3])); L, W, at = [], [], []; os.makedirs(D + "/box", exist_ok=True); np.savez(D + "/ways24.npz", **Z)
    for b, nm in enumerate(Z["name"]):
        w = np.flatnonzero(Z["box"] == b)
        if not len(w): continue
        d = f"{D}/box/{nm}"; os.makedirs(d, exist_ok=True); v = np.fromfile(f"{sys.argv[4]}/{nm}.u8", "u1"); n = round(len(v) ** (1 / 3)); v = v.reshape(n, n, n); v.tofile(d + "/ct.u8"); m = n // 2; q = v.reshape(m, 2, m, 2, m, 2).max((1, 3, 5)) > 0; (q * np.uint8(1)).tofile(d + "/m.u8"); np.full((m,) * 3, 255, "u1").tofile(d + "/see.u8"); np.zeros((m,) * 3, "<i2").tofile(d + "/ph.i16")
        open(d + "/box.txt", "w", newline="\n").write(f"um {Z['um'][b]}\nn {n} {n} {n}\nreal {Z['scan'][b]} level 2\nat {' '.join(str(4 * int(x)) for x in Z['at'][b])}\nstep 4\nplace judge24\n"); k = len(L); L.append(os.path.abspath(d))
        for mid, i in judge.windows(Z["P"].astype(float), w, 512, float(Z["um"][b])): s = np.clip((mid - H) // 2 * 2, 0, n - S); at.append((k, *s)); W.append(i)
    open(D + "/box.lst", "w", newline="\n").write("\n".join(L) + "\n"); np.savetxt(D + "/at", np.array(at), "%d", newline="\n"); np.savez(D + "/win.npz", at=np.array(at), pair=np.concatenate(W), win=np.repeat(np.arange(len(W)), [len(i) for i in W])); print(len(L), "boxes,", len(at), "windows,", sum(map(len, W)), "of", len(Z["box"]), "pairs")
elif c == "read":
    cube, ck, nm = sys.argv[3:6]; X = sys.argv[6:]; own = "--own" in X; X = [x for x in X if x != "--own"]; Z, Q = np.load(D + "/ways24.npz"), np.load(D + "/win.npz"); P = Z["P"].astype(float); V = np.full((len(P), 3), np.nan); os.makedirs(D + "/none", exist_ok=True)
    with tempfile.TemporaryDirectory(dir=D) as T:
        F = ["--fine", D + ("/none" if own else "/fine")] if os.environ.get("FINE", "1") == "1" else []; r = subprocess.run([cube, "middle", ck, D + "/box.lst", T, "--at", D + "/at", *F, *X], capture_output=True, text=True); print((r.stdout + r.stderr).strip().split("\n")[-1][:200])
        if r.returncode: sys.exit(r.stderr[-900:])
        for j, a in enumerate(Q["at"]): i = Q["pair"][Q["win"] == j]; v = gaussian_filter(np.fromfile(f"{T}/t{j:07d}.bin", "<i2", H ** 3).reshape(H, H, H) / 2048., .7); g = map_coordinates(v, ((P[i].reshape(-1, 3) - a[1:]) / 2 - .25).T, order=1, mode="nearest").reshape(-1, 6); V[i] = g[:, [1, 3, 5]] - g[:, [0, 2, 4]]
    np.save(f"{D}/{nm}.npy", V)
else:
    from scipy.sparse.csgraph import connected_components
    Z = np.load(D + "/ways24.npz"); N = ["v3"] + sys.argv[3:]; X = [np.load(f"{D}/{n}.npy") for n in N]; ok = np.isfinite(np.stack([x[:, 0] for x in X])).all(0); t = [np.median(abs(x[ok, 2])) for x in X]; A, B = (np.stack([x[:, i] * np.sign(x[:, 2]) / q for x, q in zip(X, t)], 1) * t[0] for i in (0, 1)); W = (abs(A) > .5) & (abs(B) > .5) & (A * B > 0); pl = np.full(len(ok), -1); k0 = 0
    for b in np.unique(Z["box"][ok]): k = np.flatnonzero(ok & (Z["box"] == b)); m = Z["P"][k].astype(float).mean(1) * Z["um"][b] / 1000; n, l = connected_components(((m[:, None] - m[None]) ** 2).sum(-1) < .4 ** 2); pl[k] = l + k0; k0 += n
    U = np.unique(pl[ok]); F = np.array([W[pl == u].mean(0) for u in U]); bx = np.array([Z["box"][pl == u][0] for u in U]); sc = np.array([str(Z["name"][b]).split("_")[0] for b in bx]); r = np.random.default_rng(1); print(ok.sum(), "pairs in", len(U), "places,", len(set(bx)), "boxes, scrolls", sorted(set(sc))); E = []
    for _ in range(2000): E.append(np.concatenate([np.flatnonzero(bx == q) for s in np.unique(sc) for K in [np.unique(bx[sc == s])] for q in r.choice(K, len(K))]))
    for i, n in enumerate(N): say = lambda f: f"{100 * f.mean():5.1f} +- {100 * np.std([f[e].mean() for e in E]):.1f}"; print(f"  {n:12s} wrong by places {say(F[:, i])}, by pairs {100 * W[ok, i].mean():5.1f}; counts {t[i]:.2f}", *(f"; {s} {100 * F[sc == s, i].mean():.1f}" for s in np.unique(sc)), "" if i < 1 else f"; more than v3 {say(F[:, i] - F[:, 0])}", "" if i < 2 else f"; than {N[1]} {say(F[:, i] - F[:, 1])}")
