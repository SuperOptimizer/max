"""wholebox.py field HOME J NUM MARK LAY UMB.txt K NAME BOX ..: the complete unwrap's numbers in boxes that lie inside slab K (packed: HOME/K.*): BOX/f-NAME.npz (num, phi, coh: faults.py's form) and BOX/gr-NAME.u8, a grade for each cell: 3 trusted, 2 likely, 1 a spare leaf, 0 no patch. NUM: OUT.n of all slabs of LAY.npz (its at, slabs, leaf); MARK: dir with K.mid.npz.
wholebox.py keep HOME K BOX ..: what field and sp need of a packed slab: BOX/cut-i.npz, cut-p.npy.
wholebox.py sp HOME K BOX ..: BOX/fit-sp.u8, the spacing faults.py looks within.
wholebox.py read NAME BOX ..: faults a cm (faults.py's walks, BOX-m/faults-NAME.npz): the whole, and by the grade of the place each fault and each place on papyrus lies at"""
import sys, os, subprocess, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); AV, sys.argv = sys.argv, sys.argv[:1]
import joinslabs as J
def box(D): b = [int(float(v)) for v in open(D + "/box.txt").read().split()[:6]]; return np.array(b[::2]), np.array(b[1::2]) - b[::2]
if AV[1] == "keep":   # what the boxes need of slab K, before the packed slab goes: patch and phase, 8 cells more on each side
    H, k = AV[2], int(AV[3]); S = J.load(H, k); z0, y0, x0 = 11944 + 616 * k, J.T[k][1], J.T[k][3]
    for D in AV[4:]:
        o, n = box(D); a = (o - [z0, y0, x0]) // 2; lo = np.maximum(a - 8, 0); hi = np.minimum(a + n // 2 + 8, S["h"]); m = tuple(hi - lo); I, P = np.zeros(m, "i4"), np.zeros(m, "i1")
        for z in range(m[0]): i, f = J.ids(S, lo[0] + z); w = (slice(lo[1], hi[1]), slice(lo[2], hi[2])); I[z], P[z] = i[w], f[w]
        np.save(D + "/cut-p.npy", P); np.savez_compressed(D + "/cut-i.npz", i=I, lo=lo); print(D, "kept", m, flush=True)
elif AV[1] == "field":
    H, G, NUM, MK, LAY, UM, k, nm = AV[2:10]; k = int(k); Z = np.load(LAY); sl = Z["slabs"].tolist(); i = sl.index(k); s = slice(int(Z["at"][i]), int(Z["at"][i + 1])); c = np.fromfile(NUM, "i4")[s]; tr = np.load(f"{MK}/{k}.mid.npz")["mark"] <= 1e-9; g = np.where(tr, 3, 2).astype("u1")
    if "leaf" in Z: q = Z["node"][(Z["leaf"] > 0)]; q = q[(q >= s.start) & (q < s.stop)] - s.start; g[q] = 1
    U = np.loadtxt(UM); C = {D: (np.load(D + "/cut-i.npz"), np.load(D + "/cut-p.npy")) for D in AV[10:] if os.path.exists(D + "/cut-i.npz")}; S = J.load(H, k) if len(C) < len(AV) - 10 else {"h": (J.NZ, 1 << 30, 1 << 30)}; z0 = 11944 + 616 * k; y0, x0 = J.T[k][1], J.T[k][3]
    B = []
    for D in AV[10:]: o, n = box(D); h = n // 2; a = o - [z0, y0, x0]; assert (a >= 0).all() and (a % 2 == 0).all() and a[0] // 2 + h[0] <= S["h"][0], (D, a); a //= 2; B.append((D, o, n, h, a, np.full(tuple(h), -32768, "i2"), np.zeros(tuple(h), "i1"), np.zeros(tuple(h), "u1")))
    for D, o, n, h, a, F, P, R in B:
        if D not in C: continue
        lo = C[D][0]["lo"]; w = tuple(slice(p, p + q) for p, q in zip(a - lo, h)); q = C[D][0]["i"][w]; P[:] = C[D][1][w]; m = q >= 0; F[m] = c[q[m]]; R[m] = g[q[m]]
    def plane(z):   # one plane of the slab, into every box that has it
        V = [b for b in B if b[0] not in C and b[4][0] <= z < b[4][0] + b[3][0]]
        if not V: return
        p, f = J.ids(S, z)
        for D, o, n, h, a, F, P, R in V: w = (slice(a[1], a[1] + h[1]), slice(a[2], a[2] + h[2])); q = p[w]; m = q >= 0; t = z - a[0]; F[t][m] = c[q[m]]; P[t] = f[w]; R[t][m] = g[q[m]]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(int(os.environ.get("NP", 8))) as e: list(e.map(plane, range(S["h"][0])))
    for D, o, n, h, a, F, P, R in B:
        zz = o[0] + 2 * np.arange(h[0]) + 1.; cy, cx = (np.interp(zz, U[:, 0], U[:, j]) for j in (1, 2)); Y, X = o[1], o[2]; m = F > -32768; note = ""
        if X < cx.max() and ((cy > Y - 2) & (cy < Y + n[1] + 2)).any():   # the count's cut behind the centre line runs through the box: closed again
            T = np.where(m, F + P / 254., np.nan); q = np.clip(((cy - Y) / 2).astype(int), 1, h[1] - 2); r = np.arange(h[0]); lf = (X + 2 * np.arange(h[2]) + 1.)[None] < cx[:, None]; d = np.rint(np.nanmedian(np.where(lf, T[r, q + 1] - T[r, q - 1], np.nan))); up = ((Y + 2 * np.arange(h[1]) + 1.)[None] < cy[:, None])[:, :, None] & lf[:, None, :]; F = np.where(m & up, F + int(d), F).astype("i2"); note = f", cut closed by {d:.0f}"
        np.savez(f"{D}/f-{nm}.npz", num=F, phi=P, coh=np.where(m, 255, 0).astype("u1")); R.tofile(f"{D}/gr-{nm}.u8"); print(D, f"cells with a number {m.mean():.3f}, of them trusted {(R[m] == 3).mean():.3f}, spare {(R[m] == 1).mean():.4f}{note}", flush=True)
elif AV[1] == "sp":   # spacing planes from the slab's own phase, as slabjudge.py makes them from the tiles: its steepness where there is papyrus, in blocks of 16 voxels, smoothed over 3
    from scipy.ndimage import uniform_filter
    H, k = AV[2], int(AV[3]); z0 = 11944 + 616 * k; y0, x0 = J.T[k][1], J.T[k][3]
    for D in AV[4:]:   # from what keep put by
        o, n = box(D); h = n // 2; a = (o - [z0, y0, x0]) // 2; q = np.load(D + "/cut-i.npz"); lo = q["lo"]; G = q["i"] >= 0; m = np.array(G.shape) // 8 * 8; w = tuple(slice(0, v) for v in m); G = G[w]; P = np.load(D + "/cut-p.npy")[w]
        g = np.zeros(tuple(m), "f4")
        for ax in range(3): d = np.diff(P, axis=ax).astype("i1").astype("f4") / 256; e = [(0, 0)] * 3; e[ax] = (0, 1); q = np.pad(d, e); e[ax] = (1, 0); r = np.pad(d, e); g += ((q + r) / 2) ** 2
        g = np.sqrt(g) / 2; ct = np.memmap(D + "/ct.u8", "u1", "r", shape=tuple(n)); pp = np.zeros(tuple(m), bool); i = [np.clip(np.arange(l, l + t) - b, 0, q - 1) for l, t, b, q in zip(lo, m, a, h)]; pp = ct[::2, ::2, ::2][np.ix_(*i)] >= 85; u = G & pp & (g < .3); c = tuple(v // 8 for v in m); b8 = lambda v: v.reshape(c[0], 8, c[1], 8, c[2], 8).sum((1, 3, 5)); A, W = uniform_filter(b8(u * g).astype("f4"), 3), uniform_filter(b8(u * 1.).astype("f4"), 3); den = A / np.maximum(W, 1e-3); sp = np.where(den > 1e-3, np.clip(4 * 3 ** -.5 / np.maximum(den, 1e-3), 0, 255), 0).astype("u1"); ix = [np.clip((np.arange(q) + b - l) // 8, 0, t - 1) for q, b, l, t in zip(h, a, lo, c)]; sp[np.ix_(*ix)].tofile(D + "/fit-sp.u8"); print(D, "spacing 10 50 90 %, voxels", (np.percentile(sp[sp > 0], [10, 50, 90]) / (4 * 3 ** -.5)).round(1), flush=True)
else:
    nm = AV[2]; rows = []; rng = np.random.default_rng(3)
    def run(D):
        M = D + "-m"; os.makedirs(M, exist_ok=True); o = f"{M}/faults-{nm}.npz"
        for f in ("box.txt", "ct.u8", "norm.npy", "fit-sp.u8", "fit-t1.u8", "fit-t2.u8", "fit-t3.u8", "fit-t4.u8", "fit-t5.u8"):
            if not os.path.exists(f"{M}/{f}"): os.link(f"{D}/{f}", f"{M}/{f}")
        w = f"{M}/w-{nm}"; os.makedirs(w, exist_ok=True)   # each arm in a directory of its own: they may run side by side
        for f in ("box.txt", "ct.u8", "norm.npy", "fit-sp.u8", "fit-t1.u8", "fit-t2.u8", "fit-t3.u8", "fit-t4.u8", "fit-t5.u8"):
            if not os.path.exists(f"{w}/{f}"): os.link(f"{D}/{f}", f"{w}/{f}")
        if not os.path.exists(o): subprocess.run([sys.executable, "-W", "ignore", HERE + "/../faults.py", w, "new", "--field", f"{D}/f-{nm}.npz"], check=True, stdout=subprocess.DEVNULL); os.replace(w + "/faults-new.npz", o)
        return np.load(o)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(int(os.environ.get("NP", 4))) as p: FA = list(p.map(run, AV[3:]))
    for D, F in zip(AV[3:], FA):
        _, n = box(D); h = tuple(n // 2); R = np.fromfile(f"{D}/gr-{nm}.u8", "u1").reshape(h); ct = np.memmap(D + "/ct.u8", "u1", "r", shape=tuple(n)); C = np.stack([rng.integers(20, m - 20, 300000) for m in n]); C = C[:, ct[tuple(C)] >= 85]
        def gr(P):   # the best grade within 3 cells
            b = np.zeros(P.shape[1], "u1"); q = np.floor(P / 2).astype(int)
            for a in range(3):
                for d in range(-3, 4): e = q.copy(); e[a] = np.clip(e[a] + d, 0, h[a] - 1); e = np.clip(e, 0, np.array(h)[:, None] - 1); b = np.where(b == 0, R[tuple(e)], b)
            return b
        gc, gf = gr(C), gr(np.asarray(F["at"]).T.astype("f8")); rows.append([len(gf), F["run"].sum() / 10] + [f(g) for g in (3, 2, 1, 0) for f in (lambda g: (gc == g).mean(), lambda g: (gf == g).sum())]); r = rows[-1]; print(f"  {D}: {r[0]} faults, {r[0] / r[1]:.3f} a cm; papyrus trusted {r[2]:.3f}, likely {r[4]:.3f}, spare {r[6]:.3f}, none {r[8]:.3f}")
    r = np.array(rows, float); f = lambda r: r[:, 0].sum() / r[:, 1].sum(); B = rng.integers(0, len(r), (2000, len(r))); print(f"{nm}: {f(r):.3f} +- {np.std([f(r[b]) for b in B]):.3f} faults a cm over {len(r)} boxes, {r[:, 1].sum():.0f} cm walked")
    for j, g in ((2, "trusted"), (4, "likely"), (6, "spare"), (8, "no patch")): q = lambda r: r[:, j + 1].sum() / r[:, 0].sum() / max((r[:, j] * 1.).mean(), 1e-9); print(f"  {g}: {r[:, j].mean():.3f} of the papyrus; faults a place there over the mean {q(r):.3f} +- {np.std([q(r[b]) for b in B]):.3f}")
