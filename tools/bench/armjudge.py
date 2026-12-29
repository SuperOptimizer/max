"""armjudge.py BOX[,BOX...] BASE ARM... [--fib FIBRES.npz]: fields BOX/f-ARM.npz against BOX/f-BASE.npz, boxes together: faults a cm (faults.py), squeezed + double layers (layers.py), windows of 48 voxels along the CT's normal with under 3/4 or over 5/4 of ufsm's turns (as bandscore.py;
only where ufsm's own vector is over .2), and fibre pairs 200 voxels apart wrong (H, V) where there are fibres. Errors: blocks of 128 voxels (fibres: by fibre), drawn 400 times, paired. docs/wsm.md, "Paris 3 again" """
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from votemark import Box, faults
A = sys.argv[1:]; fib = A[A.index("--fib") + 1] if "--fib" in A else None; A = A[:A.index("--fib")] if fib else A; BX = A[0].split(","); FL = A[1:]; rng = np.random.default_rng(5); Q = {}
lay = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "layers.py"), encoding="utf-8").read(); key = lambda q: (lambda k: k[:, 0] * 100 + k[:, 1] * 10 + k[:, 2])((q // 128).astype(int)); put = lambda m, a, s, c: Q.setdefault(m, {}).setdefault(a, []).append((s, c))
for D in BX:
    x = Box(D); h = tuple(x.n // 2); fs = {}
    for a in FL: Z = np.load(f"{D}/f-{a}.npz"); fs[a] = np.where(Z["num"] > -32768, Z["num"] + Z["phi"].astype("f4") / 254, np.nan)
    for a in FL: F = faults(D, a); put("faults a cm", a, np.bincount(key(F["at"]), None, 2000) * 1., np.bincount(key(F["start"]), F["run"] / 10, 2000))
    sys.argv = ["x", D, "30000"] + [f"{a}={D}/f-{a}.npz" for a in FL]; nl = {"__name__": "x", "__file__": os.path.abspath("max/tools/bench/layers.py")}; exec(lay[:lay.index("S0 = np.median")], nl); bk = nl["bk"]; L0 = nl["R"][FL[0]][0]; S0 = np.median(L0[2][L0[1] > 2])
    for a in FL: L = nl["R"][a][0]; g = bk[L[0].astype(int)]; put("squeezed + double", a, np.bincount(g, (L[1] < .5 * S0) * 1. + (L[2] > 1.7 * S0), 2000), np.bincount(g, None, 2000) * 1.)
    if os.path.exists(D + "/fit-pc.u8"):
        g = lambda k: np.memmap(f"{D}/fit-{k}.u8", np.uint8, "r", shape=h)[2::4, 1::2, 1::2].astype("f4"); t1, t2, t3, t4, t5 = (g(k) / 255 for k in ("t1", "t2", "t3", "t4", "t5")); sp = g("sp"); n = x.nv; q = n[0] ** 2 * (1 - t1 - t2).clip(0, 1) + n[1] ** 2 * t1 + n[2] ** 2 * t2 + 2 * (n[0] * n[1] * (t3 - .5) + n[0] * n[2] * (t4 - .5) + n[1] * n[2] * (t5 - .5))
        den = np.where(sp > 0, 4 / np.maximum(sp, 1) * np.sqrt(q.clip(0, 1)), 0); ok = x.pap & (x.pl > 127) & (den > 1 / 45) & (den < 1 / 6) & (np.hypot(g("pc") - 128, g("ps") - 128) > .2 * 127); C = np.stack(np.nonzero(ok)) * np.array([[8.], [4], [4]]) + [[4.], [2], [2]]; C = C[:, ((C > 26) & (C < x.n[:, None] - 26)).all(0)]; C = C[:, rng.random(C.shape[1]) < 2e5 / max(C.shape[1], 1)]; V = x.nrm(C); d = den[tuple((C[i] // k).astype(int) for i, k in enumerate((8, 4, 4)))]; B = key(C.T)
        tr = lambda p: tuple(np.clip(np.rint((p[c] - 1) / 2).astype(int), 0, h[c] - 1) for c in range(3))
        for a, S in fs.items(): r = abs(S[tr(C + V * 24)] - S[tr(C - V * 24)]) / (48 * d); put("windows lost + added", a, np.bincount(B, ~((r >= .75) & (r <= 1.25)) * 1., 2000), np.bincount(B, None, 2000) * 1.); put("  lost or no field", a, np.bincount(B, ~(r >= .75) * 1., 2000), np.bincount(B, None, 2000) * 1.)
    if fib:
        fz = np.load(fib); pts, fo, fam = fz["pts"], fz["off"], fz["fam"]; cid = np.repeat(np.arange(len(fo) - 1), np.diff(fo)); p = pts - x.o; inn = ((p > 4) & (p < x.n - 4)).all(1); st = 33; ix = lambda P: tuple(np.clip(np.rint((P.T - 1) / 2).astype(int), 0, (x.n // 2 - 1)[:, None]))
        for f in "HV":
            k = np.arange(len(p) - st); k = k[inn[k] & inn[k + st] & (cid[k] == cid[k + st]) & (fam[cid[k]] == f)]
            if not len(k): continue
            k = rng.choice(k, min(len(k), 20000), replace=False); u = np.unique(cid[k], return_inverse=True)[1]
            for a, S in fs.items(): e = abs(S[ix(p[k])] - S[ix(p[k + st])]); put("fibres " + f, a, np.bincount(u, np.where(np.isfinite(e), e, 9) > .5) * 1., np.bincount(u) * 1.)
def tab(bs, nm):
    print(nm)
    for ms, d in Q.items():
        a = {k: tuple(np.concatenate([v[i][c] for i in bs]) for c in (0, 1)) for k, v in d.items()}; use = np.nonzero(sum(v[1] for v in a.values()))[0]; W = use[rng.integers(0, len(use), (400, len(use)))]; o = {k: v[0].sum() / v[1].sum() for k, v in a.items()}; b = {k: v[0][W].sum(1) / v[1][W].sum(1) for k, v in a.items()}
        print(f"  {ms:20s} {FL[0]} {o[FL[0]]:.4f} | " + " | ".join(f"{k} {o[k]:.4f} ({o[k] - o[FL[0]]:+.4f} +- {np.std(b[k] - b[FL[0]]):.4f})" for k in FL[1:]))
for i, b in enumerate(BX): tab([i], b)
if len(BX) > 1: tab(range(len(BX)), "together")
