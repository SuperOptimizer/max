"""recut.py HOME J K OUTHOME OUTJ [SZ,SY,SX 8,8,8]: slab K's patches a second time, cut in blocks moved by SZ,SY,SX cells (recut.c), beside the first ones in one graph (docs/wsm.md, "A second grid"): OUTJ/K.g .s .geo.npz .rel.npy .spc.npy .sgn.npz .npz hold the old patches, then the new, then the cubes; OUTJ/K-1.npz also what slab K - 1 shares with the new ones. OUTJ must hold J's files of the slabs beside it already.
An old and a new patch hang together by the cells they share (XW 1 a cell, no step); a cube's number for an old patch goes to the new ones by its cells. OUTHOME: a folder of hard links to HOME (zstd passes over symbolic ones) but for slab K's labels.
Environment: RECUT the compiled program, LAM .1 as the vote had it"""
import sys, os, json, glob, subprocess, shutil, numpy as np
P3 = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, P3); AV, sys.argv = sys.argv, sys.argv[:1]
import joinslabs as Q
H, J, K, H2, O = AV[1], AV[2], int(AV[3]), AV[4], AV[5]; SH = AV[6] if len(AV) > 6 else "8,8,8"; XW = float(os.environ.get("XW", 1)); RC = os.environ.get("RECUT", "/root/bin/recut"); D2 = O + "/two"; os.makedirs(D2, exist_ok=True); os.makedirs(H2, exist_ok=True); run = lambda *c: subprocess.run(list(map(str, c)), check=True); T = Q.T[K]; N = (372, T[2] // 2, T[4] // 2)
for f in glob.glob(f"{H}/*"):
    b = os.path.basename(f); d = f"{H2}/{b}"
    if not os.path.lexists(d) and not b.startswith((f"{K}.lab", f"{K}.g.zst", f"{K}.s.zst")): os.link(os.path.realpath(f), d)
t = f"{D2}/{K}"; run(RC, f"{H}/{K}", f"{J}/{K}.g", *N, SH, os.environ.get("LAM", ".1"), t)
LK = np.dtype(Q.LK); n, c, E, S = Q.graph(J, K); G = np.load(f"{J}/{K}.geo.npz"); n1 = len(G["c"]); L2 = np.fromfile(t + ".lnk", LK); M = np.fromfile(t + ".map", LK); n2 = int(M["b"].max()) + 1; nt = n - n1; assert M["a"].max() < n1
o, w, x = M["a"], M["b"], M["w"].astype("f8"); i = np.lexsort((-x, w)); first = i[np.r_[True, np.diff(w[i]) > 0]]; par = np.full(n2, -1); par[w[first]] = o[first]; assert (par >= 0).all(); s2 = S[par]
with open(t + ".g", "wb") as f: f.write(b"uwv1 %d %d\n" % (n2, len(L2))); np.zeros(n2, "i4").tofile(f); L2.tofile(f)
s2.astype("i4").tofile(t + ".s")
for e in ("lab.u8", "labt", "g", "s"): run("zstd", "-q", "-f", "-3", "-T8", t + "." + e, "-o", f"{H2}/{K}.{e}.zst"); os.remove(t + "." + e) if e != "g" else None
P = [sys.executable, "-W", "ignore"]; run(*P, P3 + "/sheetgeo.py", H2, D2, K, 8); run(*P, P3 + "/sheetrelief.py", H2, D2, K, 12); [run(*P, P3 + "/joinslabs.py", "digest", H2, D2, k) for k in (K, K - 1) if k in Q.T and os.path.exists(f"{H}/{k}.sums.txt")]
sg = np.load(f"{J}/{K}.sgn.npz")["s"][:n1] if os.path.exists(f"{J}/{K}.sgn.npz") else np.ones(n1, "i1")   # blocks read with the wrong sign: J's surfaces are turned there, the phase is not
if G["faces"][sg < 0].sum() < .005 * G["faces"].sum(): sg = np.ones(n1, "i1")   # blocksigns.py's LEAST: then it turned none
g2 = dict(np.load(f"{D2}/{K}.geo.npz")); r1, r2, p1, p2 = (np.load(f"{d}/{K}.{e}.npy") for e in ("rel", "spc") for d in (J, D2)); m = sg[par] < 0; g2["v"] = g2["v"] * sg[par][:, None]; r2 = r2.copy(); r2[:n2][m] = -r2[:n2][m][:, :, ::-1]
[os.path.lexists(f"{O}/{K}.{e}") and os.remove(f"{O}/{K}.{e}") for e in ("geo.npz", "rel.npy", "spc.npy", "sgn.npz", "npz", "g", "s")]   # they may be hard links to J's, which must stay as they are
np.savez(f"{O}/{K}.geo.npz", **{k: np.concatenate([G[k], g2[k]]) for k in G.files}); np.save(f"{O}/{K}.rel.npy", np.concatenate([r1[:n1], r2[:n2]])); np.save(f"{O}/{K}.spc.npy", np.concatenate([p1[:n1], p2[:n2]])); np.savez(f"{O}/{K}.sgn.npz", s=np.concatenate([sg, sg[par]]).astype("i1"))
z, y = dict(np.load(f"{J}/{K}.npz")), np.load(f"{D2}/{K}.npz"); n0 = z["area"].shape[-1]; assert n0 == n == len(z["block"]) and y["area"].shape[-1] == n2, (n0, n, n1, y["area"].shape, n2); q = np.clip((g2["c"] - np.array([T[0], T[1], T[3]]) / 2) // 16, 0, None).astype("i8"); dy, dx = z["dims"]; b2 = np.minimum(q[:, 0], 23) * dy * dx + np.minimum(q[:, 1], dy - 1) * dx + np.minimum(q[:, 2], dx - 1)
z["area"] = np.concatenate([z["area"][..., :n1], y["area"], z["area"][..., n1:]], -1); z["block"] = np.concatenate([z["block"][:n1], b2.astype(z["block"].dtype), z["block"][n1:]])   # the cubes stand last
if "oa" in z: assert abs(float(z["gauge"]) - float(y["gauge"])) < .1; z.update(oa=np.r_[z["oa"], y["oa"] + n1], **{k: np.r_[z[k], y[k]] for k in ("ob", "ok", "oc")})
np.savez(f"{O}/{K}.npz", **z)
if os.path.exists(f"{D2}/{K - 1}.npz"): z, y = dict(np.load(f"{J}/{K - 1}.npz")), np.load(f"{D2}/{K - 1}.npz"); z.update(ob=np.r_[z["ob"], y["ob"] + n1], **{k: np.r_[z[k], y[k]] for k in ("oa", "ok", "oc")}); os.path.lexists(f"{O}/{K - 1}.npz") and os.remove(f"{O}/{K - 1}.npz"); np.savez(f"{O}/{K - 1}.npz", **z)
cells = np.bincount(o, x, n1); a, b = E["a"].copy(), E["b"].copy(); ta, tb = a >= n1, b >= n1; e = E.copy(); e["a"][ta] += n2; e["b"][tb] += n2; v = E[ta ^ tb]; f = v["a"] >= n1; tile, pat, k = np.where(f, v["a"], v["b"]), np.where(f, v["b"], v["a"]), np.where(f, v["k"], -v["k"])   # num[patch] - num[cube]
oi = np.argsort(o, kind="stable"); st = np.searchsorted(o[oi], np.arange(n1 + 1)); cnt = np.diff(st)[pat]; rep = np.repeat(np.arange(len(v)), cnt); at = oi[np.repeat(st[pat], cnt) + np.arange(len(rep)) - np.repeat(np.cumsum(cnt) - cnt, cnt)]; V = np.zeros(len(rep), LK); V["a"], V["b"], V["k"], V["w"] = tile[rep] + n2, w[at] + n1, k[rep], v["w"][rep] * x[at] / cells[pat[rep]]; V = V[V["w"] > 1e-5 * v["w"].max()] if len(v) else V   # packed votes: no links to the cubes
X = np.zeros(len(M), LK); X["a"], X["b"], X["w"] = o, w + n1, XW * x; l = L2.copy(); l["a"] += n1; l["b"] += n1; A = np.concatenate([e, l, X, V]); num = np.concatenate([c[:n1], c[par], c[n1:]]).astype("i4")
with open(f"{O}/{K}.g", "wb") as f: f.write(b"uwv1 %d %d\n" % (len(num), len(A))); num.tofile(f); A.tofile(f)
np.concatenate([S[:n1], s2, S[n1:]]).astype("i4").tofile(f"{O}/{K}.s"); [os.path.lexists(f"{O}/{k}.{e}") and os.remove(f"{O}/{k}.{e}") for k in (K - 1, K, K + 1) for e in ("n", "mid.npz", "num.npz", "fib.npy")]
print(json.dumps(dict(slab=K, shift=SH, old=n1, new=n2, cubes=nt, links_old=len(E), links_new=len(L2), votes_new=len(V), shared=len(M), turned=float(m.mean()), weight=dict(old=float(E["w"].sum()), new=float(L2["w"].sum()), votes_old=float(v["w"].sum()), votes_new=float(V["w"].sum()), shared=float(X["w"].sum())))))
