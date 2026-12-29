# coarse.py OUT FILE.npz: a coarse z and grade table of a public strip, and FILE.json: its doubtful ground in cm2, whole and by metres from the core
import numpy as np, sys, os, json, io, re, urllib.request
O, F = sys.argv[1:3]; X = np.load(O + ".xyz.npy", mmap_mode="r"); L = lambda e: np.load(f"{O}.{e}.npy", mmap_mode="r") if os.path.exists(f"{O}.{e}.npy") else None; g = L("g"); h, w = g.shape
np.savez_compressed(F, z=(np.asarray(X[::16, ::64, 0]) * 2 - .5).astype("f4"), g=np.asarray(g[::8, ::8]), hw=np.array([h, w]))
S = re.search(r"([0-9]{4}[A-Z]?)\.c\.npz", F)[1]; seg = {"0139": "max-unroll-20261228-vctomo", "1667": "max-unroll-20261227", "0191": "max-unroll-20261228-vctomo", "0826": "max-unroll-20261228", "0257": "max-unroll-20261228-vctomo", "0814": "max-unroll-20261228-vctomo", "0813": "max-unroll-20261228-vctomo", "0125": "max-unroll-20261228-vctomo", "1545": "max-unroll-20261228", "1203": "max-unroll-20261228-vctomo", "0358": "max-unroll-20261227-vctomo", "0211": "max-unroll-20261227-vctomo", "1447": "max-unroll-20261227-vctomo", "1451": "max-unroll-20261228", "0175A": "max-unroll-20261228", "0306B": "max-unroll-20261228-vctomo", "0841": "max-unroll-20261228", "1218": "max-unroll-20261227-vctomo"}[S]
U = f"https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHerc{S}/segments/{seg}/"; um = json.loads(urllib.request.urlopen(U + "strip.json", timeout=60).read())["um"]; air = L("air"); wall = None
if air is None:
    try: q = np.load(io.BytesIO(urllib.request.urlopen(U + "wall.npz", timeout=120).read())); print(S, "wall.npz", {k: q[k].shape for k in q.files}); u = lambda a: a if a.shape == (h, w) else np.unpackbits(a, axis=1)[:, :w]; air = u(q["air"]) if "air" in q.files else None; wall = u(q["wall"])
    except Exception as e: print(S, "no wall.npz", e)
kind, two, sup, sure, held, jump, ct = [L(e) for e in ("kind", "two", "sup", "sure", "held", "jump", "ct")]; a = (8e-3 * um) ** 2 / 100; m = int(round(100 / (8e-4 * um))); R = []
for i in range(0, w, m):
    s = slice(i, i + m); G = np.asarray(g[:, s]); A = np.asarray(air[:, s]) > 0 if air is not None else np.zeros(G.shape, bool); A = A | (np.asarray(wall[:, s]) > 0) if wall is not None else A; n = lambda q: round(float(q.sum()) * a, 1); b = G == 1; k = G >= 2; d = dict(m=i // m, trusted=n(G == 3), likely=n(G == 2), bridged=n(b), bridged_air=n(b & A), known_air=n(k & A))
    if kind is not None: K = np.asarray(kind[:, s]); [d.__setitem__(f"bridged_kind{v}", n(b & ~A & (K == v))) for v in range(0, 5)]
    if two is not None: T = np.asarray(two[:, s]) > 0; d.update(red=n(T & k & ~A), red_trusted=n(T & (G == 3) & ~A), red_likely=n(T & (G == 2) & ~A))
    if sure is not None: d["likely_sure"] = n((G == 2) & (np.asarray(sure[:, s]) > 0))
    if held is not None: Q = np.asarray(held[:, s]); d.update(known_held=n(k & (Q >= 95)), known_loose=n(k & (Q < 95)), known_loose50=n(k & (Q < 50)))
    if jump is not None: d["known_jump"] = n(k & (np.asarray(jump[:, s]) > 0))
    if ct is not None: d["known_dark"] = n(k & ~A & (np.asarray(ct[:, s]) < 60))
    R.append(d)
T = {k: round(sum(r.get(k, 0) for r in R), 1) for k in R[0] if k != "m"}; T["layers"] = [e for e in ("air", "kind", "two", "sup", "sure", "held", "jump", "ct", "grit", "hold") if L(e) is not None]; json.dump(dict(id=S, um=um, shape=[h, w], whole=T, metres=R), open(F.replace(".c.npz", ".f.json"), "w")); print(S, T)
