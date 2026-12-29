"""windows.py PARTS TRANSFORMS REG OUT N [SEED]: the 2.4 um net's windows on ATLAS-30K's patches (docs/labels.md), a line each: Z Y X SIDE SCAN/0 - UM LABELS a00..a23, and OUT.scans, where each scan comes from.
PARTS: the patch table's small columns (tools/atlas/meta.py); TRANSFORMS: vctomo-align's transforms/; REG: the team's registrations (0172v.json). By scroll, not by area: every papyrus gets the same number until its ground is used once, what is left is shared evenly.
A window's middle lies on a patch's middle, moved at random by up to half a window along each axis, the patch seen least so far first. No window within 2.5 mm of a held-back box, none that reaches a barred z of the scan it is read from or of the patches' own (data/reserved.tsv); a scan that is not in that file is refused.
PASS=XYZ (tools/atlas/xyz.py's vertices): the whole pass as well, OUT.pass: OUT's windows first and in their order, then as many more as it takes until each papyrus' ground (its vertices, one in 12 along both ways) is seen once, up to GOAL (.98) of what can be reached. Each of these takes the patch with the most unseen ground and, of 24 places drawn at random, the one that sees most of what no window has seen. In the file every papyrus' rest is spread evenly, so that a run that ends early has seen the same share of each. OUT.pass.tsv: windows and share seen.
Scrolls that are held back whole and Paris 4 give none."""
import collections, glob, json, os, re, sys
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H + "/..", H]
from reserved import table; from tps import Reg
W = 1024 * 2.4; SIDE = lambda um: int(int(np.ceil(1024 * 2.4 / um * np.exp(.06) + 8 + 15)) // 16 * 16) + 64
WHOLE = {"PHerc0306B", "PHerc0343", "PHerc1451", "PHerc0332", "PHercParis3", "PHercParis4"}
HOLD = {"PHerc0814": ["holdout-0814.tsv"], "PHerc1667": ["holdout-1667.tsv"], "PHerc0139": ["holdout-pherc0139-w.tsv"], "PHerc0172": ["holdout-pherc0172-s17.tsv", "holdout-pherc0172-s45.tsv"]}
D = H + "/../../data/"; RES = table(D + "reserved.tsv"); S3 = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"; PACK = "-fast-q1-c64-v0.3.2.vcd3d.zarr"
sid = lambda v: re.match(r"20\d{12}", v)[0]
def boxes(s): return np.array([[float(v) for v in l.split()[:6]] for f in HOLD.get(s, []) for l in open(D + f) if l.strip() and l[0] != "#"]).reshape(-1, 6)
def load(P): return pa.concat_tables([pq.read_table(f"{P}/{i}.parquet") for i in range(59)]).to_pylist()
def main():
    P, TR, REG, OUT, N = sys.argv[1:6]; N = int(N); rng = np.random.default_rng(int(sys.argv[6]) if len(sys.argv) > 6 else 1); sys.path.insert(0, os.path.dirname(os.path.abspath(TR.rstrip("/")))); import align; from shapes import shape
    S = collections.defaultdict(list); [S[t["scroll"]].append(t) for t in load(P) if t["scroll"] not in WHOLE]; G = np.stack(np.meshgrid(*[np.linspace(-128, 128, 3)] * 3, indexing="ij"), -1).reshape(-1, 3); X = np.c_[G, np.ones(27)]; J = {}; src = []
    for s, v in sorted(S.items()):
        vol = v[0]["scan"].rstrip("/").split("/")[-2]; um = v[0]["voxel_um"]; um = round(um, 3); lv = v[0]["scan_level"]; own = sid(vol); vt = glob.glob(f"{TR}/{s}/*-to-{own}/transform.json"); new = vol; kind = "own"; U = um
        if s == "PHerc0172": kind, new = "reg", "20261206143101-7.910um-53keV-vctomo-pag80-masked.zarr"; r = Reg(REG + "/0172v.json"); f = lambda x: r.inv(x[:, ::-1])[:, ::-1]
        elif vt: t = align.Transform(vt[0]); f = lambda x: t(x[:, ::-1])[:, ::-1]; kind = "vct"; new = sid(os.path.basename(os.path.dirname(vt[0]))) + vol[14:].replace("-masked", "-vctomo-pag1000-masked")
        elif lv == 2: kind = "own4"; U = um / 4; f = lambda x: 4 * x + 1.5
        else: f = lambda x: x
        for q in (own, sid(new)):
            if q not in RES or RES[q][0] != s: raise SystemExit(f"{s} {q}: not in reserved.tsv")
        ob, nb = RES[own][1], RES[sid(new)][1]
        c = np.array([t["centre_xyz"] for t in v], float)[:, ::-1]; h = .5 * W / um; hold = boxes(s); sh = shape(s, new)
        Y = np.concatenate([f((G[None] + q[:, None]).reshape(-1, 3)) for q in np.array_split(c, max(1, len(c) // 200))]).reshape(len(c), 27, 3); A = np.stack([np.linalg.lstsq(X, y, rcond=None)[0] for y in Y]); A[:, 3] -= np.einsum("nk,nkj->nj", c, A[:, :3]); A = A.transpose(0, 2, 1)
        J[s] = dict(c=c, h=h, um=um, U=U, A=A, hold=hold, ob=ob, nb=nb, sh=sh, lo=np.array([t["box_min_xyz"] for t in v], float)[:, ::-1], hi=np.array([t["box_max_xyz"] for t in v], float)[:, ::-1], a=np.array([t["area_cm2"] for t in v]), new=new, lab=f"atlas-{s.lower()}", seen=np.zeros(len(c)), dead=np.zeros(len(c), bool), w=[], t=v, ids=[t["id"] for t in v])
        J[s]["src"] = f"https://dl.ash2txt.org/community-uploads/forrest/volcomp/{s}/volumes/{new}/0  (volcomp q 1)" if s == "PHerc1756p" else S3 + f"{s}/volumes/{new.replace('.zarr', PACK)}/0  (packed: the plain scan voxel for voxel)"
    def place(j, i, m):
        """corner, side and matrix of the window with its middle at m on patch i, or None where it may not lie"""
        h, d = j["h"], SIDE(j["U"])
        if j["ob"] is not None and m[0] + h * 1.07 + 40 >= j["ob"]: return None
        if len(j["hold"]) and ((m - h * 1.07 - 2500 / j["um"] - 40 < j["hold"][:, 3:]) & (m + h * 1.07 + 2500 / j["um"] + 40 > j["hold"][:, :3])).all(1).any(): return None
        A = j["A"][i]; o = np.floor((A[:, :3] @ m + A[:, 3] - d / 2) / 2).astype(int) * 2; top = np.array(j["sh"]); top[0] = min(top[0], j["nb"]) if j["nb"] is not None else top[0]
        if (o < 0).any() or (o + d > top).any(): return None
        B = np.linalg.inv(A[:, :3]); return o, d, np.c_[B, -B @ A[:, 3]]
    def step(s):
        j = J[s]; c, h = j["c"], j["h"]
        while True:
            live = np.nonzero(~j["dead"])[0]
            if not len(live): return False
            i = live[np.argmin(j["seen"][live] + 1e-6 * rng.random(len(live)))]
            for t in range(40):
                m = c[i] + rng.uniform(-h, h, 3) * (1 if t < 30 else .4)
                q = place(j, i, m)
                if q is None: continue
                o, d, M = q; k = np.clip(np.minimum(j["hi"], m + h) - np.maximum(j["lo"], m - h), 0, None) / np.maximum(j["hi"] - j["lo"], 1); r = k.prod(1); j["seen"] += r; j["w"].append((o, d, M, i)); j.setdefault("m", []).append(m); j.setdefault("cm2", []).append(float((r * j["a"]).sum())); return True
            j["dead"][i] = True
    SP = int(os.environ.get("SPARE", "0")); done = 0; open_ = set(J)   # SPARE=N: N windows more, spread evenly, into OUT.spare: for windows whose ground turns out to hold no labels
    for phase in (1, 2, 3):   # each papyrus once, then evenly, then the spares
        if phase == 3: cut = {s: len(J[s]["w"]) for s in J}; N += SP
        while done < N and open_:
            for s in sorted(open_):
                if done >= N: break
                if phase == 1 and len(J[s]["w"]) and np.minimum(J[s]["seen"], 1)[~J[s]["dead"]].mean() >= .8: open_.discard(s); continue
                if step(s): done += 1
                else: open_.discard(s)
        open_ = set(s for s in J if not J[s]["dead"].all())
    L = []; E = []
    for s, j in sorted(J.items()):
        n = len(j["w"]); hit = (j["seen"] > .1).sum(); print(f"{s:11s} {len(j['c']):5d} patches {j['a'].sum():6.1f} cm2; {n:4d} windows of {np.mean(j['cm2']) if n else 0:.3f} cm2, patches touched {hit} ({hit / len(j['c']):.2f}), ground seen {np.minimum(j['seen'], 1) @ j['a']:.1f} cm2; out of reach {j['dead'].sum()}; {j['new'][:14]} at {j['U']:.3f}"); src.append(f"{j['new']}/0\t{j['src']}")
        L += [" ".join([*map(str, o), str(d), f"/root/scans/{j['new']}/0", "-", "%g" % round(j["U"], 3), f"/root/lab/set/{j['lab']}.zarr", *("%.9g" % v for v in M.ravel())]) for o, d, M, i in j["w"]]; E += L[len(L) - n + cut[s]:]; del L[len(L) - n + cut[s]:]
    a = sum(j["a"].sum() for j in J.values()); g = sum(np.minimum(j["seen"], 1) @ j["a"] for j in J.values()); print(f"ALL {len(L)} windows, {len(J)} papyri, {sum((j['seen'] > .1).sum() for j in J.values())} of {sum(len(j['c']) for j in J.values())} patches touched, {g:.0f} of {a:.0f} cm2 seen; to see every patch once at this rate {sum(j['a'].sum() / max(np.mean(j['cm2']), 1e-9) for j in J.values() if j['w']):.0f} windows")
    L = [L[i] for i in rng.permutation(len(L))]; open(OUT, "w", newline="\n").write("\n".join(L) + "\n"); E and open(OUT + ".spare", "w", newline="\n").write("\n".join(E[i] for i in rng.permutation(len(E))) + "\n"); open(OUT + ".scans", "w", newline="\n").write("\n".join(src) + "\n")
    if os.environ.get("PASS"): whole(J, OUT, L, place, os.environ["PASS"], float(os.environ.get("GOAL", ".98")))
def line(j, w): o, d, M, i = w; return " ".join([*map(str, o), str(d), f"/root/scans/{j['new']}/0", "-", "%g" % round(j["U"], 3), f"/root/lab/set/{j['lab']}.zarr", *("%.9g" % v for v in M.ravel())])
def whole(J, OUT, L, place, XYZ, goal):
    from patch import Store
    st = Store(XYZ); r = np.random.default_rng(7); at = {k: n for n, k in enumerate(L)}; rest = []; tab = ["scroll\twindows of the list\twindows more\tground seen by the list\tground seen by all\tground no window may see\twindows more until half, .8, .9, .95 are seen"]
    for s, j in sorted(J.items()):
        P = [st(t["file"], t["row"])[6::12, 6::12].reshape(-1, 3) for t in j["t"]]; P = [p[np.isfinite(p[:, 0])] for p in P]; n = np.array([max(1, len(p)) for p in P]); wt = j["a"] / n; Q = np.concatenate(P); I = np.repeat(np.arange(len(P)), [len(p) for p in P]); e = np.r_[0, np.cumsum([len(p) for p in P])]; seen = np.zeros(len(Q), bool); h = j["h"]; lo, hi = j["lo"], j["hi"]
        def inside(m): q = np.nonzero(((hi > m - h) & (lo < m + h)).all(1))[0]; k = np.concatenate([np.arange(e[i], e[i + 1]) for i in q]) if len(q) else np.zeros(0, int); return k[(np.abs(Q[k] - m) < h).all(1)]
        k0 = sum(line(j, w) in at for w in j["w"])
        for w, m in zip(j["w"], j["m"]):
            if line(j, w) in at: seen[inside(m)] = True
        full = wt[I].sum(); s0 = wt[I][seen].sum(); left = np.bincount(I, ~seen * wt[I], len(P)); W_ = []; mark = {}; tries = np.zeros(len(P), int)
        while True:
            v = np.where(tries < 6, left, 0); i = int(np.argmax(v))
            if v[i] <= wt[i] / 2 or wt[I][seen].sum() >= goal * full: break
            q = np.arange(e[i], e[i + 1]); q = q[~seen[q]]; best = None
            for _ in range(24):
                m = Q[q[r.integers(len(q))]] + r.uniform(-h, h, 3) * .95; w = place(j, i, m)
                if w is None: continue
                k = inside(m); k = k[~seen[k]]; g = wt[I[k]].sum()
                if best is None or g > best[0]: best = g, k, w
            if best is None or best[0] <= 0: tries[i] += 1; continue
            seen[best[1]] = True; left -= np.bincount(I[best[1]], wt[I[best[1]]], len(P)); W_.append((*best[2], i)); u = wt[I][seen].sum() / full; mark.update({g: len(W_) for g in (.5, .8, .9, .95) if u >= g and g not in mark})
        W_ = [W_[i] for i in np.argsort(np.arange(len(W_)) // max(1, len(W_) // 8) + r.random(len(W_)) * 1.5)]; rest += [((k + r.random()) / len(W_), line(j, w)) for k, w in enumerate(W_)]; dead = left[tries >= 6].sum()
        tab.append(f"{s}\t{k0}\t{len(W_)}\t{s0 / full:.3f}\t{wt[I][seen].sum() / full:.3f}\t{dead / full:.3f}\t{' '.join(str(mark.get(g, 0)) for g in (.5, .8, .9, .95))}"); print(tab[-1], flush=True)
    rest = [l for _, l in sorted(rest)]; open(OUT + ".pass", "w", newline="\n").write("\n".join(L + rest) + "\n"); open(OUT + ".pass.tsv", "w", newline="\n").write("\n".join(tab) + "\n"); print(f"PASS {len(L)} + {len(rest)} = {len(L) + len(rest)} windows")
if __name__ == "__main__": main()
