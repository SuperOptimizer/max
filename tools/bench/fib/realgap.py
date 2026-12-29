"""realgap.py THIN.npz GAPS.json LINES OUT.json [cut N] [places PLACES.json] [read R] [lines M] [cols LO,HI] [rims true] [again OLD.json ways OUT.npz]: what traced H fibres say about the gaps of PHerc0358's strip (docs/fibre.md, section 3)
THIN: the laid strip, thinned (row, column, zyx_quarter_voxels, turn, grade, two); GAPS: the gaps as drawn, or with `cut N`: N gaps cut into known ground instead, with the widths of those gaps; LINES: an .afv file, or an .npz with pts z y x (6 voxels apart), off
places: lines lie in one .npz a place (LINES holds {} for its name); each place's own gap is read, or with `cut N`: N gaps inside each place. THIN may be the packed crop (.xz)
read R: a line across has a vote once R points (6 voxels apart; else 18) in a row of 18 lie on known ground, .8 of them on one sheet; lines M: a bundle speaks with M lines (else 5), all but one of every five agreeing
rims true: the gap's two ends as its width says, from the strip's own nodes; the list's rims take in lone specks of known ground inside the gap, so theirs lie much nearer together. Gaps whose true ends do not lie 1.5 mm inside their place are left out
again OLD.json ways OUT.npz: of the cut gaps read in OLD.json, those where the bundle speaks and gives the strip's number, at most 4 a place, once more; up to three lines each, from rim to rim, go into OUT.npz (longways.py makes tools/wind's judge over 4 to 9 mm of it)
A gap's record: near-rim lines, lines across, their votes from either side at three places a rim. A vote is the sheet a line comes out on, counted from the strip's own number for that side: 0, the strip is confirmed"""
import sys, json, sqlite3, numpy as np
from scipy.spatial import cKDTree
SF, GF, LF, OUT = sys.argv[1:5]; opt = dict(zip(sys.argv[5::2], sys.argv[6::2])); CUT = int(opt.get("cut", 0)); RD = int(opt.get("read", 0)); ML = int(opt.get("lines", 5)); LO, HI = (int(v) for v in opt.get("cols", "4700,127000").split(",")); PL = json.load(open(opt["places"])) if "places" in opt else None; W = 18; rng = np.random.default_rng(358)
J = json.load(open(GF));  
import strip; from strip import ang, wrap, sheets, MM; ND = 8 * strip.VX; strip.load(SF, J["centre_line_z_y_x"], LO, HI); X, T, GR, th, I, tree, ro, co = (getattr(strip, k) for k in ("X", "T", "GR", "th", "I", "tree", "ro", "co"))
class Lines:
    def __init__(s, f):
        s.db = None; s.c = {}
        if f.endswith(".npz"): F = np.load(f); s.P, s.off = F["pts"], F["off"]; s.t = cKDTree(s.P); s.id = np.repeat(np.arange(len(s.off) - 1), np.diff(s.off))
        else: s.db = sqlite3.connect(f"file:{f}?mode=ro&immutable=1", uri=True)
    def near(s, pts, r):   # H lines with a point within r of one of pts
        if s.db is None: return {int(i): s.P[s.off[i]:s.off[i + 1]].astype("f8") for i in np.unique(s.id[np.unique(np.concatenate(s.t.query_ball_point(pts, r)).astype(int))])}
        lo, hi = pts.min(0) - r, pts.max(0) + r; f = [i for i, in s.db.execute("select distinct b.fiber_id from block_bounds r join blocks b on b.id=r.id join fibers f on f.id=b.fiber_id where r.max_x>=? and r.min_x<=? and r.max_y>=? and r.min_y<=? and r.max_z>=? and r.min_z<=? and f.family like 'H%'", (lo[2], hi[2], lo[1], hi[1], lo[0], hi[0]))]; o = {}
        for i in f:
            if i not in s.c:
                b = [np.frombuffer(x, "<f8").reshape(-1, 3)[:, ::-1] for x, in s.db.execute("select points from blocks where fiber_id=? order by first_segment", (i,))]; p = np.concatenate([b[0]] + [q[1:] if np.allclose(q[0], a[-1]) else q for a, q in zip(b, b[1:])]); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; t = np.arange(0, l[-1], 6.); s.c[i] = np.stack([np.interp(t, l, p[:, k]) for k in range(3)], 1)
            o[i] = s.c[i]
        if len(s.c) > 60000: s.c.clear()
        return o
LN = Lines(LF) if PL is None else None
def rim(G): d = np.array(G["zyx"], "f8"); return d
def side(A, B, tA, a0, aA):   # lines from rim A over to rim B: for three places on A how many begin there, how many come across, their votes
    # A's own number: the one the list gives it (turn and angle add up to one number on a sheet), told closer by its nodes around. Until 27 December the nodes nearest to A gave it: at one real gap in four those lay on the next sheet
    base = tA + a0 + wrap(aA - a0); k = np.unique(np.concatenate(tree.query_ball_point(A, 60)).astype(int)); q = T[k] + a0 + wrap(th[k] - a0); q = q[abs(q - base) < .3]; base = np.median(q) if len(q) else base; mid = lambda R: R[len(R) // 2]; dr = mid(B) - mid(A); dr = dr / np.linalg.norm(dr); m = len(A) // 2; P = [i for i in sorted({max(m - 3, 0), m, min(m + 3, len(A) - 1)})]; rec = [dict(begin=0, across=0, votes=[], lost=[]) for _ in P]
    if not np.isfinite(base): return rec, base
    tb = cKDTree(B); ta = cKDTree(A)
    c1 = []; mA, mB = mid(A), mid(B)
    for q in LN.near(A[P], 2.5 * MM).values():
        if len(q) < W: continue
        d = np.linalg.norm(q[:, None] - A[P][None], axis=2).min(1); near = np.nonzero(d < 2.5 * MM + 60)[0]
        if len(near) >= W: u = np.unwrap(ang(q), period=1.); v = u[d.argmin()]; c1.append((q, near, u - np.rint(v - a0 - wrap(v - a0))))   # (turns gone round are counted from the near rim)
    if not c1: return rec, base
    cut = np.cumsum([len(c[1]) for c in c1])[:-1]; S1 = np.split(sheets(np.concatenate([q[n] for q, n, _ in c1]), np.concatenate([u[n] for _, n, u in c1]), a0, base), cut); c2 = []
    for (q, near, u), sn in zip(c1, S1):
        sa = np.full(len(q), np.nan); sa[near] = sn; on = np.convolve(sa == 0, np.ones(W), "valid") >= .8 * W; s = np.nonzero(on)[0]
        if not len(s): continue
        c = s + W // 2; da = np.linalg.norm(q[c][:, None] - A[P][None], axis=2); k = (((q[c] - mA) @ dr) <= .5 * MM) & (da.min(1) < 2.5 * MM); s, c, da = s[k], c[k], da[k]
        if not len(s): continue
        k = ta.query(q[c])[0].argmin(); s, da = s[k], da[k]; c = c[k]; fw = (q[min(s + W + 3, len(q) - 1)] - q[max(s - 3, 0)]) @ dr > 0; pl = [j for j in range(len(P)) if da[j] < 2.5 * MM]
        far = np.nonzero(((q - mB) @ dr >= -.5 * MM) & ((np.arange(len(q)) > s) == fw))[0]; far = far[tb.query(q[far])[0] < 3 * MM] if len(far) else far; c2.append((q, u, far if fw else far[::-1], pl, c))
    if not c2: return rec, base
    cut = np.cumsum([len(c[2]) for c in c2])[:-1]; S2 = np.split(sheets(np.concatenate([c[0][c[2]] for c in c2]), np.concatenate([c[1][c[2]] for c in c2]), a0, base), cut)
    for (q, u, far, pl, c0), sf in zip(c2, S2):
        vote = None
        for a in range(max(len(far) - W + 1, 1 if RD else 0)):
            w = sf[a:a + W]; w = w[np.isfinite(w)]; need = RD or .8 * W
            if len(w) < need: continue
            v, n = np.unique(w, return_counts=True)
            if n.max() >= (.8 * len(w) if RD else .8 * W): vote = int(v[n.argmax()]); break
        known = np.isfinite(sf); lost = None if vote is not None or not len(far) else "ends" if len(far) < W else "off" if not known.any() else "patchy" if max(known[a:a + W].sum() for a in range(len(far) - W + 1)) < .8 * W else "mixed"   # why a line across has no vote: it ends within 1 mm; runs on no known sheet; on known ground only in bits; on more than one sheet
        for j in pl:
            if lost: rec[j]["lost"].append(lost)
            rec[j]["begin"] += 1; rec[j]["across"] += len(far) > 0
            if vote is not None: rec[j]["votes"].append(vote)
            if vote == 0 and "ways" in opt: e = far[min(a + W // 2, len(far) - 1)]; rec[j].setdefault("ways", []).append(q[c0:e + 1] if e > c0 else q[e:c0 + 1][::-1])
    return rec, base
def verdict(g):   # places that speak: five votes and more, .8 of them one number; the far side's number against the strip's, from either side
    v = []
    for s, k in ((1, "there"), (-1, "back")):
        for p in g[k]:
            if len(p["votes"]) >= ML:
                u, c = np.unique(p["votes"], return_counts=True)
                if c.max() >= (.8 * len(p["votes"]) if ML == 5 else len(p["votes"]) - len(p["votes"]) // 5): v.append(s * int(u[c.argmax()]))
    return None if not v or len(set(v)) > 1 else v[0]
GAPS = [g for g in J["gaps"] if g["way"] == "along" and LO <= g["column"] < HI] if PL is None else [dict(J["gaps"][p["gap"]], place=p["name"]) for p in PL]
if "rims" in opt:
    box = {p["name"]: (np.array(p["origin"]) + 1.5 * MM, np.array(p["origin"]) + np.array(p["size"]) - 1.5 * MM) for p in PL}; o = []; nd = 0
    for g in GAPS:
        w = g["gap_mm"] / ND; a, b = g["column"] - w / 2, g["column"] + w / 2; S = [[], []]
        for d in range(-40, 41, 10):
            k = int(round((g["row"] + d) / 4))
            if not 0 <= k < len(I): continue
            c0, c1 = max(int((a - 27) // 4), 0), int(round(a / 4)); e0, e1 = int(round(b / 4)), int((b + 27) // 4) + 2; i = np.nonzero(I[k, c0:c1 + 1] >= 0)[0]; j = np.nonzero(I[k, e0:e1] >= 0)[0]
            if len(i) and len(j): S[0].append(I[k, c0 + i[-1]]); S[1].append(I[k, e0 + j[0]])
        m = len(S[0]) // 2; lo, hi = box[g["place"]]
        if len(S[0]) < 5 or not all(((X[q[m]] >= lo) & (X[q[m]] < hi)).all() for q in S): nd += 1; continue
        o.append(dict(g, sides=[dict(turn=float(T[q[m]]), grade=int(GR[q[m]]), angle=float(th[q[m]] * 360), zyx=X[q].tolist()) for q in S]))
    GAPS = o; D = np.array([np.linalg.norm(np.subtract(*[s["zyx"][len(s["zyx"]) // 2] for s in g["sides"]])) for g in GAPS]) * strip.VX; print(nd, "gaps left out;", len(GAPS), "with their true ends, apart in space, mm:", np.percentile(D, [5, 25, 50, 75, 95]).round(1) if len(D) else "", flush=True)
if "again" in opt:
    q = [g for g in json.load(open(opt["again"])) if verdict(g) == 0]; pn = {p["name"] for p in PL}; q = [g for g in q if g["place"] in pn]; GAPS = []
    for p in sorted({g["place"] for g in q}):
        h = [g for g in q if g["place"] == p]
        for i in sorted(rng.permutation(len(h))[:4]):
            g = h[i]; r, c, w = g["row"] // 4, g["column"] // 4, int(round(g["gap_mm"] / (4 * ND))); GAPS.append(dict(way="along", gap_mm=g["gap_mm"], number_by="known", row=g["row"], column=g["column"], place=p, sides=[dict(turn=float(T[I[r, cc]]), grade=int(GR[I[r, cc]]), angle=float(th[I[r, cc]] * 360), zyx=X[(k := I[r + np.round(np.arange(-4, 5) * 2.5).astype(int), cc])[k >= 0]].tolist()) for cc in (c, c + w)]))
elif CUT:   # as wide as a drawn gap, all known between, the rims' nodes .75 mm apart
    wd = np.array([g["gap_mm"] for g in GAPS]); full = I >= 0; cs = np.c_[np.zeros(len(I), "i4"), np.cumsum(full, 1)]; o = []
    if PL is not None:   # inside each place, 1.5 mm from its faces, no two on one place of the strip
        for p in PL:
            a = np.array(p["origin"]) + 1.5 * MM; e = np.array(p["origin"]) + np.array(p["size"]) - 1.5 * MM; h = ((X >= a) & (X < e)).all(1); hn = np.nonzero(h)[0]; got = []
            for _ in range(4000):
                if len(got) == CUT or not len(hn): break
                k0 = rng.choice(hn); r, c = ro[k0], co[k0]; w = int(round(rng.choice(wd) / (4 * ND)))
                if not (12 <= r < len(I) - 12 and c + w + 1 < I.shape[1]) or cs[r, c + w + 1] - cs[r, c] < w + 1 or not h[I[r, c + w]] or any(abs(r - y) < 20 and abs(c - x) < 20 for y, x in got): continue
                S = [dict(turn=float(T[I[r, cc]]), grade=int(GR[I[r, cc]]), angle=float(th[I[r, cc]] * 360), zyx=X[(k := I[r + np.round(np.arange(-4, 5) * 2.5).astype(int), cc])[k >= 0]].tolist()) for cc in (c, c + w)]
                if min(len(s["zyx"]) for s in S) >= 5: got.append((r, c)); o.append(dict(way="along", gap_mm=w * 4 * ND, number_by="known", row=int(r * 4), column=int(c * 4), sides=S, place=p["name"]))
    while PL is None and len(o) < CUT:
        w = int(round(rng.choice(wd) / (4 * ND))); r = rng.integers(12, len(I) - 12); c = rng.integers(max(LO // 4, 25), I.shape[1] - w - 2)
        if cs[r, c + w + 1] - cs[r, c] < w + 1: continue
        S = []
        for cc in (c, c + w): k = I[r + np.round(np.arange(-4, 5) * 2.5).astype(int), cc]; k = k[k >= 0]; S.append(dict(turn=float(T[I[r, cc]]), grade=int(GR[I[r, cc]]), angle=float(th[I[r, cc]] * 360), zyx=X[k].tolist()))
        if min(len(s["zyx"]) for s in S) >= 5: o.append(dict(way="along", gap_mm=w * 4 * ND, number_by="known", row=int(r * 4), column=int(c * 4), sides=S))
    GAPS = o
if "part" in opt: k, n = map(int, opt["part"].split("/")); u = sorted({g["place"] for g in GAPS}); GAPS = [g for g in GAPS if u.index(g["place"]) % n == k]   # (the same gaps are drawn, a part of the places is read; twonets.py puts the parts together)
if not GAPS: sys.exit("no gaps")
out = []
was = None
for n, g in enumerate(GAPS):
    if PL is not None and g["place"] != was: was = g["place"]; LN = Lines(LF.replace("{}", was))
    A, B = (rim(s) for s in g["sides"]); a0 = float(wrap(ang(A[len(A) // 2])[0] - (g["sides"][1]["turn"] - g["sides"][0]["turn"]) / 2)); f, bA = side(A, B, g["sides"][0]["turn"], a0, g["sides"][0]["angle"] / 360); b, bB = side(B, A, g["sides"][1]["turn"], a0, g["sides"][1]["angle"] / 360); out.append(dict(i=n, place=g.get("place"), row=g["row"], column=g["column"], gap_mm=g["gap_mm"], number_by=g["number_by"], grades=[s["grade"] for s in g["sides"]], z=float(A[:, 0].mean()), apart=float(bB - bA), there=f, back=b))
    if n % 50 == 49: print(n + 1, "gaps", flush=True)
if "ways" in opt:   # a gap's lines: of the place where most say the strip's number the three nearest to the middle of the bundle; and three steps from the strip's sheet to the next one, to see what a net counts for a turn
    Q = [[], [], [], [], []]; me = []
    for g, s in zip(out, GAPS):
        L = max((p.pop("ways", []) for k in ("there", "back") for p in g[k]), key=len)
        if verdict(g) != 0 or not L: continue
        m = np.array([l[len(l) // 2] for l in L]); L = [L[i] for i in np.linalg.norm(m - np.median(m, 0), axis=1).argsort()[:3]]; R = []; c0, c1 = g["column"] // 4, g["column"] // 4 + int(round(g["gap_mm"] / (4 * ND)))
        for c in (c0, (c0 + c1) // 2, c1):
            k = I[g["row"] // 4, c]; i = np.array(tree.query_ball_point(X[k], 60)); d = np.abs(T[i] + wrap(th[i] - th[k]) - T[k]); i = i[(d > .9) & (d < 1.1)]
            if len(i): R.append((X[k], X[i[np.linalg.norm(X[i] - X[k], axis=1).argmin()]]))
        if not R: continue
        n = len(me); me.append(g); Q[0] += [l.astype("f4") for l in L]; Q[1] += [len(l) for l in L]; Q[2] += [n] * len(L); Q[3] += R; Q[4] += [n] * len(R)
    np.savez_compressed(opt["ways"], P=np.concatenate(Q[0]), off=np.r_[0, np.cumsum(Q[1])], gap=np.array(Q[2]), R=np.array(Q[3], "f4"), rgap=np.array(Q[4]), place=np.array([g["place"] for g in me]), gap_mm=np.array([g["gap_mm"] for g in me]), row=np.array([g["row"] for g in me]), column=np.array([g["column"] for g in me]), grade=np.array([g["grades"] for g in me]), lines=np.array([max(len(p["votes"]) for k in ("there", "back") for p in g[k]) for g in me])); print(len(me), "gaps with", len(Q[1]), "lines from rim to rim")
json.dump([dict(g, there=[{k: v for k, v in p.items() if k != "ways"} for p in g["there"]], back=[{k: v for k, v in p.items() if k != "ways"} for p in g["back"]]) for g in out], open(OUT, "w"))
ju = [g for g in out if g["number_by"] != "turns"]; V = [verdict(g) for g in ju]; sp = [v for v in V if v is not None]; k = len(sp); r = sum(v == 0 for v in sp); se = np.sqrt(max(r * (k - r), 1) / max(k, 1) ** 3); best = lambda g, q: max((len(p["votes"]) if q == "votes" else p[q]) for s in ("there", "back") for p in g[s])
print(f"{len(out)} gaps, {len(ju)} with a number that judges; the two rims' numbers differ by {np.percentile([g['apart'] for g in out], [2, 50, 98]).round(3)}\nspoken on: {k} ({k / max(len(ju), 1):.3f}); the strip's number: {r} of {k} = {r / max(k, 1):.3f} +- {se:.3f}; another: {sorted(v for v in sp if v)}")
one = np.concatenate([p["votes"] for g in ju for p in g["there"][len(g["there"]) // 2:][:1]] or [[]]); print(f"one line (middle place, there): {len(one)} votes, {np.mean(one == 0) if len(one) else 0:.3f} the strip's number")
for q, t in (("begin", "lines begin on the rim's sheet"), ("across", "lines run to the far rim"), ("votes", "lines run to known ground there")): m = np.array([best(g, q) for g in out]); print(f"at the best place {t}: none {np.mean(m == 0):.3f}, five and more {np.mean(m >= 5):.3f}, middle {np.median(m):.0f}")
for n in (5, 4, 3): print(f"H lines from rim to rim, {n} and more: {np.mean([best(g, 'across') >= n for g in out]):.3f}; read on known ground there: {np.mean([best(g, 'votes') >= n for g in out]):.3f}")
al = [x for g in out for k in ("there", "back") for p in g[k] for x in p["lost"]]; na = sum(p["across"] for g in out for k in ("there", "back") for p in g[k]); print(f"of {na} lines across: read {1 - len(al) / max(na, 1):.3f}, " + ", ".join(f"{k} {al.count(k) / max(na, 1):.3f}" for k in ("ends", "off", "patchy", "mixed")))
