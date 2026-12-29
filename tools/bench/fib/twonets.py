"""twonets.py DIR OUT [--sets t,u] [--old jv] [--new new-jv] [--jobs 4] [--parts 8: the cut gaps read so many places' shares at a time]: the damaged-crop test judged (docs/fibre.md, "its rule"): the old net's lines beside the new one's, gap by gap
DIR: SET-strip.xz/.json, SET-gaps.json, SET-places.json (the 80 and 40 gaps the rule is about), SET-more.json (the others that fit in the boxes), OLD/loose/NAME.npz and NEW/loose/NAME.npz (fresh.py). The easier rule: read 6 lines 3 rims true
Said: spoken on, right where spoken, of the real gaps; the same of 20 gaps a place cut into known ground; new less old, places drawn anew. Then slip.py's shares, and the rule's four clauses. A place without both nets' lines counts in neither"""
import json, os, subprocess, sys, time, numpy as np
a = sys.argv; D, OUT = a[1:3]; o = lambda k, d: a[a.index(k) + 1] if k in a else d; H = os.path.dirname(os.path.abspath(__file__)); N = dict(old=o("--old", "jv"), new=o("--new", "new-jv")); SET = {"t": ("PHerc0358", "9.362", "700,105000"), "u": ("PHerc1447", "8.64", "700,107000")}; S = {k: SET.get(k, SET["t"]) for k in o("--sets", "t,u").split(",")}; PT = int(o("--parts", 8))
os.makedirs(OUT, exist_ok=True); J = []; READ = ["read", "6", "lines", "3"]; env = lambda s: dict(os.environ, UM=S[s][1], COLS=S[s][2], OPENBLAS_NUM_THREADS="1")
for s in S:
    P = json.load(open(f"{D}/{s}-places.json")); ok = [p for p in P if all(os.path.exists(f"{D}/{d}/loose/{p['name']}.npz") for d in N.values())]; nm = {p["name"] for p in ok}; M = [p for p in json.load(open(f"{D}/{s}-more.json")) if p["name"] in nm]; print(S[s][0], len(P), "places,", len(ok), "with both nets' lines;", len(M), "gaps in all in them")
    json.dump(ok, open(f"{OUT}/{s}-own.json", "w")); json.dump(M, open(f"{OUT}/{s}-all.json", "w"))
    for n, d in N.items():
        for k, x, pl in (("own", ["rims", "true"], "own"), ("all", ["rims", "true"], "all"), *((f"cut.{i}", ["cut", "20", "part", f"{i}/{PT}"], "own") for i in range(PT) if not os.path.exists(f"{OUT}/{s}-{n}-cut.done"))): J.append((s, f"{OUT}/{s}-{n}-{k}", ["realgap.py", f"{D}/{s}-strip.xz", f"{D}/{s}-gaps.json", f"{D}/{d}/loose/{{}}.npz", f"{OUT}/{s}-{n}-{k}.json", "places", f"{OUT}/{s}-{pl}.json", "cols", S[s][2], *READ, *x]))
        J.append((s, f"{OUT}/{s}-{n}-slip", ["slip.py", f"{D}/{s}-strip.xz", f"{D}/{s}-gaps.json", *(f"{D}/{d}/loose/{p['name']}.npz" for p in ok), f"--json={OUT}/{s}-{n}-slip.json"]))
R = []; J = [j for j in J if not (os.path.exists(j[1] + ".done"))]
while J or R:
    for r in R[:]:
        if r[0].poll() is not None:
            if r[0].returncode: print("FAILED", r[1], open(r[1] + ".txt").read()[-400:]); [q[0].kill() for q in R]; sys.exit(1)
            open(r[1] + ".done", "w").close(); R.remove(r)
    while J and len(R) < int(o("--jobs", 4)): s, f, c = J.pop(0); R.append((subprocess.Popen([sys.executable, H + "/" + c[0], *c[1:]], stdout=open(f + ".txt", "w"), stderr=subprocess.STDOUT, env=env(s), creationflags=0x4000 if os.name == "nt" else 0), f))
    time.sleep(.5)
for s in S:
    for n in N:
        if not os.path.exists(f"{OUT}/{s}-{n}-cut.done"): json.dump(sum((json.load(open(f"{OUT}/{s}-{n}-cut.{i}.json")) for i in range(PT)), []), open(f"{OUT}/{s}-{n}-cut.json", "w")); open(f"{OUT}/{s}-{n}-cut.done", "w").close()
def verdict(g):   # as realgap.py's, three lines, all but one of every five
    v = []
    for s, k in ((1, "there"), (-1, "back")):
        for p in g[k]:
            if len(p["votes"]) >= 3:
                u, c = np.unique(p["votes"], return_counts=True)
                if c.max() >= len(p["votes"]) - len(p["votes"]) // 5: v.append(s * int(u[c.argmax()]))
    return None if not v or len(set(v)) > 1 else v[0]
T = {}
for s in S:
    for k in ("own", "all", "cut"):
        G = [{(g["place"], g["row"], g["column"]): g for g in json.load(open(f"{OUT}/{s}-{n}-{k}.json")) if g["number_by"] != "turns"} for n in N]; assert G[0].keys() == G[1].keys() and len(G[0]), "the two nets were asked about different gaps"
        K = sorted(G[0]); V = [[verdict(g[q]) for q in K] for g in G]; sp = np.array([[v is not None for v in x] for x in V], float); rt = np.array([[v == 0 for v in x] for x in V], float); pl = np.array([q[0] for q in K]); u = np.unique(pl); W = np.array([[(pl == q) @ x for q in u] for x in (*sp, *rt, np.ones(len(K)))]); r = np.random.default_rng(1); b = W[:, r.integers(0, len(u), (4000, len(u)))].sum(2)
        w = W.sum(1); e = [np.std(b[i] / b[4]) for i in (0, 1)]; er = [np.nanstd(np.where(b[i], b[i + 2] / np.maximum(b[i], 1), np.nan)) if w[i] else np.nan for i in (0, 1)]; d = (w[1] - w[0]) / w[4]; ed = np.std((b[1] - b[0]) / b[4]); T[s, k] = dict(n=int(w[4]), speaks=[w[0] / w[4], w[1] / w[4]], right=[w[2] / max(w[0], 1), w[3] / max(w[1], 1)], spoken=[int(w[0]), int(w[1])], more=d, more_error=ed)
        print(f"{S[s][0]}, {dict(own='the gaps of the rule', all='all gaps in the boxes', cut='cut into known ground')[k]}: {int(w[4])} gaps in {len(u)} places")
        for i, n in enumerate(N): print(f"  {n}: speaks on {w[i] / w[4]:.3f} +- {e[i]:.3f}; right {int(w[2 + i])} of {int(w[i])} = {w[2 + i] / max(w[i], 1):.3f} +- {er[i]:.3f}")
        print(f"  new less old: {d:+.3f} +- {ed:.3f} ({d / ed if ed else 0:.1f} errors)")
    A, B = (json.load(open(f"{OUT}/{s}-{n}-slip.json")) for n in N); print("lines on another sheet, old, new, new less old (places drawn anew); on trusted ground, which the rule asks | on all known ground")
    for k in [f"{f} {l}" for f in "HV" for l in (.5, 1, 2.5, 5)]:
        u = sorted(set(A.get(k, {})) & set(B.get(k, {}))); X = np.array([[d[k][q] for q in u] for d in (A, B)], float).reshape(2, -1, 5); b = X[:, np.random.default_rng(1).integers(0, len(u), (4000, len(u)))].sum(2); t = []
        for i in (2, 0): q = X[:, :, i + 1].sum(1) / np.maximum(X[:, :, i].sum(1), 1); z = b[:, :, i + 1] / np.maximum(b[:, :, i], 1); e = np.std(z[1] - z[0]); t.append((q[0], q[1], q[1] - q[0], e)); T[s, f"slip {k}" + (" all" if i == 0 else "")] = t[-1]
        print(f"  {k} mm: " + " | ".join(f"{x[0]:.3f} {x[1]:.3f} {x[2]:+.3f} +- {x[3]:.3f}" for x in t))
json.dump({" ".join(k): v for k, v in T.items()}, open(f"{OUT}/sum.json", "w"), indent=1); s = list(S)[0]; A, C = T[s, "own"], T[s, "cut"]
print(f"the rule, on {S[s][0]}: (1) speaks on .10 or more: {A['speaks'][1]:.3f} {'yes' if A['speaks'][1] >= .1 else 'NO'}; (2) right on .95 or more: there {A['right'][1]:.3f}, cut {C['right'][1]:.3f} {'yes' if min(A['right'][1], C['right'][1]) >= .95 else 'NO'}; (3) more often than the old net by two errors: {'yes' if A['more'] > 0 and A['more'] >= 2 * A['more_error'] else 'NO'}; (4) H lines on trusted ground slip no more, two errors: " + ", ".join(f"{l} mm {T[s, f'slip H {l}'][2]:+.3f} +- {T[s, f'slip H {l}'][3]:.3f} {'NO' if T[s, f'slip H {l}'][2] > 2 * T[s, f'slip H {l}'][3] else 'yes'}" for l in (1, 2.5)))
