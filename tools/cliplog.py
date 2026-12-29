"""cliplog.py TRAIN.tsv [CLIP CLIPK]: how often and how hard each item was clipped in a run with --clip CLIP --clipk CLIPK (10 4), worked out again from the logged norms (a run without a pause: the running means start empty in each process)"""
import sys
A = float(sys.argv[2]) if len(sys.argv) > 2 else 10; K = float(sys.argv[3]) if len(sys.argv) > 3 else 4; M = {}
for l in open(sys.argv[1]):
    w = l.split("\t"); g = float(w[9]); m = M.setdefault(w[5], dict(k=0, m=0., n=[], c=[])); kl = K * m["m"] if m["k"] >= 50 else 1e30; cl = min(A, kl); m["n"].append(g)
    if g > cl: m["c"].append((cl / g, int(w[0]), g, "item" if kl < A else "all", w[10].strip() if len(w) > 10 else None))
    m["k"] += 1; m["m"] += (min(g, kl) - m["m"]) / min(m["k"], 200)
print(f"{'item':10s} crops  median norm  mean now  limit now  clipped  by the item's limit  smallest scale")
for i, m in sorted(M.items(), key=lambda t: -len(t[1]["n"])):
    n, c = sorted(m["n"]), m["c"]; print(f"{i:10s} {len(n):5d}  {n[len(n) // 2]:11.2f}  {m['m']:8.2f}  {min(A, K * m['m']) if m['k'] >= 50 else A:9.2f}  {len(c):3d} ({100 * len(c) / len(n):.1f}%)  {sum(x[3] == 'item' for x in c):3d}  {min(x[0] for x in c) if c else 1:.2f}")
T = sorted(x for m in M.values() for x in m["c"]); print("all", len(T), "of", sum(len(m["n"]) for m in M.values()), "| hardest (scale, step, norm):", [(round(a, 2), s, g) for a, s, g, _, _ in T[:6]])
