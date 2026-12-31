"""uwquick.py UW DIR: uw quick on small random graphs of links, wrong ones among them, and of rules ("at least k apart"): its answer must cost what the best of all costs, which a linear program knows (the problem's corners are whole numbers)."""
import os, subprocess, sys
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
U, D = os.path.abspath(sys.argv[1]), sys.argv[2]; os.makedirs(D, exist_ok=True); rng = np.random.default_rng(5); bad = 0; near = 0
for t in range(40):
    n = int(rng.integers(5, 400)); m = int(n * rng.uniform(1.5, 6)); true = rng.integers(0, 12, n); a = rng.integers(0, n, m); b = np.where(rng.random(m) < .7, (a + rng.integers(1, 6, m)) % n, rng.integers(0, n, m)); k = a != b; a, b = a[k], b[k]; m = len(a)
    e = np.zeros(m, [("a", "i4"), ("b", "i4"), ("k", "i4"), ("w", "f4")]); e["a"], e["b"] = a, b; e["k"] = true[b] - true[a] + np.where(rng.random(m) < .3, rng.integers(-3, 4, m), 0); e["w"] = np.round(rng.uniform(.5, 60, m) * 4) / 4; rule = rng.random(m) < .3; e["w"][rule] *= -1; e["k"][rule] -= rng.integers(0, 3, int(rule.sum()))
    if t % 2: e["w"][~rule] *= np.where(a[~rule] // 20 == b[~rule] // 20, 8, 1)   # blocks that hold on to one another: single moves do not help
    with open(D + "/r.g", "wb") as f: f.write(b"uwv1 %d %d\n" % (n, m)); np.zeros(n, "i4").tofile(f); e.tofile(f)
    r = subprocess.run([U, "quick", D + "/r.g", D + "/r.n"], capture_output=True, text=True)
    if r.returncode: sys.exit(r.stdout + r.stderr)
    x = np.fromfile(D + "/r.n", "i4"); d = x[b] - x[a]; w = abs(e["w"].astype("f8")); c = float((w * np.where(rule, np.maximum(e["k"] - d, 0), abs(d - e["k"]))).sum())
    i = np.arange(m); one = np.ones(m); A = coo_matrix((np.r_[-one, one, -one], (np.r_[i, i, i], np.r_[b, a, n + i])), (m, n + m)); q = np.flatnonzero(~rule); j = np.arange(len(q)); o = np.ones(len(q)); B = coo_matrix((np.r_[o, -o, -o], (np.r_[j, j, j], np.r_[b[q], a[q], n + q])), (len(q), n + m))   # t >= k - (xb - xa); for links also t >= (xb - xa) - k
    from scipy.sparse import vstack
    s = linprog(np.r_[np.zeros(n), w], vstack([A, B]).tocsr(), np.r_[-e["k"], e["k"][q]].astype("f8"), bounds=[(None, None)] * n + [(0, None)] * m, method="highs"); assert s.status == 0; ok = abs(s.fun - c) < 1e-3 * max(1, s.fun); bad += not ok; near += "0 patches moved" not in r.stdout
    if not ok: print(f"graph {t}: {n} pieces, {m} links: {c:.2f}, the best is {s.fun:.2f}")
# rules that must hold (-1e10) beside links that weigh more in all than such a rule may be weighed against: they are made lighter, all alike, and the answer still holds every rule and is the best of those that do
for t in range(6):
    n, m = 60, 240; true = rng.integers(0, 12, n); a = rng.integers(0, n, m); b = (a + rng.integers(1, 9, m)) % n; e = np.zeros(m, [("a", "i4"), ("b", "i4"), ("k", "i4"), ("w", "f4")]); e["a"], e["b"] = a, b; e["k"] = true[b] - true[a] + np.where(rng.random(m) < .3, rng.integers(-3, 4, m), 0); e["w"] = np.round(rng.uniform(1, 60, m)) * 4e6; must = np.arange(m) < 12; e["w"][must] = -1e10; e["k"][must] = true[b[must]] - true[a[must]]
    with open(D + "/h.g", "wb") as f: f.write(b"uwv1 %d %d\n" % (n, m)); np.zeros(n, "i4").tofile(f); e.tofile(f)
    r = subprocess.run([U, "quick", D + "/h.g", D + "/h.n"], capture_output=True, text=True)
    if r.returncode: sys.exit(r.stdout + r.stderr)
    x = np.fromfile(D + "/h.n", "i4"); d = x[b] - x[a]; q = np.flatnonzero(~must); w = e["w"][q] / 4e6; c = float((w * abs(d - e["k"])[q]).sum()); j = np.arange(len(q)); o = np.ones(len(q)); B = coo_matrix((np.r_[o, -o, -o, -o, o, -o], (np.r_[j, j, j, j + len(q), j + len(q), j + len(q)], np.r_[b[q], a[q], n + j, b[q], a[q], n + j])), (2 * len(q), n + len(q))); h = np.flatnonzero(must); i = np.arange(len(h)); A = coo_matrix((np.r_[-np.ones(len(h)), np.ones(len(h))], (np.r_[i, i], np.r_[b[h], a[h]])), (len(h), n + len(q)))
    s = linprog(np.r_[np.zeros(n), w], vstack([A, B]).tocsr(), np.r_[-e["k"][h], e["k"][q], -e["k"][q]].astype("f8"), bounds=[(None, None)] * n + [(0, None)] * len(q), method="highs"); assert s.status == 0; ok = abs(s.fun - c) < 1e-3 * max(1, s.fun) and (d[h] >= e["k"][h]).all(); bad += not ok
    if not ok: print(f"heavy graph {t}: {c:.2f}, the best is {s.fun:.2f}, rules held: {(d[h] >= e['k'][h]).all()}")
print(f"40 graphs and 6 heavy ones, on {near} of them the cuts bettered the merging:", "all as good as can be" if not bad else f"{bad} NOT the best"); sys.exit(bad > 0)
