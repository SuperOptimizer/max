"""solve.py [UW]: uw solve against a linear program: the least sum of w |c_b - c_a - k| over whole numbers is that of the program without them (its matrix is unimodular), so scipy's answer is the true least cost.
Random graphs, a quarter of them chains with heavy links (these are joined over before the cuts), weights of 64ths so that nothing is rounded; one of 6,000 nodes, which goes from coarse to fine; one in sectors, which must cost no more than before"""
import os, subprocess, sys, tempfile
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, eye, hstack
UW = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out", "uw" + (".exe" if os.name == "nt" else ""))
D = np.dtype([("a", "i4"), ("b", "i4"), ("k", "i4"), ("w", "f4")]); R = np.random.default_rng(24)
def cost(E, c): return float((E["w"].astype("f8") * abs(c[E["b"]].astype("i8") - c[E["a"]] - E["k"])).sum())
def least(E, n):
    m = len(E); r = np.arange(m); A = coo_matrix((np.r_[np.ones(m), -np.ones(m)], (np.r_[r, r], np.r_[E["b"], E["a"]])), (m, n)); x = linprog(np.r_[np.zeros(n), E["w"], E["w"]].astype("f8"), A_eq=hstack([A, -eye(m), eye(m)]).tocsr(), b_eq=E["k"].astype("f8"), bounds=[(None, None)] * n + [(0, None)] * (2 * m), method="highs"); assert x.status == 0; return x.fun
def graph(n, m, heavy):
    a = R.integers(0, n, m); b = (a + 1 + (R.integers(0, 9, m) if heavy else R.integers(0, n - 1, m))) % n; g = a != b; a, b = a[g], b[g]; true = R.integers(-3, 4, n); E = np.zeros(len(a), D); E["a"], E["b"] = a, b
    E["k"] = true[b] - true[a] + np.where(R.random(len(a)) < .35, R.integers(-2, 3, len(a)), 0); E["w"] = np.maximum(1, np.rint((R.pareto(1., len(a)) if heavy else R.random(len(a)) * 3) * 64).clip(0, 6400)) / 64; return E
def solve(E, n, c0, *a, slot=None):
    with tempfile.TemporaryDirectory() as t:
        with open(t + "/g", "wb") as f: f.write(b"uwv1 %d %d\n" % (n, len(E))); f.write(c0.astype("i4").tobytes()); f.write(E.tobytes())
        if slot is not None: slot.astype("i4").tofile(t + "/s"); a = ("--slot", t + "/s") + a
        r = subprocess.run([UW, "solve", t + "/g", t + "/n", *a], capture_output=True, text=True); assert r.returncode == 0, r.stderr; return np.fromfile(t + "/n", "i4")
bad = 0
for i, (n, m) in enumerate([(2, 3), (3, 6), (9, 30)] + [(40, 160)] * 12 + [(400, 1500)] * 12 + [(1500, 6000)] * 4 + [(6000, 12000)]):
    E = graph(n, m, i % 4 == 3 or n > 5000); c = solve(E, n, R.integers(-2, 3, n)); a, b = cost(E, c), least(E, n)
    if abs(a - b) > 2e-6 * (1 + b): bad += 1; print(f"graph {i}: {n} nodes, {len(E)} links: cost {a:.6f}, the least is {b:.6f}")
n = 11000; slot = np.sort(R.integers(0, 4096, n)); a = R.integers(0, n, 24000); b = (a + R.integers(1, 200, len(a))) % n; E = np.zeros(len(a), D); E["a"], E["b"] = a, b; true = R.integers(-3, 4, n); E["k"] = true[b] - true[a] + np.where(R.random(len(a)) < .2, R.integers(-1, 2, len(a)), 0); E["w"] = R.integers(1, 200, len(a)) / 64
c0 = np.zeros(n, "i4"); s = solve(E, n, c0, "--sect", "4,2", "--all", "0", slot=slot); w = solve(E, n, c0, "--sect", "4,2", slot=slot); b = least(E, n); q = [cost(E, v) for v in (c0, s, w)]
print(f"in sectors: {q[0]:.0f} -> {q[1]:.0f}, then all at once {q[2]:.3f}, the least {b:.3f}")
if q[1] > q[0] or abs(q[2] - b) > 2e-6 * (1 + b): bad += 1
print("uw solve:", "FAILED" if bad else "every cost is the least there is"); sys.exit(bad > 0)
