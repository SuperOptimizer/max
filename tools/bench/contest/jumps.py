"""jumps.py LAYl.npz ...: how level a laid strip runs: the middle height of its points in each cm of length, the largest changes from one cm to the third after it (cm), and how many over .5 cm"""
import sys, numpy as np
for f in sys.argv[1:]:
    Z = np.load(f); U = Z["U"] * 9.362e-4 * 2; k = np.floor(U[:, 0]).astype(int); k -= k.min(); o = np.lexsort((U[:, 1], k)); n = np.bincount(k); at = np.r_[0, np.cumsum(n)]; m = np.full(len(n), np.nan); g = n > 200; m[g] = U[o, 1][(at[:-1] + n // 2)[g]]
    d = m[3:] - m[:-3]; q = np.argsort(-np.nan_to_num(abs(d)))[:400]; pk = []
    for i in q:
        if all(abs(i - j) > 4 for j, _ in pk): pk.append((i, d[i]))
    print(f, f"length {np.ptp(U[:, 0]):.0f} cm, height in all {np.ptp(U[:, 1]):.2f}; middle line: 10 90 % {np.nanpercentile(m, [10, 90]).round(2)}, spread of the change over 3 cm {np.nanstd(d):.3f}; steps over .5 cm: {sum(abs(v) > .5 for _, v in pk)}, over 1: {sum(abs(v) > 1 for _, v in pk)}; largest", [(int(i), round(float(v), 2)) for i, v in pk[:12]])
