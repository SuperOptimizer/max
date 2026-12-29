"""agree.py MAPS BANK .. [--nets NAME ..]    how far nets agree with the readers on scrolls left out (judge 2 of docs/flat-ink.md): MAPS/NAME/BANK.map of `flat2d read`.
A box counts as one. r and the order (the share of pairs, one pixel the readers call ink and one they call bare, that the net puts right) against the mean of the three; and against the mean of two readers, over the three pairs, beside the third reader, which is the yardstick: a net that says as much of two readers as the third does copies them as well as they agree"""
import os, subprocess, sys
import numpy as np
F2 = os.path.dirname(os.path.abspath(__file__)) + "/../../out/flat2d" + (".exe" if os.name == "nt" else "")
def order(p, y, n=256): a, b = np.bincount(p[y], minlength=n), np.bincount(p[~y], minlength=n); return float((a * (np.cumsum(b) - b / 2)).sum() / max(1, a.sum() * b.sum()))
r = lambda a, b: float(np.corrcoef(a, b)[0, 1])
def main():
    a = sys.argv[1:]; i = a.index("--nets") if "--nets" in a else len(a); d, banks, nets = a[0], a[1:i], a[i + 1:]; T = {}; U = []
    for b in banks:
        h = np.fromfile(b + ".idx", "<i8")[:6]; P, n = int(h[1]), int(h[3]); raw = np.frombuffer(subprocess.run([F2, "show", b], stdout=subprocess.PIPE, check=True).stdout, "u1").reshape(n, 4, P, P); u = os.path.basename(b); U.append(u)
        M = {k: np.fromfile(f"{d}/{k}/{u}.map", "u1").reshape(n, -1, P, P).astype("f4").mean(1) for k in nets}; ok = (raw[:, 1:] > 0).all(1) & np.all([m > 0 for m in M.values()] or [True], 0); R = [raw[:, k][ok].astype("f4") for k in (1, 2, 3)]; mean = sum(R) / 3; y = (mean - 1) / 254 > .5
        for k, m in M.items(): m = m[ok]; T.setdefault(k, []).append((r(m, mean), order(m.round().astype(int), y), np.mean([r(m, sum(R) - R[j]) for j in range(3)]), m.mean() / mean.mean()))
        for j, k in enumerate(("v3", "v4", "st")): T.setdefault(k, []).append((np.nan, np.nan, r(R[j], sum(R) - R[j]), R[j].mean() / mean.mean()))
        T.setdefault("readers", []).append((np.nan, np.nan, np.mean([T[k][-1][2] for k in ("v3", "v4", "st")]), 1))
    for j, t in enumerate(("r with the mean of three", "order against the mean > .5", "r with the mean of two (a reader: of the other two)", "its mean over theirs")):
        print("\n" + t + "\n" + " " * 9 + " ".join(f"{u[:11]:>12s}" for u in U) + " |  mean")
        for k, v in T.items():
            if np.isfinite(v[0][j]): print(f"{k:9s}" + " ".join(f"{x[j]:12.3f}" for x in v) + f" | {np.mean([x[j] for x in v]):.3f} +- {np.std([x[j] for x in v], ddof=1) / len(v) ** .5:.3f}")
main()
