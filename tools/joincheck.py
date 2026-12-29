"""joincheck.py LIST.tsv ITEM,ITEM... DRYDIR: (on the ink machine) the dry crops of a list about to be joined (DRYDIR/*/dry.tsv): that each item asked for was drawn, has its scan, has labels in its crops, and that no crop on a scan with hold-out
boxes comes within 2.5 mm of one. Ends with 1 if not"""
import glob, sys
R = {w[0]: w for w in (l.rstrip("\n").split("\t") for l in open(sys.argv[1], encoding="utf8")) if len(w) > 7}; D = {}; bad = 0
for f in glob.glob(sys.argv[3] + "/*/dry.tsv"):
    for l in open(f): w = l.split("\t"); D.setdefault(w[1], []).append((*map(int, w[2:5]), *map(float, w[5:8])))
for k in sys.argv[2].split(","):
    c = D.get(k, []); n = len(c)
    if n < 200: print(k, "only", n, "crops drawn"); bad = 1; continue
    low = sum(q[3] < .3 for q in c); few = sum(q[4] < .0005 for q in c); z = [min(q[0] for q in c) - 32, max(q[0] for q in c) + 160]; ok = low <= .02 * n and few <= .1 * n; bad |= not ok
    print(f"{k}: {n} crops, scan present {sum(q[3] for q in c) / n:.3f} ({low} crops under .3), labelled {sum(q[4] for q in c) / n:.4f}, ink of it {sum(q[5] for q in c) / n:.3f}, {few} nearly without labels; z {z[0]} to {z[1]}", "" if ok else "LOOK")
for k, c in D.items():
    if R[k][4] == "-": continue
    um = float(R[k][6]); H = [list(map(float, l.split()[:6])) for l in open(R[k][4]) if l.strip() and l[0] != "#"]; s = 96 * 9.6 / um if abs(um - 9.6) > 1e-6 else 96
    m = min(max(max(b[i] - (q[i] + 64), q[i] + 64 - b[i + 3]) for i in range(3)) for q in c for b in H) - s; ok = m * um >= 2500; bad |= not ok; print(f"{k}: {len(c)} crops, the nearest edge {m * um / 1000:.2f} mm from a held-out box", "" if ok else "TOO NEAR")
print("PASSED" if not bad else "FAILED"); sys.exit(bad)
