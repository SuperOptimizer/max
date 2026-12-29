"""samemaps.py NEW REF NAME..: do the teachers' maps of a changed tools/atlas pass? Written on 27 December 2026 before a map of the changed tools existed.
The changed tools may round otherwise, nothing else. NEW and REF hold NAME*.parquet. For each file, all of these or it fails:
 1. the same places: the same rows in the same order; id, z, top, left, height, width and the mask the same to the byte.
 2. no place on the papyrus (mask > 0) more than one step of the files (4 of 255, .0157) apart, in any net or side: a p within .014 of the other cannot be two steps away.
 3. correlation at least .999 for each net and side (a step taken by one place in 20 costs about .0003).
 4. the share of places over .5 within .001 for each net and side.
Said besides: the mean difference, the share of places a step apart."""
import sys, os, glob, numpy as np, pyarrow.parquet as pq
new, ref = sys.argv[1:3]; bad = 0; F = sorted({os.path.basename(f) for n in sys.argv[3:] for f in glob.glob(f"{new}/{n}*.parquet")}); A = {}
print(len(F), "files")
for f in F:
    a, b = pq.read_table(f"{new}/{f}"), pq.read_table(f"{ref}/{f}"); C = [c for c in a.column_names if c.endswith(("_core", "_outer"))]
    same = a.column_names == b.column_names and all(a[c].equals(b[c]) for c in a.column_names if c not in C); m = np.concatenate([np.frombuffer(v.as_py(), np.uint8) for v in a["mask"]]) > 0; bad += not same; o = []
    for c in C:
        x, y = (np.concatenate([np.frombuffer(v.as_py(), np.uint8) for v in t[c]])[m].astype(np.int16) for t in (a, b)); d = np.abs(x - y); r = np.corrcoef(x, y)[0, 1] if x.any() else 1.; s = [float((v > 127).mean()) for v in (x, y)]
        ok = d.max() <= 4 and r >= .999 and abs(s[0] - s[1]) <= .001; bad += not ok; o.append(f"{c} max {d.max() / 255:.4f} mean {d.mean() / 255:.6f} moved {(d > 0).mean():.4f} r {r:.6f} over .5 {s[0]:.5f} {s[1]:.5f}{'' if ok else ' FAILS'}"); A.setdefault(c, []).append((d.max(), d.sum(), len(d), r, s[0] - s[1]))
    print(f, a.num_rows, "rows,", "places the same" if same else "PLACES DIFFER"); [print("   ", l) for l in o]
for c, v in A.items(): print(f"all {c}: max {max(q[0] for q in v) / 255:.4f} mean {sum(q[1] for q in v) / sum(q[2] for q in v) / 255:.6f} lowest r {min(q[3] for q in v):.6f} largest share change {max(abs(q[4]) for q in v):.6f}")
print("PASS" if not bad and F else f"FAIL {bad}"); sys.exit(bool(bad))
