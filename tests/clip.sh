#!/bin/sh
# clip.sh DIR: --clip and --clipk on tests/mkmulti.py's two volumes (tests/multi.sh makes no other use of them). A limit too high to act changes nothing; a low one scales that crop's
# gradient by limit / norm, all of it alike, and leaves the item alone that has no limit yet. What the optimiser gets is measured in the step itself (train.tsv's last two columns).
M=$1; T="--p 96 --warmup 20 --save 1000 --workers 4 --steps 300"; bad=0
one() { n=$1; shift; mkdir -p "$M/$n"; for f in last.nwc train.tsv score.tsv; do rm -f "$M/$n/$f"; done; out/train "$M/both.tsv" "$M/$n" $T "$@" > "$M/$n/log" 2>&1 || { echo "FAILED: run $n"; bad=1; }; }
one c0; one c1 --clip 1e6 --clipk 1e6; one c2 --clipk .5; one c3 --clip .3
PY=$(python3 -c "" 2>/dev/null && echo python3 || echo python); $PY - "$M" <<'P' || bad=1
import sys
R = lambda n: [l.rstrip("\n").split("\t") for l in open(f"{sys.argv[1]}/{n}/train.tsv")]
ok = True
def say(c, t): global ok; ok &= bool(c); print("ok:" if c else "FAILED:", t)
a, b = R("c0"), R("c1"); d = [abs(float(x[1]) - float(y[1])) for x, y in zip(a, b)]; first = next((i + 1 for i, v in enumerate(d) if v), None)
say(len(a) == len(b) == 300 and all(x[5:9] == y[5:9] for x, y in zip(a, b)) and all(y[10] == y[11] == "1.000000" for y in b), "limits out of reach: every scale 1.000000, same crops")
say(d[0] == 0 and max(d[:20]) <= 1e-3, f"and the losses of the run without: first step equal, largest difference {max(d[:20]):.5f} in 20 steps, {max(d):.5f} in 300 (first at step {first}: the graph differs, so its rounding does)")
for n, A, K in (("c2", 1e30, .5), ("c3", .3, 0)):
    m, e, cut, free, w1 = {}, 0, {}, {}, 1
    for w in R(n):
        i, g, s, cs = w[5], float(w[9]), float(w[10]), float(w[11]); k, mean = m.get(i, (0, 0.)); kl = K * mean if K and k >= 50 else 1e30; want = min(1, min(A, kl) / g); e = max(e, abs(s - want) / want); w1 = min(w1, cs)
        (cut if want < 1 else free).setdefault(i, []).append(s); k += 1; m[i] = (k, mean + (min(g, kl) - mean) / min(k, 200))
    say(e < 3e-4, f"{n}: norm after / before is limit / norm, worked out again from the log: largest error {e:.1e}; clipped {({i: len(v) for i, v in cut.items()})}, not {({i: len(v) for i, v in free.items()})}")
    say(w1 > .99999, f"{n}: the direction is kept: smallest cosine {w1:.6f}"); say(all(v == 1 for f in free.values() for v in f), f"{n}: scale exactly 1 for every crop under its limit")
r = R("c2"); nb = [i for i, w in enumerate(r) if w[5] == "b"][:50]; o = [w for w in r[:nb[-1] + 1]]; say(all(float(w[10]) == 1 for w in o if w[5] == "b") and sum(float(w[10]) < 1 for w in o if w[5] == "a") > 20, f"c2: while only a has a limit (to step {nb[-1] + 1}), a is clipped {sum(float(w[10]) < 1 for w in o if w[5] == 'a')} times and b never")
sys.exit(not ok)
P
exit $bad
