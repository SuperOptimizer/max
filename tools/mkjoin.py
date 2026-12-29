"""mkjoin.py BASE.tsv OUT.tsv CELLS.log STEP TOTAL [--maxpass P (3)] [--floor P (0)] [--cap NAME=SHARE ...] [--line LINE.tsv ...]: the list the long run goes on with from STEP to TOTAL when label sets join (tools/joinset.sh). A line's item takes the place of the item
of the same name, or is added. Shares: the teachers' maps 15 % of the crops, Paris 4's labels by cm2 but at most 25 % (so Paris 4 40 % in all), everything else by cm2 (the "ink X blank Y cm2" of its text). Then no item is drawn over more than
P passes of its cells in the steps left (what it has too much goes to the others, by cm2), and with --floor each gets at least that many; --cap: an item gets at most this share of the crops, whatever its floor. CELLS.log: the trainer's lines "NAME: N cells, M more held out"; the last line of a name counts, a new item's own must be among them (joinset.sh has the trainer count them).
Whole fragments inked by the 2D teachers (SOFT in the line's text) share by cells, not by cm2: up to --maxpass passes each, all of them together at most --soft of the crops (.5); the hand labels get what is left of the .85, never under .25.
Refused: an evaluation scan (PHerc1451, PHercParis3), fragments 5 and 6, and a line on 0814, 1667 or Paris 4 without its hold-out file."""
import math, re, sys
EVAL = ("1451", "20250521151225", "parispaper3", "phercparis3", "frag5", "frag6", "1fr3", "cr4fr8"); HOLD = {"20250804134230": "holdout-0814.tsv", "20251217075048": "holdout-1667.tsv", "20260411134726": "holdout-p4.tsv"}
rd = lambda f: [l.rstrip("\r\n").split("\t") for l in open(f, encoding="utf8") if l.strip() and l[0] != "#"]
def join(base, lines):
    R = [r[:] for r in base]; p = lambda s, d="": ",".join(q if q == "-" or q[0] == "/" else "/root/lab/" + q for q in s.split(","))
    for w in lines:
        if len(w) != 10: raise SystemExit(f"{w[0]}: {len(w)} columns, not 10")
        w = w[:1] + [p(w[1]), w[2], p(w[3]), p(w[4])] + w[5:8] + [p(w[8]), w[9]]; bad = [e for e in EVAL if e in "\t".join((w[0], w[1], w[8])).lower() or re.search(r"(scroll:|fragment )\S*" + e, w[7].lower())]
        if bad: raise SystemExit(f"{w[0]}: evaluation only: {bad}")
        for v, h in HOLD.items():
            if v in w[1] and not w[4].endswith("/" + h): raise SystemExit(f"{w[0]}: a scan with held-out places needs {h}")
        k = [i for i, r in enumerate(R) if r[0] == w[0]]
        if k: R[k[0]] = w
        else: R.insert(len(R) - sum(r[0].endswith("-maps") for r in R), w)
    return R
def soft(r): return "SOFT" in r[7]
def shares(R, cells, left, maxpass=3., floor=0., cap={}, softmax=.5):
    F = {r[0]: cells[r[0]] for r in R if soft(r)}
    if F:
        s = min(softmax, maxpass * sum(F.values()) / left, .60); n = sum(F.values()); q = s * left / n   # (.60: a quarter for the hand labels beside the maps' .15)
        if q < min(floor, 1.): raise SystemExit(f"the inked fragments get only {q:.2f} passes at {s:.2f} of the crops: more steps")
        H, w = _hand([r for r in R if not soft(r)], cells, left, maxpass, floor, cap, .85 - s); H.update({k: s * c / n for k, c in F.items()}); w.update({k: f"inked fragment, {s:.2f} together" for k in F}); return H, w
    return _hand(R, cells, left, maxpass, floor, cap, .85)
def _hand(R, cells, left, maxpass, floor, cap, L):
    cm = {r[0]: sum(map(float, re.search(r"ink ([\d.]+) blank ([\d.]+) cm2", r[7]).groups())) for r in R if not r[0].endswith("-maps")}; hi = {k: maxpass * cells[k] / left for k in cm}; lo = {k: min(floor * cells[k] / left, hi[k]) for k in cm}
    for k, c in {"p4": .25, **cap}.items():
        if k in cm: hi[k] = min(hi[k], c); lo[k] = min(lo[k], hi[k])
    if sum(hi.values()) < L: raise SystemExit(f"at {maxpass} passes the labels fill only {sum(hi.values()):.2f} of the crops: fewer steps or more passes")
    if sum(lo.values()) > L: raise SystemExit(f"{floor} passes of every item need {sum(lo.values()):.2f} of the crops: more steps or a lower floor")
    a, b = 0., 1e3   # the scale t with sum of clip(t cm2, lo, hi) = .85
    for _ in range(200): t = (a + b) / 2; s = sum(min(max(t * cm[k], lo[k]), hi[k]) for k in cm); a, b = (t, b) if s < L else (a, t)
    S = {k: min(max(t * cm[k], lo[k]), hi[k]) for k in cm}; S.update({r[0]: .15 for r in R if r[0].endswith("-maps")}); return S, {k: "at the cap" if S[k] >= hi[k] * .9999 else "at the floor" if t * cm[k] < lo[k] else "" for k in cm}
def area(r): m = re.search(r"ink ([\d.]+) blank ([\d.]+) cm2", r[7]); return float(m[1]) + float(m[2]) if m else float("nan")
if __name__ == "__main__":
    if sys.argv[1] == "--new":   # OUT.tsv --line ...: the new items alone, equal shares, to be counted and drawn before the join
        a = sys.argv; open(a[2], "w", newline="\n", encoding="utf8").write("".join("\t".join(w[:5] + ["1"] + w[6:]) + "\n" for w in join([], [w for i, k in enumerate(a) if k == "--line" for w in rd(a[i + 1])]))); sys.exit()
    if sys.argv[1] == "--length":   # NOW BASE.tsv CELLS.log --line ...: the run's length with 2 passes of the cells that come in, up to the next 1,000. CELLS.log: the run's own lines, then the new items' (the last line of a name counts)
        a = sys.argv; new = {w[0] for i, k in enumerate(a) if k == "--line" for w in rd(a[i + 1])}; have, now = {}, {}
        for m in re.finditer(r"(\S+): (\d+) cells, (\d+) more held out", open(a[4]).read()): have.setdefault(m[1], int(m[2])); now[m[1]] = int(m[2])
        old = {r[0] for r in rd(a[3])}
        W = [w for i, k in enumerate(a) if k == "--line" for w in rd(a[i + 1])]; S = {w[0] for w in W if soft(w)}; t = int(a[2]) + 1000 * math.ceil(max(0, sum(now[k] - (have[k] if k in old else 0) for k in new - S)) * 2 / .85 / 1000); R = join(rd(a[3]), W)
        if any(map(soft, R)) and "--from" in a:   # ... and as far as it takes for every item to have its pass (joinset.sh's FLOOR) beside the inked fragments
            s0, fl, mp = int(a[a.index("--from") + 1]), float(a[a.index("--floor") + 1]), float(a[a.index("--maxpass") + 1])
            while True:
                try: shares(R, now, t - s0, mp, fl); break
                except SystemExit: t += 1000
        print(t); sys.exit()
    a = sys.argv[1:]; o = {"--maxpass": 3., "--floor": 0.}; lines = []
    for k in o:
        if k in a: i = a.index(k); o[k] = float(a[i + 1]); del a[i:i + 2]
    cap = {}
    while "--cap" in a: i = a.index("--cap"); k, v = a[i + 1].split("="); cap[k] = float(v); del a[i:i + 2]
    if any(not 0 < c < 1 for c in cap.values()): sys.exit(f"--cap: a share of the crops, over 0 and under 1, not {cap}")
    while "--line" in a: i = a.index("--line"); lines += rd(a[i + 1]); del a[i:i + 2]
    base = rd(a[0]); left = int(a[4]) - int(a[3]); cells = {m[1]: int(m[2]) for m in re.finditer(r"(\S+): (\d+) cells", open(a[2]).read())}; new = {w[0] for w in lines}
    R = join(base, lines); S, why = shares(R, cells, left, o["--maxpass"], o["--floor"], cap); old = {r[0]: float(r[5]) for r in base}; T = sum(old.values())
    for r in R: r[5] = f"{100 * S[r[0]]:.4f}"
    open(a[1], "w", newline="\n", encoding="utf8").write("\n".join("\t".join(r) for r in R) + "\n"); print("item\tcells\tshare % before\tnow\tpasses in the steps left\tshare % a cm2\t")
    for r in R: k = r[0]; print(f"{k}\t{cells[k]}\t{100 * old.get(k, 0) / T:.2f}\t{100 * S[k]:.2f}\t{S[k] * left / cells[k]:.2f}\t{100 * S[k] / area(r):.3f}\t{'NEW ' if k in new else ''}{why.get(k, '')}")
