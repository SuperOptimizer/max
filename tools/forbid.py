"""forbid.py make | heldout | ask NOT_FOR SCROLL SCAN Z Y X Z Y X | boxes NOT_FOR LIST        every place that is forbidden, in one file: data/forbidden.tsv (docs/forbidden.md)
make: writes the file anew from the tables below, data/reserved.tsv (the prize's bars, and which scans somebody has looked at), data/judgeboxes.tsv (boxes that nets are judged on), data/judge2.tsv (the second judge's) and the maps between scans (tools/wind/maps.json, published; maps-measured.json, shift.py's).
A program needs no more than the file: a judge's box stands there on every scan of its scroll to which a map is known, and a scan without a map is barred whole. FORBIDDEN names another copy of the file. Without it, or with one that does not read, load() ends the program.
ask: may the box (level 0 voxels of that scan, first corner and the one past the last) be used? Says why not, exit 1. boxes: the same for a list of boxes with labels (folders with box.txt, packed .syn, or lab9.py's .npz), by their lines `real`, `at`, `n`, `step`
heldout: writes data/heldout-ink.tsv anew, the ink nets' hold-outs in the same columns (from the files data/holdout-NAME.tsv of HELDBOX and HELDOUT below, carried to the scans a map leads to). forbidden.tsv does not hold them: who picks ground for an ink net, or for any net whose lines or surfaces an ink net will learn from, asks both: `forbid.both()`; the commands ask and boxes do so for NOT_FOR ink.
A scroll of PRIVATE has held-out ground whose place is told nowhere in this repository: its boxes and the table made of them lie in ~/ink/private (HELDOUT_PRIVATE names the table; boxes.json there is its HELDBOX). The public table bars the scroll whole for ink nets; where the private one is there, it speaks instead"""
import hashlib, json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); FILE = os.environ.get("FORBIDDEN", H + "/../data/forbidden.tsv"); INF = float("inf"); HELD = os.environ.get("HELDOUT_INK", H + "/../data/heldout-ink.tsv")
PRIV = os.environ.get("HELDOUT_PRIVATE", os.path.expanduser("~/ink/private/heldout-ink.tsv")); PRIVATE = ["PHerc1218"]
HEAD = "not_for scroll scan um z0 y0 x0 z1 y1 x1 round_um why".split(); USES = ("ink", "wind", "v3", "paint", "look", "run", "judge2", "fibre")
JUDGE2 = "PHerc0125 PHerc0175B PHerc0257 PHerc0268 PHerc0483A PHerc0490A PHerc0490B PHerc0813 PHerc1203".split()   # judge2: WSM v3 reads places there once, to score nets against it; on these scrolls alone
WHOLE = [("wind,v3,paint,look,judge2,fibre", ["PHerc0332"], "the test scroll"), ("wind,v3,paint,look,judge2,fibre", ["PHerc1218"], "closed: in no training of a winding net and in no choice between nets"), ("wind,v3,look,judge2,fibre", ["PHerc1451"], "the second test scroll"), ("wind,v3,paint,look,run,judge2,fibre", ["PHerc0500P2"], "the sealed box of synth's docs/ladder.md lies in it"),
         ("fibre", ["PHerc0306B", "PHerc0343"], "a scroll the fibre nets are judged on"),
         ("paint,look", ["PHerc0139", "PHerc1667", "PHerc0009B", "PHerc0814", "PHerc0841"], "a scroll of the ladder"),
         ("paint", ["PHerc0125", "PHerc1203"], "the strip's README and strip.json: no painter learns from it, flat or 3D, nor a critic"),
         ("wind,v3,look", JUDGE2, "a scroll of the winding net's judge: out of all winding training, whoever made the labels"),
         ("wind,v3,look", ["PHerc0846A", "PHerc1203"], "a scroll of the 2.4 um winding judge: out of all winding training, self-taught stages too"),
         ("look", "PHerc0191 PHerc0211 PHerc0358".split(), "a scroll of the winding net's old judge; free for v3's labels, not for looks")]   # 0175A 0483B 0800 0826 0846A 0846B 1545 were released on 27 December 2026 (docs/forbidden.md); their judge's boxes stay barred
def rows(f): return [dict(zip(h, r)) for L in [[l.rstrip("\r\n").split("\t") for l in open(f, encoding="utf8") if l.strip() and l[0] != "#"]] for h in [L[0]] for r in L[1:]]
class Table:
    def __init__(s, f=None):
        f = f or FILE
        if not os.path.exists(f): raise SystemExit(f"forbid: {f} is not there: nothing may be used")
        s.scans, s.whole, s.box, s.arr, end = {}, {}, {}, {}, False
        for l in open(f, encoding="utf8"):
            if l.startswith("# end "): end = int(l.split()[2]) == sum(map(len, s.whole.values())) + sum(map(len, s.box.values())) + len(s.scans)
            if l[0] == "#" or l.startswith("not_for\t"): continue
            w = l.rstrip("\r\n").split("\t")
            if len(w) != len(HEAD): raise SystemExit(f"forbid: a row that is not good: {l}")
            u, scroll, scan = set(w[0].split(",")), w[1], w[2]
            if u == {"-"}: s.scans[scan] = scroll; continue
            if u - set(USES): raise SystemExit(f"forbid: a use nobody knows: {l}")
            if scan == "*": s.whole.setdefault(scroll, []).append((u, w[11])); continue
            lo, hi = [np.array([o if v == "-" else float(v) for v in x]) for x, o in ((w[4:7], -INF), (w[7:10], INF))]; s.box.setdefault(scan, []).append((u, scroll, lo, hi, float(w[10]) / float(w[3]), w[11]))
        if not end or not s.scans: raise SystemExit(f"forbid: {f} is not whole: nothing may be used")
    def scroll(s, use, scroll): return next((y for u, y in s.whole.get(scroll, []) if use in u), None) or ("not a scroll of the second judge" if use == "judge2" and scroll not in JUDGE2 else None)
    def ask(s, use, scroll, scan, lo, hi, reach=0):
        """why the box may not be used for that, or None. reach: so many voxels past the box are read, which counts at an open end (the prize's bar)"""
        if use not in USES: raise SystemExit(f"forbid: a use nobody knows: {use}")
        if y := s.scroll(use, scroll): return y
        if s.scans.get(scan) != scroll: return "a scan nobody has looked at"
        lo, hi = np.array(lo, float), np.array(hi, float)
        V = s.box.get(scan, [])
        if not V: return None
        if scan not in s.arr: s.arr[scan] = [np.array([v[k] for v in V]) for k in (2, 3)] + [np.array([v[4] for v in V])[:, None]]   # (a scan may have a thousand boxes)
        a, b, m = s.arr[scan]; e = np.isinf(b); return next((V[i][5] for i in np.flatnonzero(((lo < b + m) & (hi + reach * e > a - m - e)).all(1)) if use in V[i][0]), None)
def load(f=None): return Table(f)
P3 = ("PHercParis3", "20260427095331", H + "/../data/holdout-p3.txt.gz", 69171)   # its three stretches held out for good, .6 mm round them already in the boxes; too many rows for the table
class both:   # data/forbidden.tsv, data/heldout-ink.tsv, the private table and, for the ink nets on PHercParis3, holdout-p3.txt.gz, asked one after the other
    def __init__(s):
        s.T, s.p3 = [Table(), Table(HELD)], None
        if os.path.exists(PRIV): s.T.append(Table(PRIV)); [s.T[1].whole.pop(x, None) for x in PRIVATE]   # (the public table bars these scrolls whole)
    def ask(s, use, scroll, scan, lo, hi, reach=0):
        if y := next((y for t in s.T for y in [t.ask(use, scroll, scan, lo, hi, reach)] if y), None): return y
        if use != "ink" or scroll != P3[0]: return None
        if scan != P3[1]: return "PHercParis3's held-out stretches lie on another scan and no map to it is known"
        if s.p3 is None:
            s.p3 = np.loadtxt(P3[2], dtype=np.int32, comments="#")
            if s.p3.shape != (P3[3], 6): raise SystemExit(f"forbid: {P3[2]} is not whole: nothing may be used")
        return "ink evaluation: a held-out stretch of PHercParis3" if ((s.p3[:, :3] < np.array(hi, float)) & (s.p3[:, 3:] > np.array(lo, float))).all(1).any() else None
    def scroll(s, *a): return next((y for t in s.T for y in [t.scroll(*a)] if y), None)
HELDOUT = [(["PHerc1451"], "ink evaluation: the scroll that is judged by"), (["PHerc0332", "PHerc0306B", "PHerc0343"], "ink evaluation: whole"), (["PHerc1667Cr1Fr3", "frag5"], "ink evaluation: fragment 5"), (["PHerc51Cr4Fr8", "PHerc0051Cr4Fr8", "frag6"], "ink evaluation: fragment 6")]
HELDBOX = [("0814", "PHerc0814", "20250804134230", 0, "segment 46527"), ("1667", "PHerc1667", "20251217075048", 2, "segment w029"), ("p4", "PHercParis4", "20260411134726", 2, "the p4h boxes and ink-eval"),
           ("pherc0211-cols", "PHerc0211", "20261223201402", 0, "held out of training"), ("pherc1447-cols", "PHerc1447", "20261223155235", 0, "held out of training"), ("pherc1447-letters", "PHerc1447", "20261223155235", 0, "held out of training, the letters"), ("pherc1447-places", "PHerc1447", "20261223155235", 0, "held out of training, nine places"),
           ("pherc0257-col", "PHerc0257", "20261223202814", 0, "held out of training"),
           ("pherc1545-lines", "PHerc1545", "20250821151648", 0, "held out of training")]   # data/holdout-NAME.tsv, the scan and level its corners are given in
def heldout(out=None, boxes=None, d=None):   # with arguments: the private table
    out, boxes, d = out or HELD, HELDBOX if boxes is None else boxes, d or H + "/../data"
    R, M, O = rows(H + "/../data/reserved.tsv"), joined(), []; um0 = {r["scan"]: float(r["um"]) / 2 ** int(r["level"]) for r in R}
    O += [["-", r["scroll"], r["scan"], f"{um0[r['scan']]:g}", *"------", "0", "looked at"] for r in R]; O += [["ink", s, "*", "-", *"------", "0", y] for L, y in (HELDOUT + [(PRIVATE, "ink evaluation: held-out ground whose place is kept outside the repository, tools/forbid.py PRIVATE")]) * (out == HELD) for s in L]
    for n, scroll, scan, lv, what in boxes:
        B = np.array([[float(v) for v in l.split()[:6]] for l in open(f"{d}/holdout-{n}.tsv", encoding="utf8") if l.strip() and l[0] != "#"]) * 2 ** lv; S = [t["scan"] for t in R if t["scroll"] == scroll]
        if scan not in S: raise SystemExit(f"forbid: {scan} is not in reserved.tsv")
        for i in S:
            m = np.eye(3, 4) if i == scan else M.get(scroll, {}).get(scan, {}).get(i); base = ["ink", scroll, i, f"{um0[i]:g}"]
            if m is None: O.append(base + [*"------", "0", f"{what} lies on another scan and no map to it is known"]); continue
            m = np.array(m)
            for b in B: c = np.array([[b[q + 3 * (k >> q & 1)] for q in range(3)] for k in range(8)]) @ m[:, :3].T + m[:, 3]; e = 0 if i == scan else .05; O.append(base + [f"{v:.1f}".removesuffix(".0") for v in (*(c.min(0) - e), *(c.max(0) + e))] + ["2500", "ink evaluation: " + what + ("" if i == scan else ", by map")])
    open(out, "w", newline="\n", encoding="utf8").write("# what no ink net may learn from, beside data/forbidden.tsv: its hold-outs; made by tools/forbid.py heldout, not by hand; docs/forbidden.md. Both files must be asked\n# columns as in forbidden.tsv; a dash in not_for: the scan is listed\n" + "\t".join(HEAD) + "\n" + "".join("\t".join(r) + "\n" for r in O) + f"# end {len(O)}\n"); T = load(out); print(f"{sum(map(len, T.whole.values()))} scrolls whole, {sum(map(len, T.box.values()))} places on {len(T.box)} scans")
def text(p):   # a box's text
    if p.endswith(".npz"): return str(np.load(p)["txt"])   # tools/wind/lab9.py's
    if not p.endswith(".syn"): return open(p + "/box.txt", encoding="utf8").read()
    with open(p, "rb") as f:
        if f.read(8) != b"synbox1\0": raise SystemExit(f"forbid: {p} is not a packed box")
        n = int.from_bytes(f.read(8), "little"); f.read(8); return f.read(n).decode()
def place(t):   # scroll, scan, corners in level 0 voxels, of a box of a real scan; None: a drawn one
    B = {l.split()[0]: l.split()[1:] for l in t.splitlines() if l.strip()}
    if "real" not in B: return None
    s, v = B["real"][0].split("/"); a, n = np.array(B["at"], float), np.array(B["n"], float); q = 1. if "step" in B else 2. ** int(B["real"][B["real"].index("level") + 1]); return s, v.split("-")[0], a * q, (a + n * float(B.get("step", [1])[0])) * q
def joined():   # scroll -> scan -> scan -> 3 x 4, z y x, level 0 to level 0; each map both ways, and over one scan between
    q = lambda x: np.vstack([np.array(x, float), [0, 0, 0, 1]]); M = json.load(open(H + "/wind/maps.json"))
    for s, a in json.load(open(H + "/wind/maps-measured.json")).items():
        G = M.setdefault(s, {})
        for i, b in a.items():
            for j, m in b.items(): G.setdefault(i, {})[j] = m; G.setdefault(j, {}).setdefault(i, np.linalg.inv(q(m))[:3].tolist())
        for i in [i for i, b in a.items() for i in (i, *b)]:
            for k in list(G):
                for j, m in list(G.get(i, {}).items()):
                    if i in G[k] and j not in G[k] and j != k: G[k][j] = (q(m) @ q(G[k][i]))[:3].tolist()
    return M
def second():   # the second judge's boxes (tools/wind/fresh96.py pick --judge2), as rows of judgeboxes.tsv; the list's hash goes into each row's reason
    f = H + "/../data/judge2.tsv"; L = [l.rstrip("\r\n") for l in open(f, encoding="utf8")]; sha = hashlib.sha256("\n".join(L).encode()).hexdigest()[:16]; o = []
    for r in rows(f):
        q = 2 ** int(r["level"]); o.append(dict(scroll=r["scroll"], scan=r["scan"].split("-")[0], um=r["um"], use="wind,v3,paint,look,fibre", what=f"the second judge's box or 3 mm round it (judge2.tsv {sha})", **{k + str(i): str((int(r[k]) + 256 * i) * q) for k in "zyx" for i in (0, 1)}))
    return o
def make():
    R, J, M, O = rows(H + "/../data/reserved.tsv"), rows(H + "/../data/judgeboxes.tsv"), joined(), []; um0 = {r["scan"]: float(r["um"]) / 2 ** int(r["level"]) for r in R}
    O += [["-", r["scroll"], r["scan"], f"{um0[r['scan']]:g}", *"------", "0", "looked at"] for r in R]
    O += [[u, s, "*", "-", *"------", "0", y] for u, L, y in WHOLE for s in L]
    O += [["ink,wind,v3,paint,look,judge2,fibre", "PHercParis4", "20230205180739", "7.91", *"------", "0", "measuring only: our closed ink places in Paris 4 are not carried over to this scan"]]
    O += [["ink,wind,v3,paint,look,judge2,fibre", r["scroll"], r["scan"], f"{um0[r['scan']]:g}", str(int(r["first_barred_z"]) * 2 ** int(r["level"])), *"-----", "0", "reserved by the prize"] for r in R if r["first_barred_z"] != "none"]
    for r in J + second():
        a, b = [np.array([float(r[k + str(i)]) for k in "zyx"]) for i in (0, 1)]; use = r.get("use", "wind,v3,judge2,fibre"); c = np.array([[(a, b)[i >> q & 1][q] for q in range(3)] for i in range(8)])
        for t in [t for t in R if t["scroll"] == r["scroll"]]:
            i = t["scan"]; m = M.get(r["scroll"], {}).get(r["scan"], {}).get(i); base = [use, r["scroll"], i, f"{um0[i]:g}"]
            if i == r["scan"]: O.append(base + [f"{v:g}" for v in (*a, *b)] + ["3000", r["what"]])
            elif m is None: O += [x for x in [base + [*"------", "0", "a judge's box lies on another scan and no map to it is known"]] if x not in O]
            else: d = c @ np.array(m)[:, :3].T + np.array(m)[:, 3]; O.append(base + [f"{v:.1f}" for v in (*(d.min(0) - .05), *(d.max(0) + .05))] + ["3000", r["what"] + ", by map"])
        if r["scan"] not in um0: raise SystemExit(f"forbid: a judge's box on a scan that reserved.tsv does not list: {r}")
    open(FILE, "w", newline="\n", encoding="utf8").write("""# every place that is forbidden, for all programs; made by tools/forbid.py make, not by hand; docs/forbidden.md
# not_for: ink, wind (nets that tell windings), paint (painter and critic): no such net learns there. v3: WSM v3 makes no labels there. look: no drawn box wears a look fitted there. run: no net runs there and nobody looks. judge2: no box of the second judge is taken there. fibre: no net that tells which way fibres run learns there. A dash: the scan is listed, somebody has looked at it; a scan that no such row names is refused for every use
# the second judge's boxes are open for ink: the ink nets share no weights with the winding nets. If the two ever share a trunk, `ink` must be closed there again (forbid.py, second())
# scan *: the whole scroll, in every scan. z0 .. x1: level 0 voxels of that scan, first corner and the one past the last, a dash: no end; round_um: so far round it too
""" + "\t".join(HEAD) + "\n" + "".join("\t".join(r) + "\n" for r in O) + f"# end {len(O)}\n"); T = load(FILE); print(f"{len(T.scans)} scans looked at, {sum(map(len, T.whole.values()))} scrolls whole, {sum(map(len, T.box.values()))} places")
if __name__ == "__main__":
    a = sys.argv[1:]
    ld = both if a[1:2] == ["ink"] else load
    if a == ["make"]: make()
    elif a == ["heldout"]:
        heldout(); q = os.path.dirname(PRIV)
        if os.path.exists(q + "/boxes.json"): heldout(PRIV, json.load(open(q + "/boxes.json", encoding="utf8")), q)
    elif a[:1] == ["ask"] and len(a) == 10: y = ld().ask(a[1], a[2], a[3].split("-")[0], list(map(float, a[4:7])), list(map(float, a[7:10]))); print(y or "free"); sys.exit(bool(y))
    elif a[:1] == ["boxes"] and len(a) == 3:
        T = ld(); P = [(p, place(text(p))) for p in dict.fromkeys(l.strip() for l in open(a[2]) if l.strip())]; bad = [(p, *q[:2], y) for p, q in P if q for y in [T.ask(a[1], *q)] if y]; print(f"{sum(q is not None for _, q in P)} boxes of real scans, {sum(q is None for _, q in P)} drawn: {len(bad)} forbidden", *bad, sep="\n"); sys.exit(bool(bad))
    else: sys.exit(__doc__)
