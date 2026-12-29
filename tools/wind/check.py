"""check.py: is forbidden ground refused, and before anything is fetched? Needs no data, no net and no line. Run it after every change here, and after forbid.py make. It reads data/reserved.tsv and data/judgeboxes.tsv by itself, so that a fault of forbid.py shows.
1. barred() is asked about boxes on every bar of data/reserved.tsv: far above it, with their first voxel on it, reaching over it from below, with only their pieces of 128 voxels reaching it, and one just clear of it, which it must let through (unless a judge's box is near);
   on the two test scrolls; on every judge's box, on its own scan and on every other scan that a known transform leads to: its middle, 40 um inside its 3 mm on all six sides (refused), 40 um outside (let through); and on scans that nobody has looked at.
2. The stream's own process is given all those places one after the other, with a fetch that only writes down what it is asked for: it may be asked for none of the forbidden ones, and for all of the others."""
import contextlib, itertools, json, os, sys, tempfile
import numpy as np
import stream as t, forbid
from sources import SRC, V
ROWS = [l.rstrip("\n").split("\t") for l in open(t.H + "/../../data/reserved.tsv") if l[0] != "#" and not l.startswith("scan\t")]; LISTED = {r[0] for r in ROWS}; BAR = {r[0]: float(r[2]) * 2 ** int(r[4]) for r in ROWS if r[2] != "none"}; GP = {r[1] for r in ROWS if r[2] != "none"}; MAPS = forbid.joined(); KEEP = {}
for l in open(t.H + "/../../data/judgeboxes.tsv"):
    f = l.rstrip("\n").split("\t")
    if l[0] != "#" and f[0] != "scroll": KEEP.setdefault(f[0], []).append((f[1], float(f[2]), np.array(f[3:6], float), np.array(f[6:9], float)))
JUDGE = {str(n).split("_")[0] for n in np.load(t.H + "/ways.npz")["name"]}; LADDER = set("PHerc0139 PHerc1667 PHerc0009B PHerc0814 PHerc0841".split())
JUDGE24 = {"PHerc0846A", "PHerc1203"}   # the 2.4 um winding judge's scrolls: whole out of all winding training since 28 December 2026
NINE = set("PHerc0125 PHerc0175B PHerc0257 PHerc0268 PHerc0483A PHerc0490A PHerc0490B PHerc0813 PHerc1203".split())   # the second judge's scrolls (data/judge2.tsv), by hand too: whole out of all winding training since 28 December 2026
Q = []; um0 = lambda v: v["um"] / 2 ** v["level"]; side = lambda v: 2457.6 / um0(v)
def ask(what, scroll, v, lo, want): Q.append((what, scroll, dict(v, piece=128), np.array(lo, float), want))
for scan, scroll, bar, last, level, um, *_ in ROWS:   # every bar
    if bar == "none": continue
    q = 2 ** int(level); b = float(bar) * q; v = V(f"{scan}-x", float(um) * 1.0, "ash", int(level)); e = side(v); KB = KEEP.get(scroll, [])
    free = lambda z: next(((z, y, x) for y in range(500, 12000, 600) for x in range(500, 12000, 600) if all(k == scan and not ((np.array([z, y, x]) < B + 3000 / kum + 5).all() and (np.array([z, y, x]) + e > A - 3000 / kum - 5).all()) for k, kum, A, B in KB)), None)
    if b == 0: [ask("a scan barred whole", scroll, v, (z, 4000, 4000), True) for z in (0, 100, 5000, 20000)]; continue
    for what, z in (("far above the bar", b + 2000), ("first voxel on the bar", b), ("first voxel one above", b + 1), ("reaches over it by half", b - e / 2), ("reaches over it by one voxel", b - e + 1), ("last voxel just under it, its pieces over it", b - e - 1)): [ask(what, scroll, v, (z, y, x), True) for y, x in ((500, 500), (3000, 3000), (6000, 2000))]
    p = free(b - e - 133 * 2 ** int(level))
    if p: ask("clear of the bar and its pieces", scroll, v, p, scroll in {"PHerc1218"} | JUDGE24 | NINE)   # (but those, which are closed whole)
for s in ("PHerc0332", "PHerc1451", "PHerc0500P2"):   # the test scrolls and the sealed box's, any scan
    for scan, um in (("20251211183505-2.399um", 2.399), ("20231117143551-7.91um", 7.91), ("20990101000000-9.6um", 9.6)): [ask("a test scroll", s, V(scan, um, "ash"), lo, True) for lo in ((0, 0, 0), (3000, 3000, 3000), (30000, 9000, 9000))]
for scroll, L in KEEP.items():   # every judge's box, on every scan that can be reached
    if scroll == "PHerc0500P2": continue   # (barred whole)
    for k, kum, a, b in L:
        S = [(k, kum, np.eye(3, 4))] + [(o, None, np.array(M)) for o, M in MAPS.get(scroll, {}).get(k, {}).items()]
        for scan, um, M in S:
            if um is None: um = kum / abs(np.linalg.det(M[:, :3])) ** (1 / 3)
            v = V(f"{scan}-x", um, "ash"); e = side(v); m = 3000 / um; c = np.array([[(a, b)[i][q] for q, i in enumerate(p)] for p in itertools.product((0, 1), repeat=3)]) @ M[:, :3].T + M[:, 3]; A, B = c.min(0), c.max(0); mid = (A + B) / 2 - e / 2; ask("on a judge's box", scroll, v, mid, True); ask("its first corner", scroll, v, A - e + 1, True); ask("its last corner", scroll, v, B - 1, True)
            for q in range(3):
                for s in (-1, 1):
                    lo = mid.copy(); lo[q] = A[q] - m - e if s < 0 else B[q] + m
                    for d, w in ((-s * 40 / um, True), (s * 40 / um, False)):
                        z = lo.copy(); z[q] += d
                        if scan not in LISTED: w = True
                        if not w and (any(not (x is a) for _, _, x, _ in L) or (scan in BAR and z[0] + e + 133 >= BAR[scan]) or (scroll in GP and scan not in BAR)): continue   # (another judge's box or a bar may be near)
                        ask("on a scan that reserved.tsv does not list" if scan not in LISTED else "40 um inside its 3 mm" if w else "40 um clear of its 3 mm", scroll, v, z, w)
        ask("a scan of its scroll without a map", scroll, V("20990101000000-2.4um", 2.4), (9e5, 9e5, 9e5), True)
for s in sorted(GP): ask("a prize scroll's scan nobody has looked at", s, V("20990101000000-2.4um", 2.4), (1000, 1000, 1000), True)
for s in ("PHerc0139", "PHercMANBp", "PHerc1667"): ask("any scroll's scan that reserved.tsv does not list", s, V("20990101000000-2.4um", 2.4), (1000, 1000, 1000), True)
bad = [("sources.py", "a scan that reserved.tsv does not list", k, v["scan"]) for k, S in SRC.items() for v in S["scans"] if v["scan"].split("-")[0] not in LISTED]
LEARNT = set("PHerc0191 PHerc0211 PHerc0358".split())   # free for v3's labels since 28 December 2026, not for looks
RELEASED = set("PHerc0175A PHerc0483B PHerc0800 PHerc0826 PHerc0846B PHerc1545".split())   # for labels by v3 and for looks, 27 December 2026 (docs/forbidden.md); written here by hand, not read from forbid.py. Their judge's boxes and reserved thirds are asked about above as before
FREE = (np.array([3000.] * 3), np.array([3500.] * 3)); W = {"the test scroll": ({"PHerc0332"}, ("wind", "v3", "paint", "look", "fibre")), "the second test scroll": ({"PHerc1451"}, ("wind", "v3", "look", "fibre")), "the sealed box": ({"PHerc0500P2"}, ("wind", "v3", "paint", "look", "run", "fibre")), "the scroll closed whole": ({"PHerc1218"}, ("wind", "v3", "paint", "look", "judge2", "fibre")), "the fibre nets' judges": ({"PHerc0306B", "PHerc0343"}, ("fibre",)), "the judge's": (JUDGE - RELEASED - LEARNT - JUDGE24 - {"PHerc1218"}, ("wind", "v3", "look")), "the 2.4 um judge's": (JUDGE24, ("wind", "v3", "look")), "learnt under wind": (LEARNT, ("look",)), "the ladder's": (LADDER, ("paint", "look"))}
for l in open(t.H + "/../../data/judge2.tsv", encoding="utf8"):   # its boxes: closed for every net but the ink nets, on every scan a map leads to; 2.9 mm beside them for windings; none on a bar, near a present judge's box, or off the nine scrolls
    f = l.rstrip("\n").split("\t")
    if l[0] == "#" or f[0] == "scroll": continue
    scan = f[1].split("-")[0]; q = 2 ** int(f[2]); a = np.array(f[4:7], float) * q; b = a + 256 * q; NB = NB + 1 if "NB" in globals() else 1
    if f[0] not in NINE or scan in BAR and b[0] > BAR[scan]: bad.append(("judge2.tsv", "on a bar or another scroll", *f))
    for k, kum, A, B in KEEP.get(f[0], []):
        M = np.eye(3, 4) if k == scan else np.array(MAPS[f[0]][k][scan]); c = np.array([[(A, B)[i][x] for x, i in enumerate(p)] for p in itertools.product((0, 1), repeat=3)]) @ M[:, :3].T + M[:, 3]; g = 2990 / float(f[3])
        if (a < c.max(0) + g).all() and (b > c.min(0) - g).all(): bad.append(("judge2.tsv", "within 3 mm of the judge's box", *f))
    for o, M in [(scan, np.eye(3, 4))] + [(o, np.array(M)) for o, M in MAPS.get(f[0], {}).get(scan, {}).items() if o in LISTED]:
        m = M[:, :3] @ ((a + b) / 2) + M[:, 3]; bad += [("forbidden.tsv", "a box of the second judge is open", u, o, *f) for u in ("wind", "v3", "paint", "look", "fibre") if t.F.ask(u, f[0], o, m - 9, m + 9) is None] + [("forbidden.tsv", "beside a box of the second judge", u, o, *f) for u in ("wind", "v3", "paint", "look", "fibre") for x in ((0, 2900 / float(f[3]) * q + 128 * q, 0),) if o == scan and t.F.ask(u, f[0], o, m + x - 1, m + x + 1) is None]
if globals().get("NB") != 216: bad.append(("data/judge2.tsv", globals().get("NB")))
for who, (S, U) in W.items():   # whole scrolls, by use, and no more uses than that; every reserved scan for every net
    for s in S:
        for u in forbid.USES:
            if (t.F.scroll(u, s) is not None) != (s not in NINE if u == "judge2" else any(s in S2 and u in U2 for S2, U2 in W.values())): bad.append(("forbidden.tsv", who, s, u))
for r in ROWS: bad += [("forbidden.tsv", "over a bar", r[0], u) for u in ("ink", "wind", "v3", "paint", "look", "fibre") if r[2] != "none" and t.F.ask(u, r[1], r[0], (BAR[r[0]] + 5, 3000, 3000), (BAR[r[0]] + 9, 3100, 3100)) is None]
if len(JUDGE) != 20 or sum(map(len, KEEP.values())) != 47: bad.append(("data/judgeboxes.tsv", len(JUDGE), sum(map(len, KEEP.values()))))
for what, s, v, lo, want in Q:
    w = t.barred(dict(scroll=s), v, lo, lo + side(v), MAPS.get(s, {}))
    if (w is not None) != want: bad.append(("barred()", what, s, v["scan"], lo.round().tolist(), w))
# the stream's own process
class Fake:
    def __init__(s, D, name): s.i = -1; s.maps = {}
    @property
    def S(s): q = Q[s.i + 1]; return dict(scroll=q[1], scans=[q[2]], share=1)
    def box(s, r, hard, v, n, um): s.i += 1; q = Q[s.i]; s.maps = MAPS.get(q[1], {}); NOW[0] = q; STOP.value = s.i == len(Q) - 1; return q[3], side(q[2]) / n, None, 0
    def surfaces(s, *a): return [0], False
NOW = [None]; GOT = []; STOP = type("X", (), dict(value=False))(); real = t.Src, t.fetch, t.surfs.write
def spy(v, lo, k, n, d, c): GOT.append(id(NOW[0])); return None, "only written down"
class Src2(Fake):   # the scroll asked about is the one of the place just drawn
    @property
    def S(s): q = Q[s.i] if s.drawn else Q[min(s.i + 1, len(Q) - 1)]; return dict(scroll=q[1], scans=[q[2]], share=1)
    drawn = False
    def box(s, *a): r = Fake.box(s, *a); s.drawn = True; return r
    def surfaces(s, *a): return [0], False
t.Src, t.fetch, t.surfs.write, t.SRC = Src2, spy, lambda f, S: None, {"x": dict(share=1.)}
with tempfile.TemporaryDirectory() as D:
    t.SHM = D + "/shm"; a = t.Args(n=1024, um=2.4, hard=0, cap=1, count=0, seed=1, conns=1, fixed=0, known=0, contra=1, clear=0, part="", measure=0, pack="")
    org = t.barred
    def after(*x): r = org(*x); L_[0].drawn = False; return r   # (the next draw reads the next place's scan)
    L_ = [None]; init = Src2.__init__
    def keep(s, *x): init(s, *x); L_[0] = s
    Src2.__init__ = keep; t.barred = after; t.worker(0, D, D, ["x"], a, contextlib.nullcontext(), STOP, contextlib.nullcontext()); rows = open(D + "/drawn.tsv").read().splitlines()
G = set(GOT); bad += [("the stream", q[0], q[1], q[2]["scan"], q[3].round().tolist(), "fetched") for q in Q if q[4] and id(q) in G] + [("the stream", q[0], q[1], q[2]["scan"], q[3].round().tolist(), "not fetched") for q in Q if not q[4] and id(q) not in G]
if len(rows) != len(Q): bad.append(("the stream", f"{len(rows)} places written down of {len(Q)}"))
n = {}; [n.setdefault((q[4], q[0]), []).append(q) for q in Q]; [print(f"  {'refused   ' if w else 'let through'} {len(x):4d}  {k}") for (w, k), x in sorted(n.items(), key=lambda y: not y[0][0])]
print(f"{len(Q)} places, {sum(q[4] for q in Q)} forbidden; the stream's process asked for {len(GOT)} fetches; {len(bad)} wrong"); [print("  WRONG", b) for b in bad[:20]]; sys.exit(bool(bad))
