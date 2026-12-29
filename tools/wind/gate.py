"""gate.py DATA NAME ..: runs before any training; a source that fails stays out of it (docs/unroll.md has the limits, written before the first run). A source that fails one line alone, and by no more than half as much again as the limit allows, comes in at half weight (narrow). No source left: exit 3 and nothing is trained. For each source: 24 boxes of 512^3 from places by chance show how far its surfaces lie from their sheets' middles; that one shift is taken off (DATA/off.json);
8 more boxes at other places, measured the same way and not told of the shift, must then lie in the middle once it is taken off them. For Paris 4 besides: the July fit against what people checked (fitcheck.py). --add: more sources beside those already judged. Writes DATA/gate.json; run.sh starts no net without it. GATEN=6,3 takes fewer boxes, for a trial of this program only: such a pass does not count. gate.py test: the limits themselves on made-up figures"""
import json, os, re, shutil, subprocess, sys
import numpy as np
from sources import SRC, allowed
from stream import contra
H = os.path.dirname(os.path.abspath(__file__))
LIM = dict(agree=("neighbouring sheets a turn apart in number, share", ">=", .93), shift=("the source's own shift, um", "abs", 40), left=("after the shift: middle of 8 other boxes, um", "abs", 12), wide=("boxes within 30 um of the middle after the shift, share", ">=", .75), contra=("rays on which surfaces contradict each other, middle box", "<=", .08), known=("papyrus with a turn, middle box", ">=", .30))
FIT = {"same_windings": ("points on one winding, both clearly on a sheet: neighbours on wrong turns", "<=", .02), "relative_windings": ("points a known number of windings apart, both clearly on a sheet: wrong", "<=", .04), "abs_winding": ("numbered windings, both clearly on a sheet: wrong", "<=", .04), "patch_wrong": ("points of a checked patch, clearly on a sheet, on another turn than the rest of it", "<=", .02), "patch_found": ("points of the patches with a sheet of the fit near them", ">=", .80), "patch_off": ("from the patch to the fit, middle, um", "abs", 30), "patch_wide": ("the same, 10 to 90 % of the points, um", "abs", 60)}
def ok(v, op, l): return v is not None and np.isfinite(v) and (abs(v) <= l if op == "abs" else v >= l if op == ">=" else v <= l)
def judge(name, L, V):
    bad = 0
    for k, (say, op, l) in L.items(): g = ok(V.get(k), op, l); bad += not g; print(f"  {'ok  ' if g else 'FAIL'} {name:7s} {say}: {V.get(k) if V.get(k) is None else round(float(V[k]), 4)} (limit {'+-' if op == 'abs' else op}{l})", flush=True)
    return not bad
def narrow(L, V):   # one line failed, and narrowly: as shares, 1 - v against 1 - limit where more is better
    F = [(op, l, V.get(k)) for k, (_, op, l) in L.items() if not ok(V.get(k), op, l)]
    if len(F) != 1 or F[0][2] is None or not np.isfinite(F[0][2]): return False
    op, l, v = F[0]; return bool(1 - v <= 1.5 * (1 - l) if op == ">=" else abs(v) <= 1.5 * l)
def boxes(D, s, n, seed):   # n measured boxes of a source -> their figures
    f = D + "/drawn.tsv"; at = os.path.getsize(f) if os.path.exists(f) else 0; subprocess.run([sys.executable, H + "/stream.py", D, D + "/m", "--n", "512", "--workers", str(min(n, os.cpu_count() // 2)), "--count", str(n), "--only", s, "--measure", "1", "--seed", str(seed), "--cap", "9999"], check=True, stdout=subprocess.DEVNULL, timeout=1500); shutil.rmtree(D + "/m", ignore_errors=True); R = []
    for l in open(f).read()[at:].splitlines():
        q = l.split("\t")
        if q[12] == "used" and q[3] == s: g = lambda p: float(re.search(p, q[16])[1]); R.append((g(r"middle (-?[\d.]+) um"), contra(q[16]) if "same turn again" in q[16] else np.nan, g(r"known ([\d.]+)")))
    return np.array(R).reshape(-1, 3)
def main():
    n1, n2 = map(int, os.environ.get("GATEN", "24,8").split(","))
    D, S = sys.argv[1], [x for x in sys.argv[2:] if x != "--add"]; allowed(S); f = D + "/off.json"; good = {}; out = {}
    for s in S:
        off = json.load(open(f)) if os.path.exists(f) else {}; off.pop(s, None); json.dump(off, open(f, "w")); M = json.load(open(f"{D}/{s}/meta.json")); V = dict(agree=M["agree"])
        if not ok(M["agree"], *LIM["agree"][1:]) and not narrow({"agree": LIM["agree"]}, V): good[s] = judge(s, {"agree": LIM["agree"]}, V); out[s] = V; continue   # (out already: no boxes)
        a = boxes(D, s, n1, 101)
        if len(a) >= n1 / 2: m = float(np.median(a[:, 0])); b = boxes(D, s, n2, 202); off[s] = dict(off=round(m / 2.4, 1)); json.dump(off, open(f, "w")); V |= dict(shift=m, contra=np.median(a[:, 1]), known=np.median(a[:, 2])) | (dict(left=np.median(b[:, 0]) - m, wide=np.mean(np.abs(b[:, 0] - m) <= 30)) if len(b) else {})
        rows = [l.split("\t") for l in open(D + "/drawn.tsv") if l.split("\t")[3] == s]; print(s, "places drawn", len(rows), "used", sum(r[12] == "used" for r in rows), "kept out as contradicting", sum(r[12].startswith("surfaces contradict") for r in rows)); print(s, len(a), "boxes, one by one, um:", a[:, 0].round().astype(int).tolist()); out[s] = {k: None if v is None else float(v) for k, v in V.items()}; good[s] = judge(s, LIM, V) or .5 * narrow(LIM, V)
    if "p4" in S: subprocess.run([sys.executable, H + "/fitcheck.py", D], check=True); V = json.load(open(D + "/p4/fitcheck.json")); out["p4 fit"] = V; good["p4"] = min(good["p4"], judge("p4", FIT, V) or .5 * narrow(FIT, V))
    if "--add" in sys.argv: G = json.load(open(D + "/gate.json")); [good.setdefault(s, 0 if s in G["failed"] else .5 if s in G.get("half", []) else 1) for s in G["passed"] + G["failed"]]; out = G["figures"] | out; S = list(good)
    P = [s for s in S if good[s]]; n = len({SRC[s]["scroll"] for s in P}); go = n >= 1 and n1 >= 24 and n2 >= 8
    json.dump(dict(go=bool(go), passed=P, half=[s for s in P if good[s] < 1], failed=[s for s in S if not good[s]], boxes=[n1, n2], figures=out), open(D + "/gate.json", "w"), indent=1); print("GATE: in", ",".join(P) or "none", "| of these at half weight", ",".join(s for s in P if good[s] < 1) or "none", "| out", ",".join(s for s in S if not good[s]) or "none", f"| {n} scrolls" + ("" if go else ": NOTHING IS TRAINED")); sys.exit(0 if go else 3)
def test():
    g = dict(agree=.95, shift=-22, left=3, wide=.9, contra=.02, known=.5); assert judge("good", LIM, g)
    for k, v in dict(agree=.9, shift=55, left=-14, wide=.5, contra=.2, known=.1).items(): assert not judge("bad", LIM, g | {k: v}); assert not judge("none", LIM, {a: b for a, b in g.items() if a != k}); assert not judge("nan", LIM, g | {k: float("nan")})
    g["agree"] = .92; assert narrow(LIM, g) and not narrow(LIM, g | dict(contra=.09)) and not narrow(LIM, g | dict(agree=.89)) and not narrow(LIM, g | dict(agree=.95)) and not narrow(LIM, dict(agree=.95)) and narrow(LIM, g | dict(agree=.95, contra=.11)) and not narrow(LIM, g | dict(agree=.95, contra=.13)); print("limits hold")
if __name__ == "__main__": test() if sys.argv[1:] == ["test"] else main()
