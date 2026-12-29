"""pick.py saves|z2saves|pick: M's (or Z2's) saves at the card time of the small net's 30, 35 and 40 thousand steps, the nearest ones; pick: Muon wins if it has 3 points and two paired errors less than Z0 at .61 mm on the taught boxes, at equal windows and at equal card time;
hold if AdamW at 6e-4 or 1e-3 came more than half of the way from 28.7 to Muon's 15.7 on the eight boxes (22.2 or less)"""
import re, sys
S = "/root/spot/job/v/st/"; T = {l.split()[0]: float(l.split()[1]) for l in open(S + "times.txt")}
def near(n, r): return " ".join(f"{n}-{min(40000, max(2500, int(k / r / 2500 + .5) * 2500)):06d}" for k in (30000, 35000, 40000))
if sys.argv[1] == "saves": print(near("M", max(1, T["smallM"] / T["small"])))
elif sys.argv[1] == "z2saves": m = "M" if open(S + "optimiser").read().strip() == "muon" else ""; print(near("Z2", T["big" + m] / T["small" + m]))
else:
    t = open(S + "first.txt").read().split("unseen:")[0]; o = {}
    for n in ("M", "Mtime"): l = [x for x in t.splitlines() if x.split()[:1] == [n]][0]; o[n] = tuple(map(float, re.findall(r"([-+][ \d.]+) \+-([ \d.]+)", l.split("less Z0")[1])[1]))
    win = all(d <= -3 and -d >= 2 * e for d, e in o.values()); r = {l.split()[0]: float(l.split()[3]) for l in open(S + "rates.txt") if "no reading" not in l}; best = min([r[k] for k in r if k.startswith("O8A")] or [99])
    print("hold" if best <= 22.2 else "muon" if win else "adamw", "| M less Z0 at equal windows and at equal card time:", o, "| eight boxes:", r)
