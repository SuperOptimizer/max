#!/usr/bin/env python3
"""ranks.py TABLE.json TABLE.json ..: one strip's impossible ground beside that of the others, kind by kind.

The first table (geocheck.py table) is the new strip's. Shares are of the trusted and likely ground, in percent. A line
ends in OVER where the new strip lies above every other one, and the last line says whether it is worse than their range.
"""
import json, os, sys

NOTED = ("OUT", "PRESSED", "LEFT", "CORE", "ALL")


def shares(p):
    T = json.load(open(p)); a = T["area"]; g = a["3"] + a["2"]; K = T["kinds"]
    r = {k: (v["trusted"] + v["likely"]) / g * 100 for k, v in K.items()}
    r["ALL on trusted"] = K["ALL"]["trusted"] / a["3"] * 100; return g, a["1"], r


if __name__ == "__main__":
    name = lambda p: os.path.basename(os.path.dirname(os.path.abspath(p))); g, b, new = shares(sys.argv[1]); old = {name(p): shares(p)[2] for p in sys.argv[2:] if name(p) != name(sys.argv[1])}
    print(f"{name(sys.argv[1])}: {g:.0f} cm2 trusted and likely, {b:.0f} bridged; beside {len(old)} strips"); over = []
    for k, x in new.items():
        v = sorted((o.get(k, 0), n) for n, o in old.items()); w = x > v[-1][0]; over += [k] if w and k not in NOTED[:4] else []
        print(f"{k:15s} {x:6.2f} %   others {v[0][0]:.2f} to {v[-1][0]:.2f} ({v[-1][1]}), middle {v[len(v) // 2][0]:.2f}{'   OVER' if w else ''}")
    print("WORSE THAN THE RANGE: " + ", ".join(over) if over else "within the range")
