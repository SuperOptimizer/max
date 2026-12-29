"""tests/mkjoin.py: tools/mkjoin.py's shares and refusals"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from mkjoin import join, shares
L = lambda n, i, b, v="v", h="-": [n, f"/root/lab/ct/{v}.zarr/0", "-", "-", h, "1", "9.6", f"scroll:X x; ink {i} blank {b} cm2, 9 cells", f"set/{n}.zarr,set/{n}-c8.zarr", "1"]
M = ["p4-maps", "/root/p4/ct/2", "a,b", "c", "/root/lab/data/holdout-p4.tsv", "1", "9.6", "maps"]; B = [L("a", 10, 40), L("s", .5, .5), L("p4", 20, 80), M]; C = {"a": 3000, "s": 10, "p4": 9000, "b": 4000}
def near(a, b): assert abs(a - b) < 1e-6, (a, b)
S, w = shares(B, C, 50000, 30); near(S["p4-maps"], .15); near(S["p4"], .25); near(sum(S.values()), 1); near(S["s"], 30 * 10 / 50000); assert w["s"] == "at the cap" and w["p4"] == "at the cap"
S, w = shares(B, C, 1000, 1e9); near(S["a"] / S["s"], 50)   # by cm2 where nothing binds
R = join(B, [L("b", 5, 20)]); assert [r[0] for r in R] == ["a", "s", "p4", "b", "p4-maps"] and R[3][8] == "/root/lab/set/b.zarr,/root/lab/set/b-c8.zarr"; S, w = shares(R, C, 1000, 1e9); near(S["b"] / S["a"], .5)
assert [r[0] for r in join(B, [L("a", 99, 1)])] == ["a", "s", "p4", "p4-maps"]
S, w = shares(B, {**C, "s": 2000}, 50000, 30, 1.); near(S["s"], 2000 / 50000); assert w["s"] == "at the floor"
S, w = shares(R, C, 50000, 1e9, 1., {"b": .03}); near(S["b"], .03); near(sum(S.values()), 1); assert w["b"] == "at the cap"
def refused(f):
    try: f()
    except SystemExit: return True
assert refused(lambda: shares(B, C, 50000, .5)) and refused(lambda: shares(B, {**C, 's': 45000}, 50000, 30, 1.)) and refused(lambda: join(B, [L("x", 1, 1, "20250521151225-8.640um")])) and refused(lambda: join(B, [L("frag6", 1, 1)])) and refused(lambda: join(B, [L("q", 1, 1, "20251217075048-2.399um")])) and refused(lambda: join(B, [L("q", 1, 1)[:9]]))
assert not refused(lambda: join(B, [L("q", 1, 1, "20251217075048-2.399um", "/root/lab/data/holdout-1667.tsv")])); print("ok")
import os, subprocess, sys
q = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../tools/mkjoin.py"), "b", "o", "c", "1", "2", "--cap", "x=10"], capture_output=True, text=True); assert q.returncode and "under 1" in q.stderr   # a cap is a fraction, not per cent
print("ok, caps")
T = L("frag", 200, 900); T[7] = T[7].replace("scroll:X", "SOFT scroll:X"); R = join(B, [T]); C["frag"] = 14000
S, w = shares(R, {**C, "a": 30000}, 100000, 3., 0.); near(S["frag"], .42); near(sum(S.values()), 1); near(sum(S[k] for k in ("a", "s", "p4")), .43); assert "fragment" in w["frag"]   # three passes of it, under half
S, w = shares(R, {**C, "a": 90000, "p4": 90000}, 40000, 3., 0.); near(S["frag"], .5); near(sum(S.values()), 1)
T2 = L("frag2", 2, 9); T2[7] = T2[7].replace("scroll:X", "SOFT scroll:X"); S, w = shares(join(R, [T2]), {**C, "a": 90000, "p4": 90000, "frag2": 7000}, 40000, 3., 0.); near(S["frag"], 2 * S["frag2"]); near(S["frag"] + S["frag2"], .5)   # by cells: as many passes each
assert refused(lambda: shares(R, C, 20000, 3., 1.)); print("ok, inked fragments")
