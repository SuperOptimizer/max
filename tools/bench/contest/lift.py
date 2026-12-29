"""lift.py SCROLL --reserved-read: the part of a scroll above its first barred slice, for unwrapping and reading ONLY (docs/wsm.md, "Above the bar"; 2026-12-26). Without the switch it refuses.
From the working folder /root/SCROLL (whose settings were fixed below the bar) it makes /root/SCROLL-RESERVED: the same programs with the same settings; only the refusal of files above the bar is lifted, up to the volume's last slice, and only in that copy. Slabs, mask and centre line come from pkg/SCROLL-RESERVED-*. Everything it makes stays in folders and files with RESERVED in the name; RESERVED.json says from which z on. tools/reserved.py, src/allow.c, data/reserved.tsv and the training lists' checks know nothing of this switch"""
import sys, os, json, shutil
if "--reserved-read" not in sys.argv: raise SystemExit("lift.py: slices above the bar are not read without --reserved-read (unwrapping and reading only, never training)")
S = sys.argv[1]; R = "/root"; C = json.load(open(f"{R}/pkg/{S}.json")); A, D = f"{R}/{S}", f"{R}/{S}-RESERVED"; Q = C["q"]; end = -(-C["shape"][0] // Q) * Q; os.makedirs(D, exist_ok=True)
if not os.path.exists(D + "/max"): shutil.copytree(A + "/max", D + "/max", symlinks=True, ignore=shutil.ignore_patterns("out", "__pycache__"))
P = D + "/max/tools/bench/p3/"
def sub(f, a, b): t = open(P + f, encoding="utf-8").read(); assert t.count(a) == 1 or b in t, (f, a, t.count(a)); open(P + f, "w", encoding="utf-8").write(t.replace(a, b))
UP = C.get("upto", 0); sub("whole9.py", f"if k[0] * Q >= {UP}: die(" if UP else f"if (k[0] + 1) * Q > {C['bar']}: die(", f"if (k[0] + 1) * Q > {end}: die("); UP and sub("whole9.py", f"shard(k), die, {UP})", "shard(k), die)"); sub("onepiece.py", f"* (128 << (L - 2)) <= {C['bar']}]", f"* (128 << (L - 2)) <= {end}]"); sub("whole9.py", "lo, hi, k0 = min(T), max(T), int(os.environ[\"K0\"])", "lo, hi, k0 = int(os.environ.get(\"KLO\", min(T))), max(T), int(os.environ[\"K0\"])")
for a in ("bin", "w.pt.zst", "wsm-dec8.set", "cut1e-9.npz", "tozarr.py", "jprep.py", "pkg"): os.path.lexists(f"{D}/{a}") or os.symlink(os.path.realpath(f"{A}/{a}"), f"{D}/{a}")
for a in ("home", "logs", "w", "J"): os.makedirs(f"{D}/{a}", exist_ok=True)
for a, b in (("slabs.txt", "-slabs.txt"), ("umb0.txt", "-umb.txt"), ("mask.bin", "-mask.bin")): shutil.copy(f"{R}/pkg/{S}-RESERVED{b}", f"{D}/{a}")
shutil.copy(A + "/w/sense", D + "/w/sense"); shutil.copy(A + "/env9.sh", D + "/env9.sh")
m = dict(RESERVED=True, scroll=S, scan=C["url"], first_reserved_z=C["bar"], use="unwrapping and reading only; no training in any form, no labels, no teacher's maps, no choice of settings, no looks or measurements for synthetic scrolls", said="2026-12-26: 'unwrap the entire scrolls its fine'; 'we will jsut be careful not to train on them'")
for d in (D, D + "/home", D + "/J"): json.dump(m, open(d + "/RESERVED.json", "w"), indent=1)
C["bar_lifted_to"] = end; json.dump({**C, "reserved": m}, open(f"{R}/pkg/{S}-RESERVED.json", "w"), indent=1); print("lifted", S, "from", C["bar"], "to", end, "in", D)
