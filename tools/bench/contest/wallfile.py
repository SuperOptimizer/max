"""wallfile.py SCROLL FOLDER UM OUT [NP 10]: for a strip that is out already: the scan's own wall on it (wall.py) as one small file more, wall.npz, with README.txt and files.tsv that name it, in OUT/SCROLL/FOLDER for tools/atlas/pub.py --grow README.txt,files.tsv. The strip's own files stay as they are. A strip from before the layer "air" gets that too (airdown.py), in the same file.
Environment: RIMVOL="FILE.u8 NZ,NY,NX": the scan at an eighth, for scans whose mask drew grey outwards (rimwall.py: PHerc1667); without RIMOK=1 only its figures are printed: look whether a peak stands apart under RIM before believing it. ROOT: where maps are unpacked (/root/wallwork). Needs PKG with wall.py, airdown.py, rimwall.py, and max/tools/bench/p3/mappack.py"""
import sys, os, json, hashlib, subprocess, numpy as np
S, F, UM, OUT = sys.argv[1:5]; NP = sys.argv[5] if len(sys.argv) > 5 else "10"; H = os.path.dirname(os.path.abspath(__file__)); W = os.environ.get("ROOT", "/root/wallwork") + f"/{S}-{F}"; D = f"{OUT}/{S}/{F}"; U = f"https://dl.ash2txt.org/community-uploads/forrest/volcomp/{S}/segments/{F}/"; MP = os.environ.get("MAPPACK", "/root/max/tools/bench/p3/mappack.py")
os.makedirs(W, exist_ok=True); os.makedirs(D, exist_ok=True); O = W + "/m"; env = dict(os.environ, UM=UM, PYTHONWARNINGS="ignore"); sha = lambda b: hashlib.sha256(b).hexdigest()
def get(n): return subprocess.run(["curl", "-sSf", "--retry", "5", "-m", "900", U + n], check=True, stdout=subprocess.PIPE).stdout
def run(*a):
    r = subprocess.run([sys.executable, *a], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True); print(r.stdout[-1500:], flush=True); assert r.returncode == 0, a; return r.stdout
fl = get("files.tsv").decode(); L = [l.split("\t") for l in fl.splitlines()]; assert L[0] == ["path", "bytes", "sha256"]; hs = {l[0]: l[2] for l in L[1:]}; R = get("README.txt").decode(); assert "wall.npz" not in hs and "wall.npz" not in R, "it is there already"; assert sha(R.encode()) == hs["README.txt"]
if not os.path.exists(O + ".txt"):
    with open(O + ".map", "wb") as f:
        for p in sorted(k for k in hs if k.startswith("map/unroll.map")): b = get(p); assert sha(b) == hs[p], p; f.write(b)
    subprocess.run([sys.executable, MP, "unpack", O + ".map", O], check=True, stdout=subprocess.DEVNULL); os.remove(O + ".map")
open(O + ".umb", "wb").write(get("centre-line-z-y-x.txt")); h, w = map(int, open(O + ".txt").read().split()[:2]); old = not os.path.exists(O + ".air.u8"); m = lambda e: np.fromfile(O + e, "u1").reshape(h, w)
if not os.path.exists(O + ".g1.u8"): m(".g.u8").tofile(O + ".g1.u8")   # the grades as they are out
if old and not os.path.exists(O + ".air.json"): run(H + "/airdown.py", O, NP)
elif not os.path.exists(O + ".air.json"): json.dump({}, open(O + ".air.json", "w"))
G1 = m(".g1.u8"); mm2 = (float(open(O + ".txt").read().split()[4]) * 2e-4 * float(UM)) ** 2; A = m(".air.u8") if not os.path.exists(O + ".wall.u8") else None
if A is not None: A.tofile(O + ".air0.u8"); run(H + "/wall.py", O, O + ".umb", NP)
wall = m(".wall.u8") > 0; rim = 0
if os.environ.get("RIMVOL"):
    print(run(H + "/rimwall.py", O, *os.environ["RIMVOL"].split(), NP)); r = (m(".rim.u8") > 0) & (G1 > 1); rim = float((r & ~wall).sum() * mm2)
    if os.environ.get("RIMOK") != "1": print("look at the distances, then again with RIMOK=1"); sys.exit(3)
    wall |= r
air = m(".air0.u8") > 0; c = [float((wall & (G1 == k)).sum() * mm2) for k in (3, 2)]; tot = float((G1 > 1).sum() * mm2); a = [float((air & (G1 == k)).sum() * mm2) for k in (3, 2)]
np.savez_compressed(D + "/wall.npz", wall=wall.astype("u1"), **({"air": air.astype("u1")} if old else {}))
t = f"  - THE SCAN'S OWN WALL, found after this strip went out: {sum(c):.0f} cm2 of the trusted and most likely ground ({100 * sum(c) / tot:.1f} %) lie on the thin shell that the scan's mask left round the scroll, mostly where the outermost turns are broken off. No papyrus is there.\n    The grades still call it papyrus; wall.npz marks it. Write no ink there, and no label \"no ink\" either.\n" if sum(c) >= .5 else f"  - The scan's own wall, the thin shell that its mask left round the scroll, was looked for after this strip went out: {sum(c):.1f} cm2 of the followed ground lie on it (wall.npz).\n"
if old: t += f"  - NOTHING THERE: on {sum(a):.0f} cm2 of the trusted and most likely ground the scan shows air, or lies outside its mask, over a patch wider than 1 mm: holes, rims, lines drawn past the end of the papyrus. The grades still call it papyrus; the array air in wall.npz marks it, on bridged ground too. No ink and no label there either.\n"
f = f"  wall.npz                 numpy: wall, 1 on the scan's own wall{'; air, 1 where the scan shows nothing' if old else ''}; {h:,} rows x {w:,} columns as in the map (the strips hold the columns the other way round)\n"
for k, v in (("KNOWN FAULTS\n", t), ("  files.tsv", None)): assert R.count("\n" + k) == 1, k
R = R.replace("\nKNOWN FAULTS\n", "\nKNOWN FAULTS\n" + t).replace("\n  files.tsv", "\n" + f + "  files.tsv"); open(D + "/README.txt", "w", newline="").write(R)
hs["README.txt"] = sha(R.encode()); q = open(D + "/wall.npz", "rb").read(); new = [["wall.npz", str(len(q)), sha(q)]]
open(D + "/files.tsv", "w", newline="").write("\n".join("\t".join(l) for l in [L[0]] + [[l[0], str(len(R.encode())), hs["README.txt"]] if l[0] == "README.txt" else l for l in L[1:]] + new) + "\n")
json.dump(dict(scroll=S, folder=F, wall=[round(v, 1) for v in c], rim_only=round(rim, 1), air=[round(v, 1) for v in a] if old else None, followed=round(tot, 1)), open(W + "/wallfile.json", "w")); print("WALLFILE", open(W + "/wallfile.json").read(), len(q), "bytes")
