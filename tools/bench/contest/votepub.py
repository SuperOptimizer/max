"""votepub.py HOME SLABS.txt OUT INFO.json: the packed WSM v3 votes of a scroll's slabs (HOME/K.*.zst, compact.py's) as a folder for others, for tools/atlas/pub.py: hard links slabNN/, slabs.tsv, readvotes.py, README.txt, files.tsv. INFO: scroll volume um level sense bar (0: none) reserved date commit (or absent: not known) strip (the name of the strip laid from them; empty: none yet) never (a list's file, or absent) notice (publish.py's, or absent) more (a sentence, or absent). Every packed file is compared with its slab's sums.txt first. RESERVED and the lower part never share a folder"""
import sys, os, re, json, hashlib, subprocess, numpy as np; from concurrent.futures import ThreadPoolExecutor
H, SL, O, I = sys.argv[1], sys.argv[2], sys.argv[3], json.load(open(sys.argv[4])); E = ("dphi.zst", "lab.u8.zst", "labt.zst", "g.zst", "s.zst", "tsv.zst", "pap.zst"); os.makedirs(O, exist_ok=True); T = [tuple(map(int, l.split())) for l in open(SL) if l.strip()]; vox = 2 << I["level"]
assert I["reserved"] == ("RESERVED" in O); T = [t for t in T if os.path.exists(f"{H}/{t[0]}.sums.txt")]; assert T; bar = I["bar"]; sha = lambda p: hashlib.file_digest(open(p, "rb"), "sha256").hexdigest()
assert I["reserved"] or not bar or all(t[1] + 616 <= bar + 1 or t[1] + 744 <= bar + 128 for t in T), "a slab above the bar in the lower part's folder"
SE = {t[0]: int(open(f"{H}/{t[0]}.sense").read()) if os.path.exists(f"{H}/{t[0]}.sense") else I["sense"] for t in T}; OT = [k for k in SE if SE[k] != I["sense"]]
nm = {t[0]: f"slab{t[0] - min(u[0] for u in T):02d}" for t in T}
def one(t):
    k = t[0]; d = f"{O}/{nm[k]}"; os.makedirs(d, exist_ok=True); S = {l.split()[1].split(".", 1)[1]: l.split()[0] for l in open(f"{H}/{k}.sums.txt")}; R = []
    for e in E:
        p, q = f"{H}/{k}.{e}", f"{d}/{e}"; h = sha(p); assert S.get(e, h) == h, p; assert e in S or e == "pap.zst", (k, e, "not in sums.txt")
        if not os.path.exists(q): os.link(p, q)
        R.append((f"{nm[k]}/{e}", os.path.getsize(q), h))
    p, q = f"{H}/{k}.grit.npy", f"{d}/grit.npy"; os.path.exists(q) or os.link(p, q); R.append((f"{nm[k]}/grit.npy", os.path.getsize(q), sha(q))); return R
with ThreadPoolExecutor(6) as x: R = [r for q in x.map(one, sorted(T)) for r in q]
with open(O + "/slabs.tsv", "w") as f:
    f.write("folder\tz\ty\tx\tnz\tny\tnx\tsense\n"); [f.write(f"{nm[k]}\t{z}\t{y}\t{x}\t744\t{ny}\t{nx}\t{SE[k]}\n") for k, z, y, ny, x, nx in sorted(T)]
open(O + "/readvotes.py", "w").write('''"""readvotes.py FOLDER/slabNN PLANE: one plane of a slab: its patches and their phase, as arrays; python3, numpy and the program zstd"""
import sys, os, subprocess, numpy as np
D, Z = sys.argv[1].rstrip("/"), int(sys.argv[2]); _, _, _, nz, ny, nx = next(l.split("\\t")[1:7] for l in open(os.path.dirname(os.path.abspath(D)) + "/slabs.tsv") if l.startswith(os.path.basename(D) + "\\t")); h = [int(v) // 2 for v in (nz, ny, nx)]; n = h[1] * h[2]
def un(e, skip, count):   # count bytes of a packed file, after skip bytes
    p = subprocess.Popen(["zstd", "-q", "-d", "-c", f"{D}/{e}.zst"], stdout=subprocess.PIPE)
    while skip: skip -= len(p.stdout.read(min(skip, 1 << 24)))
    b = p.stdout.read(count) if count else p.stdout.read(); p.kill(); return b
lab = np.frombuffer(un("lab.u8", Z * n, n), "u1").reshape(h[1:]); phase = np.cumsum(np.frombuffer(un("dphi", Z * n, n), "i1").reshape(h[1:]), axis=1, dtype="i1")   # 256 steps a turn
b = un("labt", 0, 0); i = b[:80].index(b"\\n") + 1; bz, by, bx = map(int, b[:i].split()[1:]); at = np.frombuffer(b, "i8", bz * by * bx + 1, i); tab = np.frombuffer(b, "i4", -1, i + 8 * len(at)); y, x = np.indices(h[1:]) // 16
patch = np.where(lab > 0, tab[np.minimum(at[(Z // 16 * by + y) * bx + x] + lab.astype("i8") - 1, len(tab) - 1)], -1)   # -1: none
print("cells", h, "| with a patch", round(float((patch >= 0).mean()), 3), "| patches in this plane", len(np.unique(patch)) - 1)
if len(sys.argv) > 3: np.savez_compressed(sys.argv[3], patch=patch, phase=phase)
''')
ST = f"The unwrapped strip made from it, with grades of trust, is segments/{I['strip']}." if I.get("strip") else "When this was written no strip had been laid from it yet; segments/ holds it once it is."; gb = sum(r[1] for r in R) / 1e9; part = f"RESERVED: slabs from the part of the scroll held back for the Grand Prize (z {bar:,} and up of the level read). Nobody who enters the prize may train on anything in this folder." if I["reserved"] else f"Only the part below the reserved one (z under {bar:,} of the level read)." if bar else "The whole height of the scroll; it has no reserved part."
nv = f"\nNever to be trained on, by our own rule: the boxes in never.tsv (places that judges use).\n" if I.get("never") else ""
if I.get("notice"): nv += "\nNEVER TRAIN: " + I["notice"].rstrip() + "\n"
if I.get("never"): open(O + "/never.tsv", "w").write(open(I["never"]).read())
open(O + "/README.txt", "w").write(f"""{I['scroll']}: what the Winding Surface Model v3 says of the scan, packed ({gb:.1f} GB, {len(T)} slabs)

{part}
{nv}
WHAT IT IS. The net (WSM v3 by ScrollPrize, huggingface.co/scrollprize/winding_surface_model_v3, weights unchanged) reads the scan in cubes and gives each voxel its phase: how far it lies between one winding and the next. Here the overlapping cubes' answers are voted into one volume a slab, cut into patches (connected ground whose phase is smooth), with links between patches. It is a machine's raw answer, not an unwrap: it holds mistakes, and it says which fraction of a turn a voxel lies at, not which turn. {ST}{' ' + I['more'] if I.get('more') else ''}
Scan: {I['volume']}{f", level {I['level']}" if I['level'] else ""}, voxel {I['um']} um. Made {I['date']}.

SETTINGS. Cubes of 192^3 voxels in four grids shifted against each other, a cube every 154 voxels; slabs of 744 planes, one every 616, so neighbours share 128. Sense of winding {I['sense']}{', but slabs ' + ', '.join(sorted(nm[k][4:] for k in OT)) + ' were voted with the other one (slabs.tsv). Only the links over the cut know the sense, the line where the direction from the middle passes from 2047 to 2048: in those slabs their k is off by twice the sense. To mend it: where one patch of a link has s in 1024 .. 2047 and the other in 2048 .. 3071, k -= 2 x (the sense it was voted with) x (1 when b is the one from 2048 on, -1 when a is)' if OT else ''}. Vote: uwk vote --keep 2 --lam .1. Program: github.com/SuperOptimizer/max{', commit ' + I['commit'] if I.get('commit') else ''}, number formats of the 8-bit set wsm-dec8.

FILES. slabs.tsv: folder, first voxel z y x, size nz ny nx, in voxels of the scan, and the sense of winding it was voted with. All volumes are in cells of 2 voxels: nz/2 x ny/2 x nx/2, z slowest. In each slab's folder (zstd):
  dphi.zst     int8 a cell: the phase, 256 steps a turn, written as steps along x (add them up along x, in 8 bits); 0 where there is no patch
  lab.u8.zst   uint8 a cell: which patch of its block of 16^3 cells; 0: none
  labt.zst     the table from (block, label) to the patch's number: a line "uwl1 BZ BY BX", BZ*BY*BX+1 int64 offsets, then int32 numbers
  g.zst        patches and links: a line "uwv1 PATCHES LINKS", an int32 of cells for each patch, then for each link int32 a, int32 b, int32 k, float32 w: patch b lies k turns on from a, with weight w
  s.zst        int32 for each patch: its direction from the scroll's middle, 4096 steps around
  tsv.zst      the cubes the vote was made of: kept or not, offset, worth, first cell
  pap.zst      a bit a cell, the first 308 planes: is there papyrus (the scan's mean 85 and over)
  grit.npy     uint8 for each block of 32^3 voxels: the share of very bright voxels (mineral grain), 255 = all
readvotes.py SLABFOLDER PLANE [OUT.npz] reads one plane as patches and phase. files.tsv: size and sha256 of every file.
""")
for n in ("slabs.tsv", "readvotes.py", "README.txt") + (("never.tsv",) if I.get("never") else ()): R.append((n, os.path.getsize(f"{O}/{n}"), sha(f"{O}/{n}")))
open(O + "/files.tsv", "w").write("file\tbytes\tsha256\n" + "".join(f"{a}\t{b}\t{c}\n" for a, b, c in R)); print(f"{len(R)} files, {gb:.2f} GB, {len(T)} slabs\nVOTEPUB DONE")
