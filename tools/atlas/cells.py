"""cells.py DIR SCROLL [OUT]: the last step of the soft labels of a papyrus (docs/labels.md): DIR/lab/atlas-SCROLL.parts (tools/soft3d.py --parts by tools/atlas/ink.py, a patch a file) -> OUT/atlas-SCROLL.zarr with -c8 and .tsv (tools/soft3d.py's cells: where sheets meet, the mean of theirs).
A patch the table of sides leaves open was laid both ways (ID: +n written, ID~r: -n written): DIR/sides.json (ID -> +n or -n, why) says which one is taken; without a line there neither is, and it is counted. The parts stay as they are: the cells are read from a folder of links"""
import collections, csv, json, os, subprocess, sys, tempfile
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import ct
D, S = sys.argv[1:3]; O = sys.argv[3] if len(sys.argv) > 3 else D + "/vol"; os.makedirs(O, exist_ok=True); P = f"{D}/lab/atlas-{S.lower()}.parts"; W = json.load(open(D + "/sides.json")) if os.path.exists(D + "/sides.json") else {}; PLAN = [t for c in json.load(open(D + "/plan.json")) for t in c["t"] if t["scroll"] == S]
A = sorted(f[:-5] for f in os.listdir(P) if f[-5:] == ".json"); two = {a[:-2] for a in A if a[-2:] == "~r"}; take = []; out = 0
for a in A:
    i = a[:-2] if a[-2:] == "~r" else a
    if i in two:
        s = W.get(i, ("",))[0]
        if s != ("-n" if a != i else "+n"): out += a == i and not s; continue
    take.append(a)
T = f"{O}/atlas-{S.lower()}.parts"; os.makedirs(T); n = 0
for c in os.listdir(P):
    if c[-5:] == ".json": continue
    for q in set(os.listdir(f"{P}/{c}")) & set(take): os.makedirs(f"{T}/{c}", exist_ok=True); os.symlink(f"{P}/{c}/{q}", f"{T}/{c}/{q}"); n += 1
scan, um = PLAN[0]["scan"], PLAN[0]["voxel_um"]; got = {a[:-2] if a[-2:] == "~r" else a for a in take}; lab = [t for t in PLAN if t["lab"]]
with tempfile.TemporaryDirectory() as E:
    sh, _, _ = ct.meta(ct.url(scan), E + "/ct"); os.makedirs(E + "/none"); r = subprocess.run([sys.executable, H + "/../soft3d.py", E + "/none", E + "/ct", "%.3f" % um, E + "/none", f"{O}/atlas-{S.lower()}.zarr", "--jobs", os.environ.get("JOBS", "8")], capture_output=True, text=True); print(r.stdout.strip()[-600:], r.stderr[-600:] if r.returncode else ""); r.check_returncode()
L = [json.load(open(f"{P}/{a}.json")) for a in take]; K = ("read_cm2", "face_cm2", "p", "against", "over", "against_over", "median", "p90"); open(f"{O}/atlas-{S.lower()}.tsv", "w", newline="\n").write("sheet\torder\t" + "\t".join(K) + "\n" + "".join(l["sheet"] + "\t" + l["order"] + "".join("\t%.5f" % l[k] for k in K) + "\n" for l in L))
z = [t["z"] for t in lab if t["id"] in got]; print("VOLUME atlas-%s.zarr: %d of %d patches, %d left out (side open), %d not there; read %.1f cm2, with a face %.1f; %s, %.3f um, %s; z of the patches %d to %d" % (S.lower(), len(got), len(lab), out, len(lab) - len(got) - out, sum(l["read_cm2"] for l in L), sum(l["face_cm2"] for l in L), sh, um, scan.split("/")[-2], min(z), max(z)))
