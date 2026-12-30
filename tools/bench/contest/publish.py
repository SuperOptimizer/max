"""publish.py O OUT INFO.json [NP 12]: a laid strip (lay.sh's O.xyz.f4, .g ...) as a folder for others, for tools/atlas/pub.py: strip-NNN.tar.zst (tifxyz, 50 cm each, wholeout.py), map (mappack.py, in parts of 256 MB) with readmap.py, overview.png and -small.jpg (striprows.py), section.jpg, centre-line, README.txt, strips.tsv, files.tsv. INFO: gate (lay.sh's DIR/gate.txt: facegate.py must hold) name scroll volume um bar (0: none) end (of a lower part: the slice up to which the scan was read) bar_name reserved date commit umb (file) section (jpg) news (what a second version changed, stripinfo.py) sure (0/1) text (the README's part on how good it is) wrong (known faults) more (what else lies there) lines (turnsteps.py's table) marks (geocheck's marks.json) version, from (which version of the strip, and the folder of the one before; rows and columns are the same)"""
import sys, os, re, json, glob, shutil, subprocess, hashlib, numpy as np
O, OUT, I = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3])); NP = sys.argv[4] if len(sys.argv) > 4 else "12"; H = os.path.dirname(os.path.abspath(__file__)); M = next(d for d in (H + "/../p3", "max/tools/bench/p3") if os.path.isdir(d)); um = I["um"]; os.makedirs(OUT, exist_ok=True); W = OUT + "/.w"; run = lambda *a, **k: subprocess.run(list(map(str, a)), check=True, **k); h, w, u0, v0, Q = [f(v) for f, v in zip((int, int, float, float, float), open(O + ".txt").read().split())]; mm = Q * 2 * um / 1000
GATE = open(I["gate"]).read().splitlines(); HOLDS = "GATE HOLDS" in GATE
def single():   # a whole strip whose axes hold and of whose single faces at most a tenth fail, none over .15, may go out, marked (marklow.py) and said in the first lines (27 December 2026); whole: with the reserved third, or a scroll that has none; never a lower part
    if not ((I["reserved"] or not I["bar"]) and I.get("first") and I.get("bad") and any(l.startswith("GATE FAILS: ") for l in GATE)) or " faces " in next(l for l in GATE if l.startswith("GATE FAILS: ")): return False
    R = [l.split("\t") for l in open(I["faces"])][1:]; W = {a: sum(float(r[3]) for r in R if r[0] == a) for a in "zyx"}; R = [r for r in R if float(r[3]) > .01 * W[r[0]]]; b = [r for r in R if r[6].strip() == "1"]; print(f"{len(b)} of {len(R)} single faces fail, the worst {max(float(r[2]) for r in b)}"); return len(b) <= .1 * len(R) and max(float(r[2]) for r in b) <= .15
assert HOLDS or single(), "the count slips at the cubes' faces (facegate.py), or was not looked at: nothing goes out"; assert I["reserved"] == ("RESERVED" in I["name"]); PY = [sys.executable, "-W", "ignore"]; LV = int(I.get("level", 0)); VOX = 2 << LV; NB = I.get("never")   # level: the scan was read at that level, um is its voxel; never: the list of never.py, whose layer is O.hold.u8
assert (NB is None) == (not os.path.exists(O + ".hold.u8")), "never and the layer hold go together"
if not os.path.exists(OUT + "/strips.tsv"):
    run(*PY, M + "/wholeout.py", O, W, I["volume"], 50, NP, env={**os.environ, "VOX": str(VOX), "UM": str(um)}); D = sorted(glob.glob(W + "/strip-*/"))
    P = [subprocess.Popen(f"tar -C {W} -cf - {os.path.basename(d[:-1])} | zstd -q -T2 -10 -o {OUT}/{os.path.basename(d[:-1])}.tar.zst -f", shell=True) for d in D]; assert not any(p.wait() for p in P); shutil.move(W + "/strips.tsv", OUT + "/strips.tsv"); shutil.rmtree(W)
if not glob.glob(OUT + "/map/*"):
    os.makedirs(OUT + "/map", exist_ok=True); run(*PY, M + "/mappack.py", "pack", O, OUT + "/.map", NP); run("split", "-b", 1 << 28, "-d", "-a", 2, OUT + "/.map", OUT + "/map/unroll.map."); os.remove(OUT + "/.map")
cap = run(*PY, M + "/striprows.py", O, OUT + "/overview.png", "--um", um, *(["--bar", I["bar"]] if I["reserved"] else []), capture_output=True, text=True).stdout.splitlines()[0]
from PIL import Image; Image.MAX_IMAGE_PIXELS = None; p = Image.open(OUT + "/overview.png").convert("RGB"); p.resize((p.width // 2, p.height // 2), Image.LANCZOS).save(OUT + "/overview-small.jpg", quality=88)
if I.get("section"): Image.open(I["section"]).convert("RGB").save(OUT + "/section.jpg", quality=90)
shutil.copy(I["umb"], OUT + "/centre-line-z-y-x.txt"); G = np.memmap(O + ".g.u8", "u1", "r", shape=(h, w)); X = np.memmap(O + ".xyz.f4", "f4", "r", shape=(h, w, 3)); z = np.asarray(X[::8, ::8, 0]) * 2 - .5; k = np.asarray(G[::8, ::8]) >= 2; area = [sum(int((np.asarray(G[r:r + 64]) == v).sum()) for r in range(0, h, 64)) * mm * mm / 100 for v in (3, 2, 1)]; above = float((k & (z >= I["bar"])).sum() / max(k.sum(), 1)) if I["bar"] else 0.
CT = np.memmap(O + ".ct.u8", "u1", "r", shape=(h, w)); c8 = np.asarray(CT[::8, ::8])[k]; AIR = json.load(open(O + ".air.json")); air = [float((c8 < AIR["mark"]).sum()) * 64 * mm * mm / 100]; assert os.path.exists(O + ".air.u8"), "airdown.py has not looked for ground without papyrus"; WALL = f"\n  Another {sum(AIR['wall']['cm2']):,.0f} cm2 that the votes had followed lie on the scan's own wall, the thin even shell round the scroll, where its outermost turns are broken off: no papyrus. They are marked in the same layer and graded bridged (wall.py)." if sum(AIR.get("wall", dict(cm2=[0]))["cm2"]) >= .5 else ""   # known ground on which the scan shows nothing
assert I["reserved"] or not I["bar"] or I["bar"] - 1024 <= I["end"] <= I["bar"] + 16, "INFO: end"
assert I["reserved"] or np.nanmax(np.where(np.asarray(G[::8, ::8]) > 0, z, np.nan)) < (I["bar"] or 1e9), "ground above the bar in a folder that is not RESERVED"
DN = np.nanmedian(z[8:] - z[:-8]) > 0   # do the rows go up with z? A scroll wound the other way round lies the other way up
NB and shutil.copy(NB, OUT + "/never-train.tsv"); HB = sum(int((np.asarray(G[r:r + 64]) >= 2)[np.fromfile(O + ".hold.u8", "u1", 64 * w, offset=r * w).reshape(-1, w) > 0].sum()) for r in range(0, h, 64)) * mm * mm / 100 if NB else 0.
FL = ""
if I.get("flat"):   # flatslip.py's tiles: where the count slips along a plane
    shutil.copy(I["flat"], OUT + "/flat-slips.tsv"); q = [l.split("\t") for l in open(I["flat"]).read().splitlines()[1:]]; at = lambda what: sorted({(l[0], int(l[1])) for l in q if l[2] == what}); nm = lambda s: ", ".join(f"{a} {p:,}" for a, p in s[:12]) + (f" and {len(s) - 12} more" if len(s) > 12 else ""); pl, pt = at("plane"), at("patch")
    FL = "\n  - The count of turns was looked through for slips along flat planes, which papyrus does not know (flatslip.py: every 128 voxels, whole planes and tiles of 512 x 512 voxels): " + ("none was found." if not q else (f"a whole plane stands out at {nm(pl)}" if pl else "no whole plane stands out") + (f"; in patches it slips at {nm(pt)}" if pt else "") + f". The {len(q)} tiles are in flat-slips.tsv as boxes. A slip means that the turns on one side of it are numbered one too many or too few: whoever takes the number of a turn from this strip leaves out what lies across one.")
I.get("bad") and shutil.copy(I["bad"], OUT + "/bad-places.tsv"); L_ = I["scroll"][5:] in "0125 0175A 0175B 0191 0211 0257 0268 0358 0483A 0483B 0490A 0490B 0800 0813 0826 0846A 0846B 1203 1218 1545".split(); M_ = I["scroll"] in ("PHercParis4", "PHerc0332", "PHercMANB", "PHerc1299")   # whose fibre lines v3 was taught with: the two sets that its public checkpoint names (docs/fibres.md)
A30 = I["scroll"].replace("PHerc", "") in "0125 0139 0172 0175A 0175B 0191 0211 0257 0268 0306B 0332 0343 0358 0483A 0483B 0490A 0490B 0800 0813 0814 0826 0841 0846A 0846B 1203 1218 1299 1447 1451 1545 1667 1756p MAN5 MANB Paris3 Paris4".split()   # the 36 scans whose patches ATLAS-30K holds (its own list of 29,359 patches, 30 December 2026)
AT_ = "patches of ATLAS-30K, which has some of this scroll; which parts is not public. "
TAUGHT = ("The Winding Surface Model v3 was taught with published fibre lines (AFV V2) in parts of this scroll" + (" below the reserved border" if I.get("bar") else "") + ", and with " + AT_ if L_ else "The Winding Surface Model v3 was taught with fibre lines followed in this very scroll (only fibres that run round it; its public checkpoint names them), and with " + AT_ if M_ else "The Winding Surface Model v3 was taught with " + AT_ + "No fibre lines of this scroll are among those it was taught with. " if A30 else "No patch of ATLAS-30K and no published fibre line that we know of lies in this scroll, so it is new to the Winding Surface Model v3, as is our reconstruction. ") + "The share of wrong steps is read from the scan's own fibre pattern, not from those lines."
HELD = HELDL = ""
if os.path.exists(O + ".held.u8"):   # held.py's layer: does a turn keep its number when the scroll is counted again?
    hd = np.asarray(np.memmap(O + ".held.u8", "u1", "r", shape=(h, w))[::8, ::8]); jp = np.asarray(np.memmap(O + ".jump.u8", "u1", "r", shape=(h, w))[::8, ::8]); t_ = np.asarray(G[::8, ::8]) == 3
    HELD = f"""  Two layers of the map say something else than the grades. "trusted" says the step to the neighbouring place is right; "turn held" (layer held: 95 and more of 100) says the number of the turn stayed the same, against the turns beside it, when the scroll was
  counted again with some of its slabs left out. {float((hd[t_] >= 95).mean()) if t_.any() else 0.:.0%} of the trusted ground holds. For ink that matters only within some 2 mm of a jump (layer jump, {float((jp[t_] > 0).mean()) if t_.any() else 0.:.1%} of the trusted ground); who takes the number of a turn from this strip should keep to ground that holds, more than 2 mm from a jump.
"""
    HELDL = "; held 1 to 100: how much of the ground within 1.2 mm keeps its turn's number together with the point in other counts, percent; jump 1: within 2 mm of a place where another count steps to the next sheet"
NEWL = SAW = ""
if os.path.exists(O + ".rim.u8"):   # pick.py's strips: one sheet a pixel (docs/wsm.md, "The saw")
    cm = lambda e: sum(int((np.fromfile(f"{O}.{e}.u8", "u1", 64 * w, offset=r * w) > 0).sum()) for r in range(0, h, 64)) * mm * mm / 100; NEWL = "; rim 1: the number of the turn steps by one here, from one piece of sheet to the next: each side is a sheet, the step between them is none (graded bridged; which side has the right number is not known)"
    SAW = "  Where the count gives one number to two sheets, the surface keeps to one of them (before 29 December 2026 our strips hopped to and fro between the two). What nothing decides is left a hole, not guessed.\n"
    if I.get("lines"): shutil.copy(I["lines"], OUT + "/turn-steps.tsv")
    TOP = False
    if I["reserved"] and os.path.exists(O + ".moved.u8"): q = np.asarray(np.memmap(O + ".moved.u8", "u1", "r", shape=(h, w))[::8, ::8])[k & (z < I["bar"] - 500)]; TOP = float(((q > 0) & (q < 255)).mean()) < .02   # topthird.py: only the reserved third was shifted
    if os.path.exists(O + ".state.u8") and TOP: SAW += f"  Then every point from z {I['bar'] - 400:,} up (the reserved third and the 400 voxels below it, topthird.py) was shifted along the sheet's normal until it lies equally deep behind the written face as the scan shows it, and small holes were closed there. Below that height the surface is as the votes laid it and lies less exactly on the face. The whole strip was laid flat once more, so that lengths on it are lengths on the papyrus (layers moved, state).\n"
    elif os.path.exists(O + ".state.u8"): SAW += "  Then every point was shifted along the sheet's normal until it lies equally deep behind the written face as the scan shows it" + (", small holes were closed where one sheet runs on across them" if any((np.fromfile(O + ".state.u8", "u1", 1 << 24, offset=q) == 2).any() for q in range(0, h * w, 1 << 24)) else "") + ", and the strip was laid flat once more, so that lengths on it are lengths on the papyrus (layers moved, state).\n"
    if os.path.exists(O + ".imp.u8"): NEWL += "; imp over 0: what no papyrus can do or no scan bears out (too steep, folded over, through another turn, off the papyrus): the number says which kind, impossible.json; graded bridged"; SAW += f"  The surface was then looked through for the impossible (tools/uw/geocheck: stretched or crushed steps, folds, cuts through other turns, turns out of order, ground off the papyrus or slantwise through the sheets). {cm('imp'):,.0f} cm2 of all that is drawn were marked, and none of it is called trusted or likely.\n"; shutil.copy(I["marks"], OUT + "/impossible.json"); b_ = os.path.join(os.path.dirname(I["marks"]), "lowgrade.txt"); b_ = os.path.exists(b_) and re.search(r"bent by more than two steps, impossible: \[([\d.]+), ([\d.]+)\]", open(b_).read())
    if os.path.exists(O + ".imp.u8") and b_: SAW += f"  {float(b_[1]) + float(b_[2]):.1f} cm2 of it had been called trusted or likely and are called bridged now because they bend by more than 16 voxels over three neighbouring points, more than a sheet folded flat back on itself (lowgrade.py).\n"
    if os.path.exists(O + ".odd.u8"): NEWL += "; odd over 0: ground of a doubtful shape (the same numbers: runs slantwise, stretched, a needle), called likely at best"; SAW += f"  Another {cm('odd'):,.0f} cm2 have a doubtful shape and no other fault: the surface runs slantwise there, is stretched or has a needle in its mesh. They keep their place as most likely ground at best, and the layer odd marks them. Of 60 such places in Paris 4, looked at by eye and mixed blind with 60 unmarked ones, 11 lay wrong and 10 could not be told; of the unmarked none lay wrong.\n"
if os.path.exists(O + ".state.u8"):   # the mover's strips (tools/onface.py) made flat again (trueflat.py)
    NEWL += "; moved: how far the point was shifted on to the written face, 1/16 voxel, 254 further, 255 no point was here before; state: 0 as laid, 1 shifted, 2 laid anew over a small hole, 3 a split sheet, its other leaf not shown, 4 laid anew where a small piece lay on a neighbouring sheet"
np_ = len(glob.glob(OUT + "/strip-*.tar.zst")); PARTS = len(glob.glob(OUT + "/map/unroll.map.*"))
open(OUT + "/map/readmap.py", "w", newline="\n").write(f'''"""readmap.py unroll.map OUT [--turn]: the unwrapped surface (cat unroll.map.* > unroll.map) as plain files: OUT.xyz.npy (rows, columns, 3; float32; z, y, x in cells of {2 * um:.3f} um, nan: nothing), and a layer each OUT.g.npy, OUT.ct.npy ... (README.txt).
--turn: columns turned round, so that the outer end is at the left and one looks from the core outwards, as in the pictures.
Voxels of the scan's finest level: cell * {VOX} - .5. Needs numpy, zstandard"""
import sys, json, numpy as np, zstandard
F, O = sys.argv[1:3]; turn = "--turn" in sys.argv
f = open(F, "rb"); J = json.loads(f.readline()); h, w, B = J["h"], J["w"], J["block"]
un = lambda n: np.frombuffer(zstandard.ZstdDecompressor().decompress(f.read(n), max_output_size=1 << 31), "u1")
M = np.lib.format.open_memmap(O + ".xyz.npy", "w+", "f4", (h, w, 3))
for i, n in enumerate(J["xyz"]):   # blocks of columns: whole numbers less the point before along the row, then less the one above, byte planes apart
    q = un(n).reshape(4, -1).T.copy().view("<i4").reshape(h, -1, 3); q = np.cumsum(np.cumsum(q, 0, dtype="i4"), 1, dtype="i4")
    a = np.where((q != 0).any(2, keepdims=True), q / J["scale"], np.nan).astype("f4"); s = slice(i * B, i * B + a.shape[1])
    if turn: a = a[:, ::-1]; s = slice(w - s.stop, w - s.start)
    M[:, s] = a
M.flush()
for e, n in J["maps"].items():
    q = 4 if e == "x" else 1; a = un(n).reshape(-(-h // q), -(-w // q)); np.save(f"{{O}}.{{e}}.npy", a[:, ::-1] if turn else a)
    print(e, a.shape)
''')
FB = __import__("re").search(r"trusted (\S+) \+- (\S+) of the steps wrong, most likely (\S+) \+- ([\d.]*\d)", I["text"]); LONG = cap.split("followed on ")[1].split(" m")[0]; TS = sum(1 for _ in open(I["lines"])) - 1 if I.get("lines") else 0
SHORT = "\nIN SHORT (the rest of this file is for those who work with it)\n" + "\n".join("  - " + s for s in [   # 29 December 2026: ten lines at the top
    f"One flat strip, {w * mm / 1000:.2f} m by {h * mm / 10:.1f} cm. Papyrus is followed on {LONG} m of it.", f"Work on the ground called trusted ({area[0]:,.0f} cm2) and most likely ({area[1]:,.0f} cm2). The other {area[2]:,.0f} cm2 are bridges: a guess, no ink there."] + ([f"Judged by the papyrus fibres, {float(FB[1]) * 100:.1f} +- {float(FB[2]) * 100:.1f} % of the steps on trusted ground and {float(FB[3]) * 100:.1f} +- {float(FB[4]) * 100:.1f} % on most likely ground land on a wrong sheet."] if FB else []) + ([f"Each piece of the surface follows one sheet. The number of its turn may be off by one: it steps along {TS:,} short lines (layer rim), where a line of writing may break off."] if TS else []) + (["RESERVED: it holds ground from the top third of the scroll. Whoever enters the Grand Prize may not train on it."] if I["reserved"] else []) + (["NEVER TRAIN on this strip the kinds of net named below: " + ", ".join(I["never_for"]) + "."] if I.get("never_for") else []) + (["Marked places in it are kept for testing (never-train.tsv)."] if NB else []) + ["To look: overview-small.jpg. The outer end is at the left, the core at the right.", "To work: strip-NNN.tar.zst, 50 cm each, as tifxyz; or map/ for the whole with all layers."]) + "\n"
R = f'''{I["scroll"]}, {"the whole scroll" if I["reserved"] or not I["bar"] else "the part below the reserved third"} as one flat strip ({I["name"]}). Made by a program. PRELIMINARY, not checked by hand.
{I["date"]}, our programs (max) at {I["commit"]}
{SHORT}{chr(10) + I["news"].rstrip() + chr(10) if I.get("news") else ""}{chr(10) + "FAULTS TO KNOW BEFORE USE" + chr(10) + I["first"].rstrip() + chr(10) if I.get("first") else ""}'''
if I["reserved"]: R += f'''
RESERVED. This holds ground from the top third of the scroll (z >= {I["bar"]:,}, {above:.0%} of the papyrus here), which is held back for the Grand Prize. Nobody may train on it who enters
the prize: not on the surface, not on pictures or ink maps made with it. Each point has its z; the yellow line in overview.png is that border.
{"The part below it, solved on its own, lies in the folder " + I["below"] + "." if I.get("below") else ""}
'''
elif I["bar"]: R += f"\nNothing here comes from the top third held back for the Grand Prize (z >= {I['bar']:,}), and nothing was solved together with it.\nTHE TOP EDGE. The scan was read up to z {I['end']:,}" + (f"; the reserved border is at z {I['bar']:,}. The {I['bar'] - I['end']:,} slices ({(I['bar'] - I['end']) * um / 1000:.1f} mm) between them were not read and are missing here.\n" if I["bar"] - I["end"] > 32 else f", the reserved border at z {I['bar']:,}.\n")
if NB: R += f'''
NEVER TRAIN HERE. {HB:,.0f} cm2 of the known ground lie in places on which we test our nets, or beside them. They are marked in every form of the surface: never-train.png in the strips that
have some, the layer hold in the map, the boxes themselves in never-train.tsv (z, y, x in voxels of {um} um; round_um: this far round each box too; not_for: which nets).
'''
assert all(k in ("winding", "ink", "painter", "fibre") for k in I.get("never_for", [])) and bool(I.get("never_for")) == bool(I.get("notice")), "never_for (which kinds of net may learn nothing from the whole strip) and notice (the same in words) go together"
if I.get("notice"): R += "\nNEVER TRAIN: " + I["notice"].rstrip() + "\n"
if I.get("teachers"): R += "\n" + I["teachers"].rstrip() + "\n"
R += f'''
HOW GOOD (read this first)
  One surface, {w * mm / 1000:.2f} m long and {h * mm / 10:.1f} cm high as drawn, but NOT one sheet of papyrus from end to end: on hard ground it may step to a neighbouring turn.
  {cap.split(".   Trusted")[0]}.
  Every point carries a grade:
      trusted      {area[0]:7,.0f} cm2   the votes round it agree
      most likely  {area[1]:7,.0f} cm2   the votes fit, but are less certain
      bridged      {area[2]:7,.0f} cm2   no papyrus was followed there: drawn between what is known on both sides. Do not look for ink on it
  On {sum(AIR["cm2"][k][0] for k in AIR["cm2"]):,.0f} cm2 the scan shows nothing at all under the surface (air or outside the scan's mask, over a patch wider than 1 mm): holes, rims, lines drawn past the end of the papyrus. The layer "air" marks it (nothing-there.png in the strips); all of it
  is graded bridged, also the {AIR["cm2"]["trusted"][0] + AIR["cm2"]["likely"][0]:,.0f} cm2 of it that the votes had followed. Write no ink there, and no label "no ink" either.{WALL}
{I["text"].rstrip()}
  Of the ground called trusted or most likely, {air[0]:,.0f} cm2 are single spots under 1 mm where the scan shows little more than air (layer ct under {AIR["mark"]:.0f}): small holes, or the surface a little beside the sheet.
{HELD}{SAW}  {TAUGHT}
  The count of turns was held against the faces of the cubes it is solved in, where an earlier version slipped: {GATE[0]}.{"" if HOLDS else " Single faces where it slips: " + next(l for l in GATE if l.startswith("GATE FAILS"))[12:] + " (bad-places.tsv)."}

KNOWN FAULTS
{I["wrong"].rstrip()}{FL}

WHICH WAY IS UP
  Pictures and strips: the outer end of the scroll at the left, the core at the right, z of the scan growing {"downwards" if DN else "upwards"}, seen from the core outwards: one looks at the inner face of the papyrus.
  The map holds its columns the other way round: column 0 at the core. "readmap.py ... --turn" turns them.

FILES
  overview-small.jpg, overview.png   the strip in rows. Grey: trusted, brownish: most likely, blue: bridged, red: two places of the scroll claim the pixel
{"  section.jpg              a cut across the scroll with the surface drawn in" + chr(10) if I.get("section") else ""}  strip-000 .. {np_ - 1:03d}          (tar.zst) the surface as tifxyz, 50 cm each, 1 cm shared with the next, from the outer end inwards: x.tif y.tif z.tif (voxels of the scan's finest level{', ' + format(um / (1 << LV), '.3f') + ' um' if LV else ''}; -1: nothing), a point every
                           {Q * VOX:.0f} voxels ({mm * 1000:.1f} um); grade.png (3 trusted, 2 most likely, 1 bridged, 0 nothing); ct.jpg (the scan on the surface); meta.json. strips.tsv: start, length, areas
  map/unroll.map.00 .. {PARTS - 1:02d}   the same surface whole, with all its layers: "cat unroll.map.* > unroll.map", then map/readmap.py
                           {h:,} rows (z {"rises" if DN else "falls"}) x {w:,} columns; z, y, x in cells of 2 voxels: voxel{" of level " + str(LV) if LV else ""} = cell x 2 - .5{", of the finest level cell x " + str(VOX) + " - .5" if LV else ""}. Layers: g grade; ct the scan; two over 0: two places claim the point; grit over 0: a mineral grain;
                           kind, for bridged ground: 1 the net saw a sheet there with this count, 2 carried on from papyrus beside it, 3 a sheet with another count lies there, 4 nothing near; sup 1: bridged, its count from a patch near by;
                           x, every 4th row and column, 1: another bit of the surface runs through here{"; sure 1: likely ground as clean as trusted ground" if I.get("sure") else ""}{"; hold 1: never train there" if NB else ""}; air 1: the scan shows nothing there{HELDL}{NEWL}
  centre-line-z-y-x.txt    the scroll's centre as used, voxels{' of level ' + str(LV) if LV else ''}
{"  bad-places.tsv           where the count slips: axis, place, and where the 512 x 512 tile of that plane begins on the two other axes (order z y x, voxels), share of the links unmet, by how many turns" + chr(10) if I.get("bad") else ""}{"  flat-slips.tsv           where the count slips along a plane: axis, plane, what stands out, the box to leave out (z0 z1 y0 y1 x0 x1, voxels), share of the links unmet there and beside" + chr(10) if I.get("flat") else ""}{"  never-train.tsv          the places nobody may train on" + chr(10) if NB else ""}{I.get("more", "")}{"  turn-steps.tsv           the lines along which the number steps by a turn, the longest first: length, places along it (column, row; z y x), the piece behind it" + chr(10) if I.get("lines") else ""}  strip.json               the figures a program needs: scan, voxel, border, which way rows and the core lie
  files.tsv                size and sha256 of every file

HOW IT WAS MADE
  Scan {I["volume"]}, {"read at its level " + str(LV) + ", " if LV else ""}{um} um a voxel. The Winding Surface Model v3 by ScrollPrize (huggingface.co/scrollprize/winding_surface_model_v3), weights unchanged, read cubes of 192 voxels on four shifted grids; their votes
  make patches of sheet and links between them; whole turn numbers are solved so that the least weight of links is missed; the patches are laid flat with their true distances; gaps are bridged. No other unwrap, no
  traced surface and no ink went into it. The scan belongs to the Vesuvius Challenge open data; its terms apply to everything made from it.
'''
json.dump(dict(scroll=I["scroll"], part="reserved" if I["reserved"] else "lower" if I["bar"] else "whole", scan=f"https://dl.ash2txt.org/community-uploads/forrest/volcomp/{I['scroll']}/volumes/{I['volume']}.zarr/{LV}", um=um, bar=I["bar"] or None, **({"read_to": I["end"]} if I.get("end") else {}), core="-n", z_along_rows="rising" if DN else "falling", leave=I.get("leave", []), leave_why=I.get("leave_why", []), flat_slips="flat-slips.tsv" if I.get("flat") else None, never_for=I.get("never_for", []), **{k: I[k] for k in ("version", "from") if k in I}), open(OUT + "/strip.json", "w", newline="\n"), indent=1)   # for programs (tools that ink a strip): n = d_row x d_col; the map's cells lie on this scan's grid, voxel = cell x 2 - .5; leave: columns whose known ground is on a wrong sheet too often; never_for: kinds of net that may learn nothing from this strip
open(OUT + "/README.txt", "w", newline="\n").write(R); F = sorted(os.path.relpath(os.path.join(d, f), OUT) for d, _, l in os.walk(OUT) for f in l if f != "files.tsv" and f[0] != ".")
open(OUT + "/files.tsv", "w", newline="\n").write("path\tbytes\tsha256\n" + "".join(f"{f}\t{os.path.getsize(OUT + '/' + f)}\t{hashlib.sha256(open(OUT + '/' + f, 'rb').read()).hexdigest()}\n" for f in F)); print(R); print(len(F), "files", sum(os.path.getsize(OUT + "/" + f) for f in F), "bytes"); print("PACKED")
