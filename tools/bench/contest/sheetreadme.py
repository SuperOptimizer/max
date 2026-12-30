"""sheetreadme.py SETDIR LAYDIR SPEC.json: README.md of a set of single sheets cut by sheetcut.py out of a strip whose sense of winding is not settled. SPEC: scroll, volume, um, date, slabs, z [low, high], rev, about (what the scan is), sense (the two tests in words), test (the two senses against each other, in words), votes (the folder of the raw votes) and, if wanted, more (a list of further lines). The figures come from SETDIR/sheets.tsv, LAYDIR/of-sheets.txt (sheetfib.sh; else fibstep.txt, of the whole strip) and LAYDIR/geo.txt"""
import sys, os, re, json
D, Y, SPEC = sys.argv[1:4]; I = json.load(open(SPEC, encoding="utf8")); um = I["um"]; L = [l.split("\t") for l in open(D + "/sheets.tsv").read().split("\n")[1:] if l]; s = lambda c: sum(float(l[c]) for l in L); A = sorted((float(l[4]) for l in L), reverse=True); n = lambda v: sum(a >= v for a in A)
w = {}
own = os.path.exists(Y + "/of-sheets.txt")   # sheetfib.sh: of the sheets' own ground alone
for l in open(Y + ("/of-sheets.txt" if own else "/fibstep.txt")):
    m = re.match(r"(trusted|most likely): .*?; wrong ([\d.]+) \+- ([\d.]+), .*?no fibres to tell by on ([\d.]+)", l)
    if m: w[m[1]] = [float(v) for v in m.groups()[1:]]
LOOK = "\n| `look/cut-Z.jpg` | the scan at height Z, plain on the left, with the sheets that cross it on the right, a colour a sheet |" if os.path.isdir(D + "/look") else ""
half = next(a for i, a in enumerate(A) if sum(A[:i + 1]) >= sum(A) / 2); mm = json.load(open(f"{D}/{L[0][0]}/meta.json"))["scale"][0]; step = 1 / mm; W = lambda k: f"{w[k][0]:.1%} (+- {w[k][1]:.1%}; the fibres say nothing on {w[k][2]:.0%} of them)"
open(D + "/README.md", "w", encoding="utf8", newline="\n").write(f"""# {I['scroll']}: {len(L)} single papyrus sheets, {s(4):,.0f} cm2, {I['date']}

**PRELIMINARY.** Found automatically, not corrected by hand: the answers of a net, not checked. These are surfaces only: nothing here says where writing is.

{I['about']}

**This is not an unrolled scroll.** Which way this scroll winds, inwards or outwards when one follows a sheet clockwise, is not settled, and a whole strip would depend on it. So each sheet here is followed only as far as the net holds it, and never across the line behind the scroll's centre where one turn becomes the next. No sheet is longer than one turn, and each is the same sheet whichever way the scroll winds.

- **Which way up the writing stands is not known.** Every sheet is shown as seen from the core, with z growing downwards. The face towards the core is known without the sense. If the scroll winds the other way, writing stands on its head: turn the picture by half a turn, do not mirror it.
- **No order is claimed.** The sheets are named by size, the largest first (s000). A name says nothing of the turn, and two sheets may be parts of one turn or neighbours.
- Volume: `{I['volume']}`, level 0
- Coordinates: full-resolution voxels of that volume ({um:g} um), x y z; grid points without papyrus are -1

| file | what |
|---|---|
| `sNNN/x.tif y.tif z.tif meta.json` | tifxyz surface, one point every {step:.1f} voxels ({step * um / 1000:.3f} mm), float32, deflate |
| `sNNN/filled.png` | one pixel a grid point, how well the point is known (below) |
| `sNNN/ct.jpg` | the scan on the surface, one pixel a grid point |
| `sheets.tsv` | size, area by kind, bounding box of every sheet |
| `overview-filled.png` | the {min(len(L), 240)} largest sheets, 12 grid points a pixel: grey trusted, blue likely, orange small hole closed, red hole left open |{LOOK}

## filled.png

| value | meaning | cm2 |
|---|---|---|
| 90 | trusted | {s(5):,.1f} |
| 170 | most likely right | {s(6):,.1f} |
| 210 | a small hole (under .5 mm from its middle to its rim) closed: the position is a **guess**, do not trust ink there | {s(7):,.1f} |
| 40 | hole left open, no point | {s(8):,.1f} |
| 0 | outside the sheet | |

Sizes: {n(100)} sheets of 100 cm2 and over, {n(30)} of 30 and over, {n(10)} of 10 and over. Half of the area lies in sheets of {half:.1f} cm2 and over. Sheets under 1 cm2 are left out.

## How it was made

1. The Winding Surface Model v3 (ScrollPrize, weights unchanged) was run on {I['slabs']} slabs of the scan, z {I['z'][0]:,} to {I['z'][1]:,}, in windows of 192 voxels on four grids. Its raw answers are public: `{I['votes']}`.
2. One layer number was solved for all of them together. The links that cross the line behind the centre were left out: they alone depend on which way the scroll winds.
3. The surface was laid along the layers. A sheet ends where the net does not follow it, where the surface jumps, where it is no more than .4 mm wide, and where our geometry check finds a shape that papyrus cannot have.

The programs are at https://github.com/SuperOptimizer/max (tools/bench/contest, opensheets.sh and sheetcut.py), commit {I['rev']}.

## Which way it winds: what we tried

{I['sense']}

{I['test']}

## How good it is

- **Steps to a neighbouring sheet,** read from the scan's own fibre pattern in steps of 3 mm: {W('trusted')} of the trusted steps are wrong, {W('most likely')} of the likely ones. {'These figures are of the ground in these sheets.' if own else 'These figures are of the strip that the sheets were cut from.'}
- No patch of ATLAS-30K and no published fibre line that we know of lies in this scroll, so it is new to the Winding Surface Model v3, as is our reconstruction.
- Straight edges in the outline are ours, not damage: the line behind the centre cuts sheets there.
""" + "".join(f"- {l}\n" for l in I.get("more", [])))
