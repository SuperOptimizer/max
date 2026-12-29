"""readme.py SETDIR NAME VOLUME DATE [UM 8.139] < TEXT: README.md of a set: counts from sheets.tsv, then the text given (test numbers, faults)"""
import sys
d, name, vol, date = sys.argv[1:5]; um = float(sys.argv[5]) if len(sys.argv) > 5 else 8.139; L = [l.split("\t") for l in open(d + "/sheets.tsv").read().split("\n")[1:] if l]; s = lambda c: sum(float(l[c]) for l in L)
open(d + "/README.md", "w", encoding="utf8", newline="\n").write(f"""# {name}: {len(L)} automatically found papyrus sheets, {s(4):.0f} cm2, {date}

**PRELIMINARY.** Found and joined automatically, not corrected by hand. These are surfaces only: **no ink detection was run**, and nothing here says where writing is.

- Volume: `{vol}`, level 0
- Coordinates: full-resolution voxels of that volume ({um:g} um), x y z; grid points without papyrus are -1

| file | what |
|---|---|
| `sNNN/x.tif y.tif z.tif meta.json` | tifxyz surface, about one point every 5 voxels ({um * 5e-3:.3f} mm), float32, deflate |
| `sNNN/filled.png` | one pixel a grid point, how the point was found (below) |
| `sheets.tsv` | size, area by kind of filling, bounding box of every sheet |
| `overview-filled.png` | all sheets: grey segmented, blue weak band, orange smooth guess, red hole left open |

## filled.png

| value | meaning | cm2 |
|---|---|---|
| 90 | as segmented | {s(5):.1f} |
| 170 | the model's sheet signal is weak there; the position still comes from the layer solve | {s(6):.1f} |
| 210 | hole closed by a smooth surface: the position is a **guess**, do not trust ink there | {s(7):.1f} |
| 40 | hole left open, no point | {s(8):.1f} |
| 0 | outside the sheet | |

""" + sys.stdin.read())
