"""readme.py: the README of a dense winding volume, from what its programs wrote (windvol.py's work folder W, the scroll's row T of windvol.tsv)
Programs read the strip's address from the line "strip: SCROLL/segments/NAME" under SOURCES: it stays alone on its line and in that form; what else is to be said of the strip stands elsewhere"""
import collections, json, os, re
def read(p): return open(p, encoding="utf-8", errors="replace").read() if os.path.exists(p) else ""
HOW = " The barred heights hold, in every 30 cm of the strip, at least 95 % of the likelihood the ink gives to the height of the step; the ink itself is no proof of it."
def text(W, T, day, note="", look="nobody has looked at its planes yet"):
    SC, LV, UM, S = T["scroll"], int(T["level"]), float(T["um"]), "-" if int(T["sense"]) > 0 else "+"; log = read(W + "/whole/dense.log"); C = collections.Counter(); A = collections.Counter(); seam = collections.Counter(); D = f"{int(day[6:])} {'January February March April May June July August September October November December'.split()[int(day[4:6]) - 1]} {day[:4]}"
    for tag, c in (("papyrus", C), ("the whole scroll", A)):
        for m in re.finditer(r"uw pack: " + tag + r"\s+(\d+) cells: read ([\d.]+), by its sheet ([\d.]+), by v3's phase ([\d.]+), filled ([\d.]+), overruled ([\d.]+), outside ([\d.]+); falls ([\d.]+)", log):
            n = int(m[1]); c["n"] += n
            for k, v in zip(("read", "sheet", "phase", "filled", "over", "out", "red"), m.groups()[1:]): c[k] += n * float(v)
    for m in re.finditer(r"uw pack:   on papyrus, (read|filled)\s+(\d+) cells: ([\d.]+) ([\d.]+) ([\d.]+)", log): n = int(m[2]); seam[m[1]] += n; seam[m[1] + "q"] += n * float(m[4])
    p = lambda k: f"{100 * C[k] / max(1, C['n']):.1f} %"; q = lambda x: f"{100 * float(x):.1f} %"; wk = read(W + "/whole/walk.txt").split("\n"); al = next((l for l in wk if l.startswith("all")), None); nr = next((l for l in wk if l.startswith("to 200")), None)
    if al and nr: al = al.split("|"); nr = nr.split("|")[4].split(); cl, bt, on = al[3].split(), al[4].split(), al[5].split()
    J = json.loads(read(W + "/slide/SLIDE.json") or "{}").get("nets", {}); slide = "; ".join(("the small net's map" if k == "small" else "the three readers' map") + ": " + re.sub(r"^.*?, (small|three): ", "", v["line"]) for k, v in J.items()) or "not tried"; slipped = read(W + "/slipped.txt").strip(); mended = read(W + "/mended.txt").strip(); passed = read(W + "/passed.txt").strip(); barred = read(W + "/never-train-64.txt").strip().split("\n") if os.path.exists(W + "/never-train-64.u8.zst") else []; n64 = " x ".join(str(-(-int(v) // 64)) for v in json.loads(read(W + "/level.json") or "[]"))   # mended.txt: what was done to the count before this volume; passed.txt: why a slip that the slide test calls is not taken for one; never-train-64: holdmask.py's mask and its slips
    own = "\n".join("  " + l for l in [x for x in ("" if mended or passed else T.get("note", ""), mended, passed, note) if x and x != "-"] + ([f"THE COUNT OF TURNS IS LIKELY WRONG in a part of this scroll: every ink map shows a slip at {slipped}"] if slipped and not (mended or passed) else []) + ([f"The film or tube round the scroll was not marked: the scan was not read for this volume ({read(W + '/nofilm.txt').strip().split(': ')[-1]}). Bright cells at the rim may be no papyrus"] if os.path.exists(W + "/nofilm.txt") else []))
    head = (f"RESERVED. This {'holds' if T['part'] == 'whole' else 'lies in'} the top third of a Grand Prize scroll of the Vesuvius Challenge. Whoever enters that prize may not train on that third, nor on anything made from it.\n\n" if "RESERVED" in T["strip"] else "") + {"no": "NOT FOR TRAINING. Nets that read windings are judged on this scroll: do not teach them with it.\n\n", "reserved": "NOT FOR TRAINING. This third is kept out of the training of our own nets that read windings too.\n\n"}.get(T["train"], "")   # (train: yes; no: nets are judged there; reserved: kept out only as a prize scroll's top third)
    given = read(W + '/turns/given.tsv').strip().split(chr(10))[1:]; GIV = f"""\n  0  given: {len(given)} patches known to be good were laid down first and held as they are; everything else gave way to them (given.tsv: which, their numbers, how far the volume is from them, how much gave way)""" if given else ''
    return f"""{SC}{', the part below the top third' if T['part'] == 'lower' else ', the top third' if T['part'] == 'reserved' else ''}: a winding for every place of the scroll (dense winding volume, cells of {2 * UM:.1f} um)

{head}Made by a program, {D}. PRELIMINARY: checked by figures; {look}.

WHAT IT IS. For each cell inside the scroll one number W: how many turns it lies from the centre line, going outwards. It is not a surface: papyrus and the air between the sheets both have a value. Each cell has a byte besides that says where its value comes from.
  A cell is 2 x 2 x 2 voxels of the scan {T['scan']}, level {LV} (voxel {UM:g} um), so one voxel of level {LV + 1}: cell (z, y, x) covers the voxels 2z..2z+1, 2y..2y+1, 2x..2x+1.
  The angle: a = atan2(y - cy, x - cx) / (2 pi), cy and cx from centre-line-z-y-x.txt (voxels, a line every few planes, straight between them). Along one sheet W changes only as the angle does: W {S} a, carried on round the scroll, stays the same.
  The number of the wrap a papyrus cell belongs to is round(W {S} a), with a between -1/2 and 1/2; it is cut open where a jumps, there the sheet goes on in the next number.
  The written face (recto) is the inner side of the papyrus that has one number.

KINDS (value & 7){GIV}
  1  read: the published flat strip says so
  7  papyrus the strip did not read, but that hangs together with read papyrus: the value is carried on along its own sheet
  4  v3's phase says where in its turn it lies, its whole turn comes from the surroundings: not sure. Also all of kind 7 within 100 cells of the centre line
  2  filled from the surroundings: not sure on papyrus
  3  the strip read it, but the surroundings overruled it by over half a turn
  5  outside the scroll, no value (nan)
  6  bright but not papyrus (film round the scroll)
MARKS (added to the kind)
  8  papyrus beyond the outermost read cell   16  eased, so that W grows outwards   32  W falls outwards all the same: wrong there   64  hardly grows   128  beyond the outermost read cell of its direction: a guess

{'FOR TRAINING' if T['train'] != 'no' and "RESERVED" not in T['strip'] else 'WHAT TO TRUST'}. Papyrus of kinds {'0, ' if given else ''}1 and 7 without the marks 32 and 128. Leave out kinds 2, 3, 4, 5 and 6: on papyrus they are often a turn off. Air has a smooth value that means no sheet.
  THE VERY CORE IS NOT SOLVED. Within some 100 cells of the centre line the sheets are knotted; papyrus that was not read is kind 4 there. The mark 32 shows only a part of what is wrong. The limit of 100 cells was chosen on another scroll (PHerc0139).{(chr(10) + '  never-train.tsv: places kept for testing nets (z, y, x in voxels).') if os.path.exists(W + '/never-train.tsv') else ''}{f"""
  never-train-64.u8.zst: LEAVE OUT EVERY TRAINING CUBE THAT HOLDS ANY PART OF A BLOCK MARKED 1 THERE. {n64} bytes (z slowest, x fastest; one zstd frame), one for each block of 64 x 64 x 64 voxels of level {LV}. The count of turns may step by one across {"; ".join(barred)}.{HOW if any("somewhere" in b or "does not tell" in b for b in barred) else ""} Which side is wrong is not known, so a cube with both sides in it could teach that step; one that keeps off the mask has one side only. The places for testing nets are marked 1 too.""" if barred else ''}

HOW TO READ IT. python readwind.py . Z Y X NZ NY NX OUT.npz   (cells; numpy and zstandard)
  import readwind
  W, K = readwind.window(".", (z, y, x), (256, 256, 256)); good = ((K & 7 == 1) | (K & 7 == 7)) & (K & (32 | 128) == 0)
  layers/zNNNNN: 64 planes from cell NNNNN on, chunks of 64^3 cells, zstd; the format is written down in readwind.py. files.tsv: size and sha256 of every file. wraps-*.png: planes coloured by wrap (grey: not sure; white: W falls outwards)

FIGURES
  papyrus: {C['n'] / 1e9:.2f} thousand million cells (planes shared by two slabs counted twice, here and in the next line). Read {p('read')}, carried on along its sheet {p('sheet')}, by phase {p('phase')}, filled {p('filled')}, overruled {p('over')}, outside the mask {p('out')}. W falls outwards on {100 * C['red'] / max(1, C['n']):.2f} % of it
  the whole scroll with its air: {A['n'] / 1e9:.2f} thousand million cells; W falls outwards on {100 * A['red'] / max(1, A['n']):.2f} %
  the scroll is solved in slabs that share planes. Two neighbours differ by over a quarter turn on {100 * seam['readq'] / max(1, seam['read']):.2f} % of the shared papyrus that was read and {100 * seam['filledq'] / max(1, seam['filled']):.2f} % of the filled; the volume goes over from one to the other
""" + (f"""  along the sheets: unread papyrus (kinds 2, 3, 4, 7) was followed in every 8th plane from read cell to read cell. {q(cl[0])} of it lies between two ends that agree; {q(bt[0])} of that is off by over a quarter turn, {q(bt[1])} by over half ({q(nr[0])} and {q(nr[1])} between 100 and 200 cells from the centre line). {q(cl[1])} has one end only: {q(on[0])} and {q(on[1])}. The rest, mostly where sheets touch, could not be judged this way
""" if al and nr else "") + f"""  the method on hidden read papyrus (one slab of PHerc0139): kind 7 is off by over a quarter turn on 2 % and by over half on .3 %
  the count of turns against the columns of writing (3 to 28 mm bands slid along every cut of the {'published strip, before the mend' if mended else 'strip'}): {slide}

KNOWN DOUBTS
  The whole numbers come from one flat strip. Where that strip steps to a neighbouring turn, the volume does so too. Where the two ends of a sheet contradict each other the step is put where the least papyrus touches: one side of it may carry a wrong number as kind 7.
{own + chr(10) if own else ''}
SOURCES
  strip: {SC}/segments/{T['strip']}
  phase and papyrus: {SC}/representations/predictions/windings/{T['votes'].replace('+', ' and ')}: the answers of Winding Surface Model v3 by ScrollPrize (huggingface.co/scrollprize/winding_surface_model_v3, weights unchanged). It gives the place within a turn; whole turns come from the strip
  scan: {SC}/volumes/{T['scan']}{'' if not os.path.exists(W + '/nofilm.txt') else ' (its size only)'}
  program: github.com/SuperOptimizer/max, tools/windvol (uw line, strip, pair, quick, loop, dense --along 1, walk)
"""
