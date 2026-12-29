"""readme.py NAME VOLUME [--part PART.json] [--note "what one sees by eye"] [SCORE.json=WHOSE LABELS ..] ("nets: ..": the labels are other nets' marks) > README.md: the plain words that go into a published gambiarra map's folder; NAME: a line of scans.tsv, VOLUME: the joined zarr's name"""
import json, os, sys
PART = json.load(open(sys.argv.pop(sys.argv.index("--part") + 1))) if "--part" in sys.argv else None; PART and sys.argv.remove("--part"); NOTE = sys.argv.pop(sys.argv.index("--note") + 1) if "--note" in sys.argv else ""; NOTE and sys.argv.remove("--note"); name, vol = sys.argv[1:3]; vol = os.path.basename(vol.rstrip("/")); n, scroll, scan, um, res = next(l.rstrip("\n").split("\t") for l in open(os.path.dirname(os.path.abspath(__file__)) + "/scans.tsv", encoding="utf8") if l.startswith(name + "\t")); S = [(json.load(open(a.partition("=")[0])), a.partition("=")[2]) for a in sys.argv[3:]]
assert bool(PART) == ("-part" in vol), "a part must say so in its name"
assert (res != "none") == ("RESERVED" in vol), "a reserved scan's map must say so in its name"
print(f"""# {vol}

Where a neural net sees ink in the scan of {scroll}, in 3D, for {"a part of the scan" if PART else "the whole scan"}.

**These marks are no proof of letters.** The net learnt from Paris 4 (PHercParis4) alone and never saw {scroll}. It may mark cracks, dirt or the crossing of fibres, and it may miss ink that is there. Compare with the scan before you believe a shape.
""")
if res != "none": print("**RESERVED.** This part lies in the top third held back for the Grand Prize. Nobody may train on it who enters the prize.\n")
if name in ("0332", "1451"): print(f"**We test our own ink nets on {scroll}.** So this map is in no list of ours to train on, and no net of ours is chosen by it.\n")  # main, 2026-12-27: evaluation ground
if PART:
    import collections
    R, A = (collections.Counter(r[0] for r in PART[k]) for k in ("read", "all")); print(f"""**Only a part is read:** {sum(R.values())} of the scan's {sum(A.values())} blocks, {100 * sum(R.values()) / sum(A.values()):.0f} % (2048^3 voxels each, blocks of air left out). They lie in slices z {min(R)} to {max(R) + 2047}; the scan's papyrus goes to about z {max(A) + 2047}. The rest is 0, not read; it may follow later.

| z (slices of level 0) | blocks read | share |
|---|---|---|""")
    for z in sorted(R): print(f"| {z} to {z + 2047} | {R[z]} of {A[z]} | {100 * R[z] / A[z]:.0f} % |")
    print()
if S:
    v = S[0][0]["auc_90"]; who = "people's labels"; nets = S[0][1].startswith("nets: "); S = [(r, w.removeprefix("nets: ")) for r, w in S]
    if nets: who = "the marks of other nets"
    say = f"**It found no ink here.** On {who} it does no better than guessing." if v[0] < .53 else f"**It finds hardly any ink here.** On {who} it does a little better than guessing, too little to read by." if v[0] < .62 else f"**It finds part of the ink here,** as {who} show." if v[0] < .8 else f"**It finds the ink here,** as {who} show."
    if nets: say += " Those nets learnt from flat pictures of the sheets and may be wrong themselves; there are no labels by hand for the whole scan."
    print("## How well does it do on this papyrus?\n" + say + (" A map that finds nothing is a result too: it tells what a net can carry over from Paris 4 to another papyrus." if v[0] < .62 else "") + "\n\nThe score is how often a voxel of ink gets a higher value than a voxel of blank papyrus (voxels of 9.6 um); .5 is guessing, 1 is perfect. On Paris 4 itself the authors' map reaches .89.\n\n| labels | score | when the labelled blocks are drawn again (90 %) | the map moved aside by 1 mm |\n|---|---|---|---|")
    for r, w in S: print(f"| {w} ({r['ink'] / 1e6:.1f} M voxels of ink) | {r['auc']:.3f} | {r['auc_90'][0]:.3f} to {r['auc_90'][1]:.3f} | {min(r['moved']):.3f} to {max(r['moved']):.3f} |")
    print()
else: print("## How well does it do on this papyrus?\nNot measured: we know of no ink labelled by hand on this very scan. Where there are such labels, the same net's score goes from .50 (PHerc1667: no better than guessing) to .73 (PHerc0841: whole letters can be seen).\n")
if NOTE: print(f"**By eye:** {NOTE}\n")
print(f"""## The files
- Zarr v3, 8 bit, axes z y x. Level 0 has voxels of {2 * float(um):.2f} um and is the scan's own level 1 ({scroll}/volumes/{scan}-masked.zarr/1 in the Vesuvius Challenge's open data): the same places have the same numbers. Levels 1 to 4 are each half as fine.
- Value 0: not read (no scan there). Values 1 to 255: 10 x logit, rounded down, + 128, so 128 is where the net is undecided, and higher is more like ink. The logit itself is about (value - 127.5) / 10; 1 / (1 + exp(-logit)) turns it into a score from 0 to 1, which is no measured probability.
- Packed with volcomp (quality 8), which changes a value by about 4 on average, and near the scan's edge a little more. Shards of 1024^3 voxels, chunks of 128^3. The reader is at https://github.com/SuperOptimizer/nwc/tree/main/third_party/volcomp

## How it was made
- **The net:** `scrollprize/ink_paris4_3d_4.8um_gambiarra` on Hugging Face, by the Vesuvius Challenge team, MIT licence, version 4c71198 (model.safetensors, sha256 a3986efb...). We changed nothing in it.
- **What it read:** the scan at {2 * float(um):.2f} um, in windows of 64^3 voxels.
- **The windows lie side by side and do not overlap,** so the values can jump a little at every 64th voxel. Those steps are the net's, not the papyrus'. The authors overlap their windows by half and get smoother maps.
- Run in December 2026 with our own program (`gam`) on rented cards.

The map may be used under the MIT licence like the net. The scan belongs to the Vesuvius Challenge's open data and its terms.""")
