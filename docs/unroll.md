# Unrolling: from a scan to one flat strip

*The Python programs named on this page, and the shell scripts around them, lie under the tag [`last-with-python`](https://github.com/SuperOptimizer/max/tree/last-with-python).*

The net is the Vesuvius Challenge team's [Winding Surface Model v3](https://huggingface.co/scrollprize/winding_surface_model_v3), weights unchanged. What is ours is everything round it: running it fast, turning its answers into one count of turns for the whole scroll, and laying the sheet flat.

The team's v4 runs here too, for tests only (`wsm cubes CKPT DIR N --v4 1`, `src/wsm4net.h`): .65 s a cube of 192 voxels on a laptop's RTX 5080, v3 .23 s. No output of the team's own program was at hand to compare with. What speaks for the port: all 436 weights that the program asks for are in the file with their shapes (left over there: second names of the same weights, two quality heads that we do not read, a branch for neighbours that v4 was trained without, and three tensors of its pre-training), the steps the net takes are as large on PHerc0172 as in the team's validation (.230, .153 and .119 of a turn, root mean square, against .222, .143 and .133), and its sheets lie where v3's lie (correlation of the two bands .88). No unwrap was made with it.

## The way

1. **Read.** The net sees cubes of 192 voxels on four grids, each shifted against the others. For each voxel it says how far round, within one turn, the sheet is. `src/wsm.c` runs it, `tools/uw/uwsync.c` sets the cubes against each other. Since 31 December 2026 (the commit that wrote this sentence) the sums inside v3's attention are 16-bit floats, no longer 32-bit: 5 % less time a tile on a laptop's RTX 5080 (.241 -> .229 s, medians of three rounds in turns), and no less exact. Against a run in full precision, on two real cubes, the phase was .0044 and .0019 of a turn off on average and is .0043 and .0019 now; with the decoder in 8 bits, as whole scrolls are read, .0107 and .0082, now .0105 and .0082. On 16 real tiles the largest of these sums could reach a value 81 times under where 16 bits end (`wsm tiles .. --sums 1`). `NWC_ATTN_F16=0` gives the old numbers to the bit; every scroll read before that day was read with them. v4 keeps the old sums: nobody has looked at how large its own get.
2. **Vote.** The four grids together give pieces of sheet and links between neighbouring sheets: "the next one out is one turn more" (`uw vote`).
3. **Signs.** The net knows its phase only up to a sign. Along a tree of links one wrong link turns a whole block over, and its ground is lost or laid mirrored. `tools/bench/contest/blocksigns.py` finds the signs again from the pieces themselves; in the worst slab of PHerc0846A more than half of the ground had been turned.
4. **Count.** All links of the scroll are solved together for whole turn numbers (`tools/uw/uwgraph.c`).
5. **Lay.** The pieces are laid into one plane with as little stretch as possible (`tools/uw/uwflat.c`). Where two sheets got the same number, only the pieces of one stay (`tools/bench/contest/pick.py`); what cannot be decided becomes a hole and is not guessed.
6. **Grade and close.** Every place is *trusted*, *likely* or *bridged*: trusted and likely follow the scan, bridged ground is drawn across a gap.
7. **Look for the impossible.** `tools/uw/geocheck` marks what no papyrus can do: folds sharper than the sheet is thick, triangles that cut one another, turns in the wrong order, ground laid mirrored, a surface where there is no papyrus.

It needs the scroll's centre line. Most are SharpMeow's published ones, looked at on some ten sections each; a few are drawn by eye. Every scroll's settings file says where the line came from and where it is a guess.

## The programs

All in `tools/bench/contest`, for Linux machines with the folders their heads describe:

| program | does | needs |
|---|---|---|
| `SCROLL.json`, `SCROLL-umb*.txt` | the settings of each scroll: scan, where the reading stops, centre line and where that came from | |
| `adapt.py` | makes a scroll's working folder from them | |
| `run.sh SCROLL LO HI` | reads and votes a run of slabs; goes on after a stop, and a scroll may be cut over several machines | a card; 32 GB of memory beside the boxes |
| `fromvotes.sh SCROLL LO HI` | solves, counts and lays | no card, many cores |
| `figs.sh`, `after.sh` | the figures and layers of faults | |
| `mkpub.sh`, `publish.py` | the published folder and its README | |

**The published surface in two more forms** (`tools/surf`, 30 December 2026): `spiral.py SCROLL/segments/NAME WORK OUT` reads a published strip's map and writes the whole spiral into one file of
[surface-compressor](https://github.com/SuperOptimizer/surface-compressor) (`SCROLL-NAME.sfc`, places right to .25 voxel in 8 to 9.6 um scans and 1 voxel in 2.4 um scans, with grade and wrap of every point)
and a tifxyz folder a wrap (`wraps/w001` at the core, `wraps.tsv`). The published centre lines leave the innermost turns at part of the heights, and a turn that does not go round
the line is not counted. `uw line` (tools/uw/uwline.c) therefore finds a second line from the strip itself (at each height from the innermost columns that lie there: PHerc1545 and PHerc0191 have lost their core over part of the height), `turns.c` counts the wraps round both, and `rise.py` judges them: going outwards along rays, the next sheet must have a higher number. The better one is taken and
published with the wraps (`centre-z-y-x.txt`), the share of failing steps in the README (PHerc0172: .45 % round the published line, .30 % round its own; PHerc0813's lower part 13.5 and 4.5 %, much of what is left the strip's own disorder). Of the 49 strips published on 31 December 2026, 47 took their own line (PHerc0826 kept the published one twice); the number fails to rise at 2.0 % of the steps in the median strip, at 7.3 % in the worst (PHerc0846A). The wraps in which pieces lie doubly are named in each README (PHerc0802: 20 % of the area, PHercMAN5 15 %, PHerc0846A 12 %, PHerc1447's upper part 11 %). (A strip's rows run obliquely,
so turns must be counted in sections at a fixed height; a first version that counted along the rows chose worse lines.) `turns.c` carries the angle along each unbroken stretch of a row and sets the stretches by their neighbours.
Every point lies in one wrap, those on the ray where a wrap ends in two. A set of sheets has its folders already and gets the one file.

**A winding for every place** (`tools/windvol`, 31 December 2026, preliminary): `windvol.py ROOT SCROLL [PART]` makes a dense volume from a published strip and its votes: for each cell of 2 voxels how many turns it lies from the centre line, papyrus and air alike, and a byte that says where the value comes from.
It fetches and checks what it needs, solves the scroll in slabs, judges the result by following unread sheets from read ground to read ground (`uw walk`), marks the film round a scroll and writes a folder with README, pictures and hashes; `machine.sh` does the same on a fresh Linux machine, `windvol.tsv` lists the
scrolls. PHerc0139, 47 thousand million cells: of the papyrus .75 is read from the strip and .16 carried on along its own sheet; of unread papyrus between two ends that agree .026 is off by over a quarter turn. Within some 100 cells of the centre line the sheets are knotted and the volume is not to be relied on.
A slab takes 14.3 bytes a cell at its peak (`uw dense` waits until that is free); `--parts 2` to `4` cuts it for less memory, up to 1.3 times the work of `--parts 2`.
Laying the wraps out in a slab (an eighth of the stage) waits for memory, a third of it for the one load of a cell before it is written. Tried on PHerc0139 on 31 December 2026 and not kept, the same bytes each time: large pages for the big arrays (a slab of 219 million cells
on 6 threads 48.7, 45.3, 51.2 s without, 40.2, 47.4, 48.7 s with them, on a machine others used too) and fetching a way's cells together (laying 11.8, 12.2, 11.2, 11.1 -> 15.4, 11.5, 10.8, 10.5 s).
`windzarr DIR DIR/dense.zarr` (`sh build.sh windzarr`) turns the layers of such a folder into a zarr v3 group of two arrays, `winding` (int32, turns x 256) and `kinds` (uint8), on the scan's own grid of cells, packed with volcomp without loss: half the bytes. It holds every cell against the layers before it calls the group finished.
`tools/readwind.py` reads boxes of either form, `src/windzarr.h` hands them to C programs. Reading costs more: some 12 ms for a chunk of 128^3 on one core (AVX2; 23 until 31 December), twice what the layers take for as many cells.

**Where the strip has slipped by a turn** (31 December 2026). A strip can run from a sheet to its neighbour along a crack, so that all above it is counted one turn off. The scroll's own links do not show it, they made it; the columns of writing do, since they must run on across the crack. What can be done:

- *Mend it*: `uw strip ... --slip FILE` takes the places (a line a stretch: slip, first column, one past the last, first and last row, turns, weight), cuts the strip there where the fewest followed neighbours are parted, and ties the two sides with the turns told. Everything after it runs as ever. `tests/uwslip.py`: a made strip with a slip over half its length has wrong numbers on .23 of its nodes, mended on .001, all of them at bridges over the crack.
- *Keep off it*: `tools/windvol/holdmask.py` writes `never-train-64.u8.zst` for the volume, a byte for each block of 64^3 voxels. 1 bars the cut, the slip's two ends (rings round the scroll, since what is off ends somewhere within a turn of them) and the wall between what lies above, below and beyond, so that no cube which keeps off the mask holds two sides. `tests/holdmask.py` checks that with cubes put anywhere. On six strips 29 to 55 % of the blocks with papyrus were barred. The mask is only as good as the knowledge of where the slip lies (here 12 mm in height, 15 cm along the strip).

- *Mend the laid strip and what was read on it*: `uw move unroll.map LINE OUT --slip CUT.tsv` (CUT: what `uw strip --slipped` wrote) moves all ground above the cut out by the turns told, and nothing of it in the scan. The way along the strip comes from the angles on both sides of the cut, in the mean over a whole turn, so a moved part is stretched by what its turn is longer than the one before and not bent to follow how the two parts of a broken scroll lean against one another; its height is set so that the scan's heights run on across the cut, in the mean too. Where the two sides then claim one place, followed ground of one side is left out (said, and marked in the layer `seam`); gaps under 5 mm are drawn straight, larger ones stay open. `uw move --pic` takes an ink map along by the same plan (`tools/atlas/inkmove.py` for the published forms), `tools/surf/mended.py` makes the strip's folder anew. `tests/uwmove.py`: without a cut everything comes out as it went in, byte for byte; a made slip taken out puts every point within a column of its sheet, put back it returns. PHerc0172 (3,456 x 190,044 nodes): 127 s and 20 GB of memory for the map; 1.4 % of the followed ground is left out beside its crack; the columns of writing above and below it agree by .50 (correlation, 33 windows of 30 cm), and by .02 at most with the upper part one or two turns to either side, the place it had before among them (.01).

**Patches known to be good** (`uw given`, 31 December 2026). A piece of surface somebody drew or checked by hand can be handed to the whole-scroll solve as fixed ground: the solve goes through it, and strip, votes, links and spacing give way. `windvol.py ... --given DIR` does all of the following; by hand:

1. *A folder of patches*, a tifxyz folder each (`DIR/NAME/x.tif, y.tif, z.tif`), in voxels of the strip's level (`--scale F` multiplies them). The folders may lie in zip files (`DIR/*.zip`); they are read there and never unpacked. Patches made on another scan of the same scroll: `--map FILE`, three lines of four numbers, the strip's z, y, x from the patches'. A surface-compressor file must be turned into tifxyz first.
2. *A table* (`DIR/given.txt` for `windvol.py`), a line for each patch whose number is known, all or in part: `NAME abs N`, or `NAME rel GROUP K`, or nothing at all. Patches of one group lie K turns from one another. The number belongs to the patch's first valid point (first row, then column; the report names the place) and is counted as the volume counts: winding = N + sense x angle / 2 pi, the angle from -pi to pi. A patch may run over several turns: from that point on its number goes with it. A patch in pieces that do not touch: only the first piece has the number, the others are solved for by themselves.
3. `uw given S DIR TABLE P --umb line.txt --sense -1` puts the patches into the strip's nodes and takes out the strip where it lies on them. **It stops here, before anything is solved, if the patches contradict one another**, and names patches and places: two numbers at one place, patches that cross, the inner of two sheets with the higher number, more turns between two patches than there is room for (`--room`, 3 voxels each), a patch that does not close when it is followed round the centre line.
4. `uw pair`, `uw quick`, `uw loop`, `uw dense` as ever, with `P` in the place of `S`. If one patch has an absolute number the whole volume is counted from it.
5. `uw cut VOL line.txt TURNS --given P L.n` cuts the surfaces out of the volume, a tifxyz a turn, rows and columns some 8 voxels apart, with `source.tif` beside them: what each place rests on, 255 where it was given. `TURNS/given.tsv` is the report, a line a patch: its number and where that is from, the largest distance of volume and surfaces from it, the share of the strip on it that asked for another number, and how much of what was read close by was overruled. A patch round which much had to give way is marked: LOOK AT THIS ONE.

In the volume given ground is kind 0. A point of a patch lies within some .1 voxel of the volume's own surface (cells are 2 voxels wide, between them the winding is read off straight). The surfaces are true to .1 to .3 voxel inside a patch; at the edge of a patch that lies off its sheet they step from the one to the other within a mesh width.
To lay the turns flat: `uw lay TURNS OUT` (`tools/uw/uwlay.c`). Their rows are heights of the scan; where the sheet leans, a picture made row by row waves once a turn and is squeezed. `uw lay` puts the whole strip into the plane in one piece, as rigidly as the surface allows, and writes for a flat point every `--step` voxels its column and row in the strip (`map.npy`); whoever has the scan or a finished ink map draws the picture from that. On seven turns of PHerc1447 (60 cm, cells of 16 voxels, 12 threads of a laptop: 52 s) a small circle came out 1.6 times as long one way as the other row by row (95 in 100: 3.6), laid flat 1.02 (1.08). The whole part (117 turns, 9.4 m, 53 million nodes) takes 4 minutes on 20 threads. Its centimetres stay within 1 per cent of those of the rows, except over torn ground. Check: `tests/uwlay.py`, two leaning spirals whose flat form is known.
`uw flat TURNS OUT --native 2 --ct SCAN` (rows 8 voxels apart; `--native 1` for 4) does the same piece by piece and pulls the fibres level on top; it took 8 minutes for those seven turns. It drops triangles longer than `--max-edge` 3 mesh widths, which opens holes along cracks. `--map-only` stops after the map and needs no scan.
Tried on a made scroll whose numbers are known (`tests/uwgiven.py`): a gap over which every link counted a turn too many put the whole outer part a turn off; seven patches, two of them with absolute numbers, put all of it right.

*Many patches made by a program*, thousands of them and without numbers, always contradict one another somewhere, so step 3 would only stop. For these:

1. `uw given S DIR - P --aside 1 --umb line.txt --sense -1` goes on. Where two patches contradict one another on a small part of the ground they share, that part is cut out of the smaller one; where on most of it, the smaller or worse supported one is set aside. `P.aside` lists each with place and reason. `--listed 1` with a table takes only the patches named in it, `--z A,B` only what lies between two planes, `--thin .5` drops mesh points the surface does not need, up to so many voxels off.
2. What the patches say of one another is then evidence and not a rule that must hold (`--soft W` a square of 8 x 8 voxels; `--soft 0`: rules). With rules, a single wrong patch pushes everything outside it a turn away. Each patch is cut into tiles of 64 x 64 points, tied along their borders (`--seam W` a point), so the solve can let one jump a turn.
3. `uw pair`, `uw quick`, `uw loop` with `P`: this gives the numbers, `L.n`.
4. `uw given S P - P2 --numbers L.n --umb line.txt --sense -1` puts the patches together again, each with the number found, cuts one that jumps in two at the seam, and sets aside what still does not fit. `P2` is fixed ground.
5. `uw pair`, `uw quick --given P2`, `uw loop`, `uw dense`, `uw cut --given P2` as above.

The weights matter, and the list of patches set aside does not show whether they are right. Patches say only "at least one turn apart". A surface traced twice, or a layer peeled off a sheet, says so too, and with many small patches and a heavy `--soft` such places add turns all over the scroll while hardly a patch is set aside; with a light one, sheets that lie well apart end up with one number. The strip's word on a patch holds against it, with weight 1 a point (a point is about a square). So take the large patches first, and hold the result against the strip alone: from a sheet to the next one outwards, at the ordinary distance, the number should step by one as often as it does there. `uw dense` and `uw pair` with numbers print that share ("the next sheet is one turn on").
What it does not do: patches alone, without a strip, are solved, but between them there are only the votes' phases and even spacing, so whole turns between two patches far apart are a guess unless both have numbers.

`tools/bench/p3` holds the programs under them; they began with PHercParis3 and carry its name.
`tools/unroll`, `src/spfit.c` (a spiral fit) and `tools/stack` (flat stacks instead of a spiral) are older or other ways. None of the published strips comes from them.

## How fast our own winding net learns and reads

`src/wind96.c`, a net of our own that is still being trained: 28 M parameters, cubes of 512^3, bf16 convolutions, Muon; on a laptop's RTX 5080, 1 January 2027, compiler 4beda54, nwc 47b0eb4. `tools/bench/windbench.sh` times any two programs or settings in turns (`-i`: reading); `wind96 grad` and `tools/gradcmp.py` say whether a faster step is still the same step, on real crops at trained weights.

| | before | after |
|---|---|---|
| a training step: fastest, a fifth, the median | 744, 785, 818 ms | 614, 621, 672 ms |
| memory the step moves; what its maps take on the card | 150 GB; 9.4 GB | 117 GB; 8.9 GB |
| a read of 512^3: fastest, a fifth, the median | 202, 211, 228 ms | 184, 200, 208 ms |
| six real cubes read, written and judged | 3.4 to 3.5 s | 2.0 to 2.4 s |
| one answer judged, on the processor | 250 to 290 ms | 43 to 48 ms |
| the same read with `--w8 64`, `--w8 24`, in turns with bf16 (fastest 172, a fifth 181, median 206) | | 142, 151, 165 ms; 123, 131, 138 ms |

(The laptop's clocks move between one hour and the next, so only numbers of one row belong together. "A fifth": a fifth of the steps were this fast or faster. Three rounds in turns, the last row two.)

- **The norm was the largest cost beside the convolutions.** It went over every map three times: once to add up each group, once to write the scaled map, once more for the gradient. Now a convolution adds up its own channels while it writes them, and a group's mean and spread follow from the sums of its channels (`mp_norm` in `src/net24.h`). Same numbers: cosine 1.0000000 between the old and the new gradient in full f32 on six crops; in bf16 against full f32 at least .9992 on every crop (.9994 before). `--norm 0` is the old form. The ink net (`src/first24.c`) shares it: by a dry count its step at 512 moves 57 GB instead of 69, its maps take 6.0 GB instead of 5.6; not timed.
- **The card does not wait for the processor.** Between two steps it stands still for about 1 ms. What looked like 80 ms a step is the difference between the sum of every kernel's fastest run and the same kernels in a row on a laptop whose clocks move.
- **8 bits to read** (`--w8`, off): the convolutions' operands as 8-bit floats, where the card has products for them. With 64 the answers are .04 to .06 turn (rms) off full f32 on six crops, bf16's .005 (measured with maps between the convolutions still written apart); the shares of wrong cells move by up to .3 of a point, in either direction. With 24 only the shares were looked at, before that last step: up to .3 as well. Good enough to read a scroll, not for a score that is held against one in bf16.
- **The ink reader** (`src/infer.c`) has had this for a while. With 8 loaders the card is busy for 541 of 579 ms a window of 1024^3 at 2.4 um; a loader needs at most .9 s for its part of a window (reading, blending), so 8 of them keep up with a card five times as fast. Blending on the card would gain nothing.
- **Did not help:** nwc's graph search for this step (776, 842, 775 ms against 764, 785, 749); no Winograd when reading (199 ms against 184, fastest); nwc's other ways to add up the statistics with 16-bit maps from 4 MB (`NWC_STAT_BIGLD=0 NWC_STAT_EPI=1 NWC_STORE_BF16=4`: 616, 644, 704 against 612, 616, 626 in turns).
- **Channels at the first level:** 24 are computed in tiles of 32. 32 move 11 % more memory and take 8 % longer (662, 666, 672 against 612, 616, 626 ms, in turns); not changed, since it is another net.
- **With the compiler of the same evening** (mcc ad6e733 and nwc's new weight gradients; three rounds in turns): a step 713, 724, 747 -> 561, 600, 631 ms, the "before" being this table's too; a read of 512^3 192, 198, 215 -> 172, 178, 201. The smallest bf16 cosine to full f32 on the six crops is .9992 as above; that comes from the norm, not from the compiler (nwc's `docs/netperf.md`).
- **A run of many hours: `PX_TRIES=1`** in the environment of the training (not of tests or short runs). The compiler then makes each large kernel in four other ways as well and keeps the cheapest by its own count: about 3 ms of a step, for 47 to 59 s instead of 23 to 25 before the first step of an empty cache. `tools/long.sh`, `tools/ens/bigrun.sh` and `contrun.sh` set it since 1 January 2027; the runs they document were made without. A compiler older than ad6e733 does not know it.

## What came out

Over 18 scrolls and large pieces (`tools/bench/contest/faults.tsv`, 29 December 2026): 130 m of strip. Of the ground on papyrus **41 % is trusted, 52 % likely, 7 % bridged**, by the program's own grades.

How right that is:

- **By fibres.** Papyrus fibres run on along a sheet, so a net that sees fibres can tell when a strip steps to another sheet. On likely ground 0 to 8.5 % of the steps of 3.6 mm end on a wrong sheet, by scroll. On trusted ground of the two scrolls where it was counted apart it was 1 to 4 %.
- **By links.** Up to .43 of the net's own links (PHerc0813, first version) ask for one turn more than the count gave: turns were lost there.
- **By shape.** geocheck called 9.5 to 27.5 % of the trusted and likely ground of the first strips impossible in one way or another, most of it small kinks where pieces join.
- **By hand: nobody has checked a whole strip.** Each published folder's README names its own weak places.

So a strip is good for finding and reading ink, and for training with care. It is not a finished edition of a scroll, and the number of a turn may be off by one from one side of a jump line to the other. The jump lines are published as a layer.

## What did not work

- **A spiral fitted to the whole scroll** by gradient descent lost to the count on both scrolls it was tried on.
- **Links along fibres** over gaps: right in 96 to 98 % of the cases over gaps cut for the test, but they have a word at too few real gaps, and there they are right in 93 %. See [fibres.md](fibres.md).
- **A winding net taught on synthetic scrolls** does not yet read real ones as well as v3. The generator is public: https://github.com/SuperOptimizer/synth .
- **Pressed cores.** Where the sheets are crushed together none of this holds, and the innermost turns of most scrolls are not to be relied on.
