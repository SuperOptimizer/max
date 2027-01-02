# max

Programs that unroll the Herculaneum scrolls from their CT scans and look for ink in them: the working repository behind the unwraps, ink maps and volumes at
https://dl.ash2txt.org/community-uploads/forrest/ , and our work towards the Vesuvius Challenge's
[3D ink detection prize](https://scrollprize.org/prizes).

It is a workshop, not a product. Programs come and go, many expect a rented machine with certain folders, and the comments are written for those who work here.
**Nothing made with it has been checked by a papyrologist.** What a net marks is a net's answer, not proof of ink.

## The parts

| part | where | page |
|---|---|---|
| **Unrolling** with the Vesuvius Challenge's Winding Surface Model v3, weights unchanged | `src/wsm.c`, `tools/uw`, `tools/bench/p3`, `tools/bench/contest` | [unroll.md](docs/unroll.md) |
| **A winding for every place of a scroll**, from a strip and the votes under it (preliminary) | `tools/windvol`, `tools/uw/uwdense.c`, `tools/uw/uwalong.c` | [unroll.md](docs/unroll.md) |
| **Reading ink on the flat strips**: Reader V3, Reader V4 and Studio | `tools/atlas` | [flat-ink.md](docs/flat-ink.md) |
| **A small flat ink net** of our own, 2.8 M weights | `src/flat2d.c`, `tools/flat` | [flat-ink.md](docs/flat-ink.md) |
| **The 3D ink net**: a cube of the raw scan in, ink out | `src/first24.c`, `src/net24.h`, `src/infer.c`, `tools/ph1`, `tools/ph2`, `tools/ens` | [ink3d.md](docs/ink3d.md) |
| **Labels in 3D**: hand labels, infrared, flat maps wound back into the scroll | `tools/labels3d.py`, `src/splat.c`, `src/dense.c`, `tools/dense.sh`, `tools/scribble` | [labels.md](docs/labels.md) |
| **Fibres**: judging unrolls by them, and pulling a strip back into its sheet | `src/fibre.c`, `src/mend.c`, `tools/onface.py`, `tools/bench/fib` | [fibres.md](docs/fibres.md) |
| **Checks**: impossible surfaces, slipped turn counts | `tools/uw/geocheck`, `tools/bench/contest` | [unroll.md](docs/unroll.md) |
| **Ground nobody may learn from** | `tools/forbid.py`, `data/forbidden.tsv`, `data/heldout-ink.tsv` | [forbidden.md](docs/forbidden.md) |
| **Rented cards** that may vanish at any moment | `tools/rent` | [rent.md](docs/rent.md) |

`data/` holds tables: scans, bars, held-out boxes, what every label set is and whose. No scan, no label image and no weights. Tools for another reader exist and are kept apart.

## What works, and what does not

- **Works:** whole scrolls and loose pieces laid as one flat strip, mostly without a hand in it, from scans of 8 to 9.6 um. Of the ground laid on papyrus the program itself calls about two fifths trusted and most of the rest likely.
- **Does not yet:** a strip is not one unbroken sheet. The number of a turn may be off by one across thousands of short lines, and by the papyrus' own fibres 0 to 9 % of the steps on "likely" ground end on a wrong sheet. Crushed cores are the worst.
- **Works:** the mean of the three flat readers shows letters on many of these strips, some of them known before from the challenge's own work.
- **Works:** our small flat net comes near that mean (AUC .848 against .852 on eight scrolls it never saw) at a small part of its cost. It copies its teachers' false marks as well. Where the writing is plain, its strokes are paler and more often broken than in the mean of the three readers: it is good for finding writing, not for reading it.
- **Does not yet:** our 3D ink net. It ranks ink above blank on scrolls it never saw (AUC .77 to .78 against hand labels of two of them), but it draws patches and dots where the flat readers draw strokes. Its training rests until there are more hand labels.
- **Did not help:** synthetic scrolls for the winding net, fibre links in the turn count, dense label volumes for the 3D net as we built them first. The pages say more.

## Build

Everything new is C, built with two of our own public repositories: [microc](https://github.com/SuperOptimizer/microc) (the compiler, `mcc`) and
[nwc](https://github.com/SuperOptimizer/nwc) (compiles and runs the nets; NVIDIA cards, or the processor alone). Build these two first.

**On Linux** (x86-64; any C compiler for the first step, `make`, `git`, `curl`, `bzip2`):

    git clone https://github.com/SuperOptimizer/microc && cd microc
    sh libc/ext/fetch.sh && make desk-install DEST=$HOME/mcc       # the compiler and the libraries it needs; $HOME/mcc must not be there yet
    cd .. && git clone https://github.com/SuperOptimizer/nwc && cd nwc && make MCC=$HOME/mcc/mcc

**On Windows**, in Git Bash: nwc's README, "Windows". There is no ready-made `mcc.exe` to fetch yet, so the first one has to be built on Linux or WSL (`make win-install` in microc).

Then max itself, in Git Bash or a shell on Linux:

    export MCCDIR=/path/to/the/folder/of/mcc NWC=/path/to/nwc      # C:/... on Windows
    sh build.sh train infer box                                    # out/train, out/infer, out/box; any src/NAME.c goes by its name; uw, stk, synscroll too

The repository held Python too, until 2 January 2027. What belonged to finished jobs (the unrolling of the corpus, the flat inking, the making of the 3D net's labels) has been taken out and lies under the tag
[`last-with-python`](https://github.com/SuperOptimizer/max/tree/last-with-python): a `.py` that a page, a table or a comment here names is found there. The few that are left (guards, tests, renting) are being written anew in C; they need Python 3 with numpy, some scipy or zstandard.

## A small run

No card, no download, some ten minutes on four cores: it makes a small volume whose "ink" is wherever the voxels are bright, trains the first 3D net on it from random weights, reads the volume with it and checks the answer.

    export NWC_MCC=$MCCDIR/mcc NWC_CACHE=$PWD/out/cache            # mcc.exe on Windows, and $MCCDIR/bin on the PATH
    NWC_BACKEND=cpu MCUDA_BACKEND=cpu P=32 STEPS=200 Q=128 T=96 sh tests/infer.sh out/small

The last line is `ok`. With a card, leave out the settings before `sh`. The other tests lie in `tests/`; the head of each says what it needs.

## Data

- Scans: the Vesuvius Challenge's [open data](https://scrollprize.org/data); smaller copies of most in our [upload folder](https://dl.ash2txt.org/community-uploads/forrest/), under `volcomp/SCROLL/volumes`.
- Ours, in the same folder: `segments/max-unroll-DATE` (strips, each with a README that names its faults), `segments/.../ink`, `representations/predictions/ink` (maps, pieces, label volumes), `representations/predictions/windings` (WSM v3's votes).
- **RESERVED** in a name: it holds ground from the top third of a Grand Prize scroll. Whoever enters the prize may not train on it.
- Weights: the small flat net, https://dl.ash2txt.org/community-uploads/forrest/models/ink2d-small-2.8m/ (CC BY-NC 4.0). Those of the 3D ink net are not out yet.

## The prize's rules, as kept here

- The 3D ink net sees a cube of at most 2.5 mm a side of the raw scan, one channel, and nothing else: no surface, no winding, no direction.
- Nothing is learnt from the highest third of the 13 Grand Prize scrolls, in any form. `tools/forbid.py` answers for every program, and a trainer without the table does not start.
- No synthetic ink, anywhere.

## Licence

The code is MIT (`LICENSE`), parts of it after code by others (`THIRD_PARTY.md`). **Not MIT but CC BY-NC 4.0:** maps, label volumes and weights that Studio had a part in, our 3D ink net and our small flat net among them. Things made from the scans keep the scans' terms.
