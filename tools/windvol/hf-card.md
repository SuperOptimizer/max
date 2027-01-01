---
license: cc-by-nc-4.0
pretty_name: Dense winding volumes of the Herculaneum scrolls
tags: [vesuvius-challenge, herculaneum, papyrus, computed-tomography, segmentation, 3d]
viewer: false
---

# Dense winding volumes of the Herculaneum scrolls

For nearly every place inside a rolled papyrus scroll one number: how many turns it lies from the centre line, going outwards. Papyrus and the air between the sheets both have a value; a second byte says how far that value may be trusted. The volumes were made to teach nets that read windings, and to look up which turn a place belongs to.

They are made by a program from the CT scans of the [Vesuvius Challenge](https://scrollprize.org), out of unrolled surfaces and the answers of a winding net. **They are preliminary**: checked by figures and by a few planes, not cell by cell. Each folder's `README.txt` gives the figures of that scroll, its known doubts and its sources; it goes before anything said here.

## What lies where

```
SCROLL/dense-9.6um-20261231[-RESERVED][-NOT-FOR-TRAINING]/
  README.txt               the scroll's figures, doubts, sources
  layers/zNNNNN            64 planes of cells from plane NNNNN on
  centre-line-z-y-x.txt    where angles are measured from
  readwind.py              reads any box (numpy, zstandard)
  wraps-*.png              planes coloured by wrap
  never-train.tsv          places kept for testing nets, where there are any
  never-train-64.u8.zst    a mask of ground no training cube may hold, where there is any
  files.tsv                size and sha256 of every file
```

A cell is 2 x 2 x 2 voxels of the scan level named in the folder's README (7.9 to 9.6 um a voxel), so it is as large as one voxel of the next coarser level: 15.8 to 19.2 um. The scans themselves are not here; they lie on [dl.ash2txt.org](https://dl.ash2txt.org).

## Read this first

- **`-NOT-FOR-TRAINING`**: nets that read windings are judged on these scrolls. Do not teach them with these volumes: PHerc0125, PHerc0268, PHerc0332, PHerc0343, PHerc0490A, PHerc0846A, PHerc1218, PHerc1451.
- **`never-train.tsv`**: boxes in which nets are tested, also in scrolls that may be learnt from. Keep training cubes off them.
- **`never-train-64.u8.zst`**: a mask in the folders of scrolls whose count of turns may step by one somewhere. A training cube that holds any part of a block marked 1 may have both sides of such a step in it: leave it out. The README says where the blocks lie and how the file is read.
- **`-RESERVED`**: the volume holds the top third of a Grand Prize scroll of the Vesuvius Challenge. Whoever enters that prize may not train on that third, nor on anything made from it.
- **What to learn from**: papyrus of kinds 1 and 7 without the marks 32 and 128. On papyrus of the other kinds the number is often a turn off. The value of air is smooth and means no sheet.
- **The very core is not solved.** Within some 100 cells of the centre line the sheets are knotted.
- **Whole numbers come from one flat strip a scroll.** Where that strip steps onto a neighbouring turn, the volume does so too. READMEs name the places where that is known or likely. Where a README says that the count was mended, the volume's numbers differ from the published strip's.

## Reading a box

```python
import readwind   # it lies in every folder
W, K = readwind.window(".", (z, y, x), (256, 256, 256))   # cells, counted from the scan's first voxel
good = (((K & 7) == 1) | ((K & 7) == 7)) & ((K & (32 | 128)) == 0)
```

`W` is a float32 in turns, `nan` outside the scroll. `K` is a byte: the kind in its lowest three bits, marks above them. To fetch one scroll:

```
hf download REPO --repo-type dataset --include "PHerc0139/*" --local-dir windings
```

| `K & 7` | where the value comes from |
|---|---|
| 0 | given: a surface known to be good was laid down there (only where a README says so) |
| 1 | read: the published flat strip says so |
| 2 | filled from the surroundings: not sure on papyrus |
| 3 | the strip read it, but the surroundings overruled it by over half a turn |
| 4 | the winding net says where in its turn it lies, the whole turn comes from the surroundings: not sure |
| 5 | outside the scroll, no value |
| 6 | bright but no papyrus: film or a tube round the scroll |
| 7 | papyrus the strip did not read that hangs together with read papyrus: the value is carried on along its own sheet |

| mark | meaning |
|---|---|
| 8 | papyrus beyond the outermost read cell |
| 16 | eased, so that `W` grows outwards |
| 32 | `W` falls outwards all the same: wrong there |
| 64 | `W` hardly grows |
| 128 | beyond the outermost read cell of its direction: a guess |

## From W to a wrap

With `a = atan2(y - cy, x - cx) / (2 pi)`, `cy, cx` from the centre line at that height, and `s` the way the scroll is wound (+1 or -1, given in each README), `W - s a` stays the same along one sheet within a turn. The wrap a papyrus cell belongs to is `round(W - s a)`; where `a` jumps from 1/2 to -1/2 the sheet goes on in the next number. The written side (recto) is the inner side of the papyrus with one number.

## The files

A layer holds 8 int64 (first plane, planes, rows, columns, chunk = 64, steps a turn = 256, first voxel y, x), an int64 a chunk that says where its bytes end, then the chunks, each a zstd frame: the first winding as int32, for 64^3 cells the low and then the high bytes of the 16-bit step from the cell before, then the kinds. A chunk without bytes lies outside the scroll. `readwind.py` is the reference.

## Sources and licence

- Scans: Vesuvius Challenge, under its data terms.
- Papyrus and the place within a turn: Winding Surface Model v3 by ScrollPrize ([weights](https://huggingface.co/scrollprize/winding_surface_model_v3)), unchanged.
- Whole turns: the unrolled strips under [community-uploads/forrest](https://dl.ash2txt.org/community-uploads/forrest/volcomp/), named in each README.
- Program: [github.com/SuperOptimizer/max](https://github.com/SuperOptimizer/max), `tools/windvol` and `tools/uw`.
- Made by MAKER. CC BY-NC 4.0, as the data they are made from.
