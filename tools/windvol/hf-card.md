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
  dense.zarr/              the volume: one zarr v3 group, compressed with volcomp
    winding                int32, turns x 256
    kinds                  uint8, where the value comes from, and marks
  centre-line-z-y-x.txt    where angles are measured from
  readwind.py              reads any box (needs numpy and volcomp_zarr)
  wraps-*.png              planes coloured by wrap
  never-train.tsv          places kept for testing nets, where there are any
  never-train-64.u8.zst    a mask of ground no training cube may hold, where there is any
  files.tsv                size and sha256 of every file
```

A cell is 2 x 2 x 2 voxels of the scan level named in the folder's README (7.9 to 9.6 um a voxel), so it is as large as one voxel of the next coarser level: 15.8 to 19.2 um. The scans themselves are not here; they lie on [dl.ash2txt.org](https://dl.ash2txt.org).

## Read this first

- **`-NOT-FOR-TRAINING`**: nets that read windings are judged on these volumes. Do not teach such nets with them: NFTLIST
- **`never-train.tsv`**: boxes in which nets are tested, also in scrolls that may be learnt from. Keep training cubes off them.
- **`never-train-64.u8.zst`**: a mask in the folders of scrolls whose count of turns may step by one somewhere, NMASK of them. A training cube that holds any part of a block marked 1 may have both sides of such a step in it: leave it out. How it is read stands below.
- **`-RESERVED`**: the volume holds the top third of a Grand Prize scroll of the Vesuvius Challenge. Whoever enters that prize may not train on that third, nor on anything made from it.
- **What to learn from**: papyrus of kinds 1 and 7 without the marks 32 and 128. On papyrus of the other kinds the number is often a turn off. The value of air is smooth and means no sheet.
- **The very core is not solved.** Within some 100 cells of the centre line the sheets are knotted.
- **Film is not marked everywhere.** Kind 6 is missing where the scan was not read for the volume; bright cells at the rim may be no papyrus there. The README says so.
- **Whole numbers come from one flat strip a scroll.** Where that strip steps onto a neighbouring turn, the volume does so too. READMEs name the places where that is known or likely. Where a README says that the count was mended, the volume's numbers differ from the published strip's.

## The volumes

COUNTLINE Sizes are those of the whole folder.

TABLE

- **training**: "no" is `-NOT-FOR-TRAINING`; "RESERVED" holds the top third of a Grand Prize scroll.
- **doubt**, about the count of turns, from comparing the strip with the columns of writing: **none**: the ink shows no step where it speaks, which is no proof that there is none. **weak**: one test or one ink map shows a step, another does not. **likely**: in a part of the scroll the count is probably a turn off; the mask bars the place. **open**: the tests disagree, nothing is proven. **mended**: a step was found and mended, by the ink alone.

## Reading a box

The volumes are compressed with [volcomp](https://github.com/SuperOptimizer/volume-compressor), whose zarr codec is built from its source (1.5.0 or later; cmake, ninja and a C compiler):

```
git clone https://github.com/SuperOptimizer/volume-compressor && cd volume-compressor
cmake --preset release && cmake --build --preset release --target volcomp_shim
cp build/release/libvolcomp.so python/volcomp_zarr/ && pip install "./python[zarr]" zstandard huggingface_hub
```

With `readwind.py`, in a folder fetched whole:

```python
import readwind   # it lies in every folder
W, K = readwind.window(".", (z, y, x), (256, 256, 256))   # cells, counted from the scan's first voxel
good = (((K & 7) == 1) | ((K & 7) == 7)) & ((K & (32 | 128)) == 0)
```

With zarr, from the disk or straight from here:

```python
import numpy as np, zarr, volcomp_zarr
g = zarr.open_group("hf://datasets/REPO/PHerc0139/dense-9.6um-20261231/dense.zarr", mode="r")
box = np.s_[3000:3128, 1900:2028, 1900:2028]   # the same cells as readwind's
K = g["kinds"][box]
W = np.where((K & 7) == 5, np.nan, g["winding"][box] / 256)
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

## Keeping off the mask

`never-train-64.u8.zst` is one zstd frame of bytes, z slowest, one for each block of 64 x 64 x 64 voxels of the scan level, which is 32 x 32 x 32 cells: 1 is barred, 0 is free. Its three sizes stand in the folder's README, in the paragraph on the mask. The boxes that `never-train.tsv` keeps for winding nets (`wind` in its first column) are marked in it too.

```python
import numpy as np, zstandard
n = (297, 132, 132)   # PHerc0191's, from its README
M = np.frombuffer(zstandard.ZstdDecompressor().decompress(open("never-train-64.u8.zst", "rb").read()), "u1").reshape(n)
def free(at, size):   # may this box of cells be learnt from?
    return not M[tuple(slice(a // 32, (a + s + 31) // 32) for a, s in zip(at, size))].any()
```

The mask bars the heights at which the ink puts the step, and rings round the scroll where the step begins and ends; no free cube of 512 voxels (256 cells) holds both sides. Where a README says that the barred heights hold 95 % of the likelihood, that is what the ink tells, not a proof. Folders without a mask may still have a `never-train.tsv`: its boxes are in voxels of the scan level (`z0 y0 x0 z1 y1 x1`), so half of that in cells; `not_for` says which nets are tested there.

## The files

`dense.zarr` is a zarr v3 group of two arrays on one grid. Cell (z, y, x) of the arrays is cell (z, y, x) of the scan, without an offset: voxel (z, y, x) of the scan's next coarser level. Chunks are 128^3, in shards of 1024^3. `winding` holds `W` x 256 as int32, without loss, and 0 where the kind is 5; `kinds` is uint8 with 5 as its fill value. A chunk that is missing lies wholly outside the scroll. The group's attributes name the scan, its level, the voxel, the first cell and the number of cells inside. `src/windzarr.h` of the program below reads the group in C.

Until 1 January 2027 some folders held the same cells as `layers/zNNNNN`; `readwind.py` reads that form as well.

## Sources and licence

- Scans: Vesuvius Challenge, under its data terms.
- Papyrus and the place within a turn: Winding Surface Model v3 by ScrollPrize ([weights](https://huggingface.co/scrollprize/winding_surface_model_v3)), unchanged.
- Whole turns: the unrolled strips under [community-uploads/forrest](https://dl.ash2txt.org/community-uploads/forrest/volcomp/), named in each README.
- Program: [github.com/SuperOptimizer/max](https://github.com/SuperOptimizer/max), `tools/windvol` and `tools/uw`.
- Made by MAKER. CC BY-NC 4.0, as the data they are made from.
