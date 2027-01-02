# Labels

*The Python programs named on this page, and the shell scripts around them, lie under the tag [`last-with-python`](https://github.com/SuperOptimizer/max/tree/last-with-python).*

What the ink nets learn from. No label lies in this repository, only tables of them and the programs that make them.

## Which there are

| kind | made by | marks |
|---|---|---|
| **Drawn by hand** on a flattened surface | many people of the Vesuvius Challenge | strokes, often wider than the ink and sometimes drawn over a net's answer |
| **Infrared**: ink seen in photographs of the open face of fragments | EduceLab | the only labels that owe nothing to a net; open surface only |
| **Drawn in the scan itself** (stos) | the Vesuvius Challenge team | thin lines on the written face |
| **Readers' maps**: Reader V3, V4 and Studio, or their mean, over surfaces that were unrolled | nets | many, and with the nets' mistakes in them |

- `data/labels.tsv`: every set that was looked at, its scroll and scan, area, maker, licence, and whether we took it.
- `data/set-sources.tsv`: where the surface under each set comes from, and its licence.
- `data/items-*.tsv`: the training lists as the trainer read them.
- `data/label-nets.tsv`: which nets may give labels at all; a program refuses the others.

A net's map as a label teaches agreement with that net. It does not make the ink true.

## From a flat label into the scan

`tools/labels3d.py` with `src/splat.c` (a canvas on a mesh) and `tools/soft3d.py` (a net's map on a strip):

1. The written face is found at each place from the scan itself: the edge where papyrus begins.
2. Ink is put on a thin shell about it, from two voxels inside to one outside, and never as a column through the sheet.
3. Blank is put where somebody said so: unpainted ground inside a mask that vouches for it, off a rim about the paint.
4. Everything else is **unknown** and teaches nothing: the neighbouring sheets, the depth nobody measured, holes.

In the files: 0 unknown, 1 blank, 2 blank only by its place (air, the inside of the sheet), 255 ink, values between for a net's soft answer.

## Whole strips as solid ink

`sh tools/dense.sh NAME` (`src/dense.c`, `tools/dense.py`, a line in `data/dense.tsv`) winds the readers' mean over a whole strip back into the scroll: ink 38 um deep from the written face, only in papyrus, never in air; blank on the read sheets; unknown where no strip lies. The volumes are published under `representations/predictions/ink/dense-3d-...`. **As labels for the 3D net they did harm** ([ink3d.md](ink3d.md)); as a picture of where the readers see ink in the scroll they are what they are.

## Drawing by hand

`tools/scribble/page.html` is a page on which one draws thin lines, ink or no ink, on a piece of strip. From each line ground grows over what the readers' maps say alike, a short way only and never near a line of the other kind; where the readers disagree with the line, the line alone counts. The rule is that of villa's stos. `tools/atlas/painted.py` takes the lines back into the scan. The page is written for a store of its own and needs one put under it.

## What is never a label

- Anything from the reserved thirds ([forbidden.md](forbidden.md)).
- The scrolls and places kept for judging.
- Synthetic ink.
