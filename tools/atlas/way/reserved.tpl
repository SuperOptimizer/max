# RESERVED: ink maps of the top part of @SCROLL@

**RESERVED. This is the top third of the papyrus (z @BAR@ and above in the scan that was read), held back for the Vesuvius Challenge's Grand Prize. Nobody who enters the ink prize may train on it: not on these maps, not on pictures of them, not on anything made with them. They are here to be read.** There are no label volumes and no lists for training, and none of it goes into the training of our own nets.

The answers of three published ink nets on the side that faces the core of the unwrap [@UNWRAP@](https://dl.ash2txt.org/community-uploads/forrest/volcomp/@SCROLL@/segments/@UNWRAP@/), on its trusted and likely ground@LEAVE@. That unwrap holds the whole scroll. Read here is its ground above the bar, and a rim of up to 1 cm below it, so that nothing between the two parts is missed. The part below the bar was read on an unwrap of its own: [reader-v3-v4-studio-max-unroll-20261227-vctomo](https://dl.ash2txt.org/community-uploads/forrest/volcomp/@SCROLL@/representations/predictions/ink/reader-v3-v4-studio-max-unroll-20261227-vctomo/). Read the unwrap's README first: it is made by a program and has faults that nobody has corrected.

**These are answers of nets, not checked ink.** A mark here is no proof of a letter: these nets also mark fibres, cracks and the backs of sheets. Everything is here as it came out.

Only the side that faces the core was read, the outer side nowhere.

State: @STATE@.

## Files

The unwrap is one map of @ROWS@ rows and @COLS@ columns, a node every 8 voxels of @UM@ um. The pictures were taken from the scan it was made on, @SCAN@@VCT@. It was read in pieces, and the pieces are kept together by where they lie in that scan: in boxes of 1536 voxels a side. The boxes come in the order from the core outwards.

- `maps/BOX-NN.parquet`: up to about 64 pieces, a row a piece.
- `pictures/ink-NNN.jpg`: the ink on the strip at half size (18.7 um a pixel), as a reader sees the side that faces the core: the outer end at the left. It is a true view, no mirror image, with z @ZDIR@ from top to bottom; which end was up when it was written is not known from that. The mean of the three nets, dark where the nets say ink (p .1 and less is white, .9 and more black), mid grey where nothing was read. Centimetres from the core end of the strip stand above and below. The numbers and cuts are those of the unwrap's own `strip-NNN` (50 cm each, 1 cm shared). A picture goes up as soon as all of its ground is read.
- `overview.jpg`: all that is read here on one sheet, 169 um a pixel, lines under each other to be read like a book: the outer end at the top left, the core at the bottom right.
- `overview-grades.jpg`: the unwrap's own grades in the same layout, to lay beside it. White: trusted; light grey: most likely; dark grey: bridged, that is drawn between two known places without papyrus being followed, and not read for ink; mid grey: nothing.
- `boxes/BOX.npz`: the box's own part of the unwrap's map (places, grades, the list of pieces), the input of the program that made the maps; not needed to use them.
- `boxes.csv`: every box with its low corner (z, y, x, voxels of that scan), and what is here of it.

| Column | What it holds |
|---|---|
| `id` | the piece: row and column of its corner node on the unwrap's map |
| `top`, `left`, `height`, `width` | its place on the whole map in pixels of 9.362 um, @PX@ to a node of the map; pieces do not overlap |
| `v3_core`, `v4_core`, `st_core` | Reader V3, Reader V4, Studio on the side that faces the core |
| `mask` | 0 not read, 1 within 16 pixels of the edge of what was read (less certain), 2 read |
| `grade`, `z` | lowest grade of ground that counts (2: likely; 3 is trusted), height of the piece in the scan |

Every map is `width` bytes a row, row by row. 0 means not read, else `p = (value - 1) / 254`, in 64 steps. The plain mean of the three nets is not stored: take it from the three.

All maps lie as the unwrap's map is stored: column 0 at the core, rows with @ZDIR@ z. Seen so, one looks at the sheet from outside. To see the side that faces the core as a reader would, mirror the picture left to right.

```python
# pip install pyarrow numpy pillow
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

row = pq.read_table("maps/@FIRST@-00.parquet").slice(0, 1).to_pylist()[0]
shape = -1, row["width"]
nets = [np.frombuffer(row[f"{n}_core"], np.uint8).reshape(shape) for n in ("v3", "v4", "st")]
mask = np.frombuffer(row["mask"], np.uint8).reshape(shape)
mean = np.where(mask > 0, (np.mean(nets, 0) - 1) / 254, 0)
Image.fromarray((mean[:, ::-1] * 255).astype(np.uint8)).save(row["id"] + ".png")
```

## How they were made

- 17 layers, 9.362 um apart, along the surface's normal, the middle one on the surface. Pieces of 92 nodes a side, one every 80; bridged ground and a smoothly carried-on rim give the nets context, but answers are kept only on trusted and likely ground without grit.
- Where the unwrap jumps from one turn to another (neighbouring nodes more than 24 voxels apart in the scan), the piece is cut there.
- Reader V3 and V4: windows of 384 pixels every 192, blended. Studio: windows of 128 pixels every 64.
- The side that faces the core is read as one sees it from there: layers turned round and the picture mirrored, then laid back.
- Run with [nwc](https://github.com/SuperOptimizer/nwc); each file's metadata names the build.

## Credit and licences

| What | By | Licence |
|---|---|---|
| [Reader V3](https://huggingface.co/domenicor046/reader-v3), [Reader V4](https://huggingface.co/domenicor046/reader-v4) | Domenico Russo | MIT |
| [Studio](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt), soft-loss release of 23 October 2026 | Priyank Aranke | maps CC BY-NC 4.0 |
| The scan | Giorgio Angelotti et al., [Vesuvius Challenge](https://scrollprize.org/data) | the challenge's data terms |

So the `st_` maps, and the pictures, which are means of all three, are for non-commercial use with credit (CC BY-NC 4.0); the `v3_` and `v4_` maps are MIT.
