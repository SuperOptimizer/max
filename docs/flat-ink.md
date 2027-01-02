# Ink on the flat strip

*The Python programs named on this page, and the shell scripts around them, lie under the tag [`last-with-python`](https://github.com/SuperOptimizer/max/tree/last-with-python).*

## The three readers

On every strip three nets by others read 17 or more layers of the scan about the written face: **Reader V3** and **Reader V4** (Domenico Russo) and **Studio** (Priyank Aranke). nwc runs all three; `tools/atlas` feeds them:

- `boxes.py`, `strip.py` cut a strip into pieces, `ink.py` reads them (`serve.py` is its part that talks to the nets), `way/` runs that on rented machines and joins the maps.
- Published are each net's own map, their plain mean, and the pieces as tables, in the strip's own grid.
- A strip can be read from both sides of the sheet. The published maps are of the side that faces the core.

**How to read the maps.** The mean is the picture to look at. Marks are often false: on ground where most likely nobody wrote, Studio marks 8 to 12 % of the area, V3 and V4 1 to 3 %. All three also mark scroll cases, crusts, and dark patches of several millimetres. Rows and columns of letter-sized strokes are the sign to look for, not brightness.

## A small net of our own

`src/flat2d.c`, `tools/flat`: 17 layers in, ink out, 2.81 million weights, against 34.5 million of Reader V3 and 223 million of Studio. Random weights at the start, taught by the mean of the three readers over 27 scrolls and fragments, 200,000 steps. Weights, card and pictures: https://dl.ash2txt.org/community-uploads/forrest/models/ink2d-small-2.8m/ . nwc reads with it as well (`inksdk`, and `inksurf` for a published strip).

AUC against published labels on eight scrolls that it never saw (.5: guessing):

| | AUC | blank marked where half of the ink is found |
|---|---|---|
| ours | .848 | 7.9 % |
| Reader V3 | .797 | 12.8 % |
| Studio | .852 | 7.6 % |
| mean of the three | .852 | 8.0 % |

A square centimetre takes it .14 s on a laptop's RTX 5080; the three together take 7.4 s.

- **It copies its teachers' mistakes.** Where most likely nobody has written it marks 3 % of the ground, as they do, and longer training did not change that.
- The error of one training run is about .007 in AUC. One long run was made.
- The figures above count pixels, not letters. Where the writing is plain, its strokes are paler and more often broken than in the mean of the three readers: it is good for finding writing, not for reading it. We use it for a first look, not in place of the three.
- **To choose where the three should read first:** on three scrolls (PHerc1667, 0009B, 0841), cut into squares of 2 cm, the half of the ground where the small net marks the most strokes held .95 to 1.00 of the tenth where the three mark the most, its best 30 % held .85 to .99, its best fifth .72 to .94. That is agreement with the three, not with the truth.

To train one: `tools/flat/cut.py` and `wide.py` cut the ground (with the published maps as labels, and without what `data/forbidden.tsv` and `data/heldout-ink.tsv` bar), `flat2d train LIST OUT --net 12/18,36,72,108,144,144/1,2,2,3,2,1` trains, `tools/flat/bench.py` judges, `flat2d read` and `tools/flat/whole.py` read what `cut.py` has cut.

**To read a whole unwrap**, from its public folder and nothing else:

```
python tools/flat/quick.py ink2d-small-2.8m.nwc PHercNNNN/segments/UNWRAP OUT        # a strip
python tools/flat/sheets.py ink2d-small-2.8m.nwc PHercNNNN/segments/SHEETS OUT       # loose sheets, both faces; --core 1: sheets out of a scroll, only the face towards its core
```

Only those parts of the scan are fetched that lie at the sheet, each once, while `flat2d whole` cuts a swath of 7.7 cm on all processors and reads the one before it. `OUT/map.u8.zst` is the map, a byte a pixel of 9.362 um, `OUT/map.json` says what it is, `OUT/pictures` are to look at.

It looks at the ground four times: as it is, upside down, mirrored, and both. Each view's windows stand edge to edge, the grids of the four half a window beside one another, and all four are summed under one hat, so there are no seams and four views cost what one costs with windows half over one another. Against four full views (`--hop 128`, four times the work) the correlation on 121 cm2 is .996; one full view alone has .992.

**Speed** (1 January 2027, RTX 5080 Laptop, `NWC_TUNE=0`, arms in turns, medians of three rounds). A training step, 16 windows of 256: 145 -> 105 ms, and 4.70 -> 2.45 GB of buffers. The next step is laid out while the card works on the last one (by itself 137 ms, one round), and maps of 16 MB and more are kept in bf16, as the convs read them (`NWC_STORE_BF16=16`, set by the program unless the environment says otherwise). The gradient is as near full f32's as it was: cosine .9993 and .9998 on two batches at step 200 both ways, .9988 to .9992 before and .9985 to .9991 after at step 200,000, where little of it is left; the loss at step 200 is the same to four places. The loader has to keep up: a window takes it some 22 ms of a processor core, so give it `--jobs 4` or more. Reading, 8 windows at a time: 1.84 -> 1.53 ms a window (rounds 1.82 to 1.88 and 1.45 to 1.72): the norms take both sums in one pass over a map (`FLAT_NORM=1`: as in training) and every map is bf16; on six pieces of one scroll the maps differ by 2 of 255 at most, and .007 % of the pixels cross the middle. In training that norm is slower (124 ms). `--gradout FILE` writes a step's gradient, for the next change of number formats.

**Licence:** Studio's maps are among its teachers, so its weights and maps are CC BY-NC 4.0.

It is no entry for the 3D prize: it is shown the flattened sheet.
