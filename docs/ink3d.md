# The 3D ink net

*The Python programs named on this page, and the shell scripts around them, lie under the tag [`last-with-python`](https://github.com/SuperOptimizer/max/tree/last-with-python).*

It is given a cube of the raw scan and says for every voxel of it how likely ink is. Nothing else goes in: no surface, no winding, no direction to the core.

## The net

- **Input:** 1024^3 voxels at 2.4 um, 2.458 mm a side, one channel. Scans of 8 to 9.6 um are interpolated up, finer ones used nearly as they are.
- **Shape** (`src/net24.h`): a U-Net whose first layers have a stride, with some attention at the bottom, so that the large window is used and not only fed in. The settings are the string `--net24` in `tools/ph2/go.sh`.
- **Trainer:** `src/first24.c`. **Reading a scan:** `src/infer.c`, `infer CKPT SCAN OUT --net24 ..`; cubes may overlap and are blended.
- **What it wrote:** `src/inkstrip.c` shows a 3D ink volume along a laid strip (the most over the layers about the written face; `--flip 1` the other side, a control). `src/inkpack.c` packs infer's output with volcomp and builds its coarser levels.
- **Before it:** a U-Net of 25 million weights on 192^3 at 9.6 um (`src/train.c`, `src/net.h`). The small run in the README trains this one, because it fits on a processor.

## How it was trained

Each step started from the one before; the first from random weights.

| step | ground | programs |
|---|---|---|
| 1 | PHercParis4 alone: the scan at 2.4 um, the team's published 3D ink map as the target | `tools/ph1` |
| 2 | a mixture of the hand labels of many scrolls and fragments, and the readers' maps on published surfaces | `tools/ph2` |
| 3 | the big run: the same in more variety | `tools/ens/bigrun.sh` |
| 4 | more crops with strokes in them | `tools/ens/stroke.sh` |
| 5 | the long run: 300,000 crops of 512^3 on strips of the contest scrolls, below the reserved thirds; the mean of the last eight saves is kept | `tools/ens/contrun.sh` |

The rented machine's paths stand in these scripts as they were. They document what was done; they are not a button to press. Only `PX_TRIES=1` in the long runs' scripts came later, for the next ones ([unroll.md](unroll.md), "A run of many hours").

## How good it is

- **On scrolls it never saw** (hand labels of PHerc0306B and PHerc0343, 0.7 cm2 of ink): AUC .77 and .78. The best flat reader is .02 to .05 better on scrolls new to both.
- **By eye it draws dots and blotches where the flat readers draw strokes.** Letters are seldom readable in it.
- **Long training on some scrolls helps those scrolls.** Places kept back on them rose from .82 to .86 and from .84 to .89. The scrolls outside the list did not move (-.008 +- .011).
- Scores against the flat readers' maps measure agreement with them. They do not prove ink.

## What helped

Measured with paired errors, often on one or two trainings; the best of many trials is flattered.

- **More scrolls,** with the number of labels held fixed: +.045 from three to six, nothing more from six to eight.
- **More steps:** +.03 for three times as many. **The mean of several nets:** +.02.
- **Averaging the weights** over the end of a run, or pulling them part of the way back to the start: free, up to +.03 on strange scrolls after a short run.
- **Lightly packed scans.** Strong compression costs ink: volcomp at quality 8 cost .01 against quality 1.
- **Reading the answer a little in front of the written face** and not evenly about it: +.02 to +.03, without any training.

## What did not

- **Dense labels:** whole strips of the readers' maps wound back into the scroll as solid ink. The net learnt them and read unseen scrolls worse, -.05 to -.06 (one run an arm).
- **Teaching itself first** by hidden cubes of texture or grey: worse than an untrained net, at the last maps, after a short run.
- Wider nets, other optimisers, stronger changes to the grey, labels filled behind the face: level or worse.
- **Synthetic ink was never used.**

Training rests since 29 December 2026 until there are more labels drawn by hand.

## Data and licence

`data/items-train.tsv`, `data/labels.tsv` and `data/set-sources.tsv` name the sets, their makers and licences; [labels.md](labels.md) says how they were made. Some of the teachers are CC BY-NC 4.0, so the net's weights and maps are too.
