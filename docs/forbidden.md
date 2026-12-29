# Ground nobody may learn from

Two tables, and every program that picks ground asks both. No program keeps a list of its own, because lists inside programs drift apart. A trainer that finds the first table missing does not start.

| table | holds |
|---|---|
| `data/forbidden.tsv` | the reserved thirds of the Grand Prize scrolls, on every scan of them; scrolls closed whole for judging; the judges' boxes for the winding nets |
| `data/heldout-ink.tsv` | what the ink nets are judged on: whole scrolls and fragments, segments, single boxes |

`data/holdout-p3.txt.gz` holds PHercParis3's places kept back; the programs ask it as well.

## The columns

`not_for` says who is barred, `scroll` and `scan` where (`*`: every scan), `z0 .. x1` the box in level 0 voxels of that scan (a dash: no end), `round_um` how far round it too, `why` in a few words.

| not_for | |
|---|---|
| ink | no ink net learns there |
| wind | no net that tells windings |
| fibre | no net that tells which way fibres run |
| v3 | WSM v3 makes no labels there |
| paint, look | not the painter of synthetic scrolls, and no synthetic box takes its look from there |
| run | no net is run there |
| judge2 | no box of the second judge |

A scan without a row `-` ("looked at") has been looked at by nobody and is refused for everything.
Barred is learning. Unrolling and reading a whole contest scroll is allowed, and what holds reserved ground is published with **RESERVED** in its name.

## Where a bar lies

The prize reserves the highest third in z of each of the 13 Grand Prize scrolls. `data/reserved.tsv` has the first barred z of every scan: two thirds of its height, or, for another scan of the same scroll, that plane carried over by the measured map between the two (`tools/wind/maps.json`, `maps-measured.json`), at its lowest place and with 100 slices to spare. A scan with no such map is barred whole.

## Asking

    python tools/forbid.py boxes ink LIST          # exit 1 if one box is barred

In Python: `import forbid; B = forbid.both(); why = B.ask("ink", scroll, scan, lo, hi)`, with corners in level 0 voxels; `None` means free. In C: `src/forbid.h` of https://github.com/SuperOptimizer/synth .

Ask for the whole crop, not for its label: a crop whose label ends under the bar may still look over it.

## Changing it

Never by hand. Change `data/reserved.tsv`, `data/judgeboxes.tsv` or the lists in `tools/forbid.py`, run `python tools/forbid.py make`, then `python tools/wind/check.py`, which reads the sources by a way of its own. Both need the synth repository beside max (`SYNTH=its folder`).
