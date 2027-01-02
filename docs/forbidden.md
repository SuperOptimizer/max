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

    sh build.sh forbid; out/forbid ink LIST                                  # a box a line, SCROLL SCAN z y x z y x; exit 1 if one is barred
    out/forbid ink PHerc0358 20250821151737 9000 0 0 9300 300 300            # free, or why not

In C: `#include "tools/forbid.h"`, `fb_open("ink", "data")` once, then `fb_ask("ink", scroll, scan, lo, hi, reach)`, with corners in level 0 voxels; null means free.

Ask for the whole crop, not for its label: a crop whose label ends under the bar may still look over it.

## Changing it

The two tables are the list itself: a row is put in by hand, with the same place on every other scan of the scroll, carried there by the measured map between the two (`tools/wind/maps.json`, `maps-measured.json`); a scan to which no map is known is barred whole. The last line, `# end N`, counts the rows: a table whose count is wrong opens nothing. Then `sh tests/forbid.sh`: it checks that every bar of `data/reserved.tsv` and every box of `data/judgeboxes.tsv` and `data/judge2.tsv` is closed by the table. (Until 2 January 2027 a Python program made the tables; it lies under the tag `last-with-python`.)
