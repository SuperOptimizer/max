# Fibres

*The Python programs named on this page, and the shell scripts around them, lie under the tag [`last-with-python`](https://github.com/SuperOptimizer/max/tree/last-with-python).*

Papyrus is two layers of plant fibres, across and along the roll. They run on where a sheet runs on, so they can tell whether an unrolled strip has stepped onto another sheet.

## The net

`src/fibre.c` runs Qualzz20's [AFV V2](https://huggingface.co/Qualzz20/afv_fiber_9um_v2) (Apache-2.0) on nwc; `fibre ref` sets it against PyTorch's answers. `tools/bench/fib` traces lines through its maps and joins them. We use it **only as a judge**: the net it was made from was taught on ground above the prize's bars, and the published lines are CC BY-NC.

## Judging an unroll

`tools/bench/fib/slip.py` follows traced fibres over a strip and counts the steps at which the strip leaves the fibre's sheet. The shares of wrong steps in [unroll.md](unroll.md) come from there. The judge is no better than its lines, and some of what it calls wrong is its own fault.

## Carrying the turn number across a gap

Three and more fibres that run side by side over a gap and agree could say which turn goes on beyond it.

- Over gaps cut into known ground they are right in .960 (PHerc0358, 277 gaps) and .979 (PHerc1447, 534).
- Over **real** gaps they have a word at .29 of them, and there they are right in .93. We had asked for .95 before looking.
- So no fibre takes part in the count. Most silent gaps hold papyrus the net does not follow: a better net would help, a better tracer would not.

## Fibres on the flat strip

Qualzz's atlas-fiber-2D finds fibres on a flattened sheet. `tools/bench/fib/flat*.py` run it over our strips, front and back, join its lines over breaks, judge those joins, and list places where many fibres shift at once: there the strip has slipped.

## Pulling a strip back into its sheet

`src/mend.c` and `tools/onface.py`: at each place the scan's edges along the normal are looked for, and the surface is moved to its own sheet's written face, smoothly along the sheet.
