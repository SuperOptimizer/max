#!/usr/bin/env python3
"""gradcmp.py REF OTHER...: folders of `wind96 grad`, each against the first: place by place the loss, the gradients' cosine and lengths, and the parameters that differ most.
A faster or coarser way to compute the same step passes at a cosine of .999 or more at every place (nwc's docs/internals.md, "Low precision in training: what holds")."""
import sys
import numpy as np

def read(d):
    l = [x.rstrip("\n").split("\t") for x in open(d + "/grad.tsv")]
    return [tuple(map(int, x.split(":"))) for x in l[0][1:]], [(int(a), float(b)) for a, b in l[1:]]

par, places = read(sys.argv[1]); worst_all = 1
for o in sys.argv[2:]:
    p2, q2 = read(o); assert p2 == par, "not the same net"; worst_all = 1
    for (k, a), (_, b) in zip(places, q2):
        g, h = (np.fromfile(f"{d}/grad-{k}.f32", "<f4").astype(float) for d in (sys.argv[1], o))
        gg, hh, gh = g @ g, h @ h, g @ h; cos = gh / np.sqrt(gg * hh); worst_all = min(worst_all, cos); at = 0; bad = []; off = 0
        for i, n, r in par:
            u, v = g[at:at + n], h[at:at + n]; at += n; uu = u @ u
            if uu > 0: c = u @ v / np.sqrt(uu * (v @ v) + 1e-300); off += uu * (c < .99); bad.append((c, i, n, uu / gg))
        bad.sort()
        print(f"{o} place {k}: loss {a:.6f} {b:.6f}, cosine {cos:.7f}, length {np.sqrt(hh / gg):.6f}; tensors under .99 hold {100 * off / gg:.3f} % of the square; worst", "; ".join(f"{i} ({n}) {c:.5f} of {100 * s:.4f} %" for c, i, n, s in bad[:4]))
    print(f"{o}: smallest cosine {worst_all:.7f}", "ok" if worst_all >= .999 else "FAILED")
