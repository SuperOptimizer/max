"""wsmintile.py FIBRES.npz Z0 [NAME=]TILES...: the net alone, before any sync: pairs of points on one traced fibre that lie in the same tile (wsm tiles' files, side 192, their box starting at level-2 z Z0, y x 0),
60 and 120 voxels apart along it, H and V: the share whose phases differ by over half a turn (a fibre stays on its sheet). The same pairs for every net; paired differences with the error of
resampled tiles. Beside it: `moved`, the share of the pairs' steps that differ from the first net's by over a quarter turn, and the phase's middle step across 6 voxels along its own gradient's strongest axis
(a flattened phase scores well and is worth nothing)."""
import glob, sys, os, numpy as np
from scipy.ndimage import map_coordinates
def main():
    F = np.load(sys.argv[1]); P, O, fam = F["pts"], F["off"], F["fam"]; Z = float(sys.argv[2]); it = [a.rpartition("=")[::2] for a in sys.argv[3:]]; it = [(n.strip("=") or os.path.basename(os.path.dirname(p)), p) for n, p in it]
    fid = np.repeat(np.arange(len(O) - 1), np.diff(O)); Q = P - [Z, 0, 0]; rng = np.random.default_rng(1); T = np.concatenate([np.loadtxt(f, comments=("i", "#"), dtype=float, ndmin=2) for f in sorted(glob.glob(it[0][1] + "/tiles*.tsv"))]).astype(int)
    have = [t for t in T if all(os.path.exists(f"{p}/t{t[0]:07d}.bin") for _, p in it)]; R = {}; st = [[] for _ in it]; mv = {}
    tr = (Q[:, 0].min(), 1); s = np.argsort(Q[:, 0]); qz = Q[s, 0]
    for n, t in enumerate(have):
        o = t[4:7]; a, b = np.searchsorted(qz, [o[0] + 1, o[0] + 190]); j = s[a:b]; j = np.sort(j[((Q[j, 1:] > o[1:] + 1) & (Q[j, 1:] < o[1:] + 190)).all(1)])
        if len(j) < 20: continue
        ph = [np.fromfile(f"{p}/t{t[0]:07d}.bin", "<i2", 96 ** 3).reshape(96, 96, 96).astype(np.float32) / 2048 for _, p in it]; c = ((Q[j] - o) / 2 - .25).T
        v = [map_coordinates(x, c, order=1, mode="nearest") for x in ph]
        for i, x in enumerate(ph): st[i].append(np.median(np.max([np.abs(x[3:, :-3, :-3] - x[:-3, :-3, :-3]), np.abs(x[:-3, 3:, :-3] - x[:-3, :-3, :-3]), np.abs(x[:-3, :-3, 3:] - x[:-3, :-3, :-3])], 0)))
        for L in (10, 20):   # points 6 voxels apart
            k = np.searchsorted(j, j + L); ok = k < len(j); a = np.nonzero(ok)[0]; a = a[(j[k[a]] == j[a] + L)]; a = a[fid[j[a]] == fid[j[k[a]]]]
            for f in "HV":
                e = a[fam[fid[j[a]]] == f]
                if len(e): d = np.array([x[k[e]] - x[e] for x in v]); R.setdefault((f, L), []).append(np.r_[len(e), (np.abs(d) > .5).sum(1)]); mv.setdefault((f, L), []).append([(np.abs(np.abs(x) - np.abs(d[0])) > .25).sum() for x in d])
    print(f"{len(have)} tiles")
    for (f, L), r in sorted(R.items()):
        r = np.array(r, float); m = np.array(mv[f, L]).sum(0) / r[:, 0].sum(); B = rng.integers(0, len(r), (400, len(r))); w = r[B].sum(1); q = w[:, 1:] / w[:, :1]; a = r[:, 1:].sum(0) / r[:, 0].sum()
        print(f"family {f} {6 * L:4d} voxels, {int(r[:, 0].sum())} pairs: " + "; ".join(f"{n} {a[i]:.4f}" + (f" ({a[i] - a[0]:+.4f} +- {(q[:, i] - q[:, 0]).std():.4f}, moved {m[i]:.3f})" if i else "") for i, (n, _) in enumerate(it)))
    print("step: " + "; ".join(f"{n} {np.median(x):.4f}" for (n, _), x in zip(it, st)))
main()
