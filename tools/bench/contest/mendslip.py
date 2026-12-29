"""mendslip.py J KLO KHI U.n FLAT.tsv OUT.n: a count that slips along a flat plane (flatslip.py's list), counted again near the plane with every patch free (docs/wsm.md, "the mend of the slips").
A turn that is lost has to be lost somewhere; units.py glues bits of sheet inside cubes, so the tear lies in a cube's face, through sound papyrus. Here all patches within H voxels (384) of a slipping tile, and SIDE (256) to its sides, are loose, each a unit of its own; everything else keeps its number. The least sum of the same links, weighed as in units.py, then lays the tear where the links are weakest: over crushed ground or a crack, if there is any within reach.
The sum missed can only fall, for the count as it was is one of those looked at. What is far from the slips does not change: no other place of a strip has to be judged again.
Env as units.py (AGREEW, ALONGW, SHAREW, UW); HOLD=1: ends at once with what it would look at"""
import sys, os, numpy as np
AV = sys.argv; sys.argv = AV[:1]; sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), p) for p in (".", "../p3")]
import units as U, joinslabs as J
D, lo, hi, FN, FLAT, OUT = AV[1], int(AV[2]), int(AV[3]), AV[4], AV[5], AV[6]; H, SIDE = int(os.environ.get("H", 384)), int(os.environ.get("SIDE", 256)); say = J.say
def region():   # boxes in voxels, z y x
    L = [l.rstrip("\n").split("\t") for l in open(FLAT)]; h = L[0].index("z0"); r = []
    for l in L[1:]:
        d = "zyx".index(l[0]); b = [int(v) for v in l[h:h + 6]]; b[2 * d], b[2 * d + 1] = int(l[1]) - H, int(l[1]) + H
        for v in range(3):
            if v != d: b[2 * v] -= SIDE; b[2 * v + 1] += SIDE
        r.append(b)
    return np.array(r)
if __name__ == "__main__":
    ks = list(range(lo, hi + 1)); C = np.fromfile(FN, "i4"); B = region(); N = [int(open(f"{D}/{k}.g", "rb").readline().split()[1]) for k in ks]; at = np.r_[0, np.cumsum(N)]; assert at[-1] == len(C), (at[-1], len(C)); V, unit, nu = [], [], 1; tot = 0.
    for i, k in enumerate(ks):
        n, _, e, s = J.graph(D, k); g = np.load(f"{D}/{k}.geo.npz"); q = g["c"] * 2.; ins = np.zeros(n, bool)
        for b in B: ins[:len(q)] |= ((q >= b[::2]) & (q < b[1::2])).all(1)
        ins[:len(q)] &= g["faces"] > 0; u = np.zeros(n, "i8"); u[ins] = np.arange(nu, nu + ins.sum()); nu += int(ins.sum()); unit.append(u)
        if not ins.any(): continue
        S = U.solutions(D, k, n); r = S[0]; a, b = e["a"], e["b"]; w = e["w"].astype("f8"); y = r[b] - r[a] == e["k"]
        for v in S[1:]: x = v - r; y &= x[a] == x[b]
        w[y] *= U.AGREEW; w[y & U.along(D, k, e)] *= U.ALONGW; c = C[at[i]:at[i + 1]]; tot += (w * abs(c[b] - c[a] - e["k"])).sum(); f = u[a] != u[b]; V.append((u[a][f], u[b][f], (e["k"] - (c[b] - c[a]))[f].astype("i4"), w[f])); say(f"slab {k}: {ins.sum()} of {n} patches loose")
    for i, k in enumerate(ks[:-1]):
        z = np.load(f"{D}/{k}.npz"); f = z["oc"] >= 8; a, b, d, c = (z[v][f] for v in ("oa", "ob", "ok", "oc")); f = unit[i][a] != unit[i + 1][b]
        if f.any(): V.append((unit[i][a][f], unit[i + 1][b][f], (d + C[at[i]:at[i + 1]][a] - C[at[i + 1]:at[i + 2]][b])[f].astype("i4"), c[f].astype("f8") * U.SHAREW))
    if nu == 1: say("nothing to mend"); C.tofile(OUT); raise SystemExit
    V = U.merge(*map(np.concatenate, zip(*V))); o = np.zeros(nu, "i8"); c0 = U.cost(o, V); say(f"{nu - 1} loose patches, {len(V[0])} bonds of weight {V[3].sum():.0f}; missed as it is {c0:.0f}")
    if os.environ.get("HOLD"): raise SystemExit
    U.TMP = os.path.dirname(OUT) or "."; o = U.solve(V, nu, o); o -= o[0]; c1 = U.cost(o, V); say(f"missed now {c1:.0f}: {1 - c1 / max(c0, 1):.3f} less; {np.mean(o[1:] != 0):.3f} of the loose patches have another number"); X = C + np.concatenate([o[u] for u in unit]); X.astype("i4").tofile(OUT)
