"""jointsolve.py make J U.n OUT K K .. | read J U.n V.n K K ..: the joined slabs' own least-cost solve over single patches, from the units' numbers on (docs/wsm.md, "Is the solve at its best?")
make: OUT.g: all patches and links of slabs K .. (joinslabs.py's joined), U.n as the start; OUT.s: their places round the centre line. Then: uwk solve OUT.g OUT.n --slot OUT.s --sect 128,32,8 --all 0
read: what the links cost under U.n and V.n, by kind and slab, and what share of the patches moved against the rest"""
import sys, os, numpy as np
AV = sys.argv; W, JD, UF, O = AV[1:5]; ks = sorted(int(k) for k in AV[5:]); sys.argv = ["joinslabs.py", ""]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import joinslabs as J
E, S, at, _ = J.joined(JD, ks); at = np.asarray(at); n = int(at[-1]); U = np.fromfile(UF, "i4"); assert len(U) == n
if W == "make":
    x = np.zeros(len(E), J.LK); a, b = E["a"], E["b"]; x["a"], x["b"], x["k"], x["w"] = a, b, E["k"], E["w"]; x = x[(a != b) & (E["w"] > 0)]
    with open(O + ".g", "wb") as f: f.write(b"uwv1 %d %d\n" % (n, len(x))); U.tofile(f); x.tofile(f)
    np.clip(S, 0, 4095).astype("i4").tofile(O + ".s"); print(f"{n} patches, {len(x)} links, slabs {ks}")
else:
    V = np.fromfile(O, "i4"); a, b, s, w = E["a"], E["b"], E["k"], E["w"].astype("f8"); sa, sb = np.searchsorted(at, a, side="right") - 1, np.searchsorted(at, b, side="right") - 1; r = [w * abs(c[b] - c[a] - s) for c in (U, V)]; f = lambda g: f"{r[0][g].sum():.0f} -> {r[1][g].sum():.0f} ({r[1][g].sum() / max(r[0][g].sum(), 1) - 1:+.3f})"; print("cost in all", f(slice(None)))
    for nm, g in (("along a sheet", (sa == sb) & (s == 0)), ("across", (sa == sb) & (s != 0)), ("between slabs", sa != sb)): print(" ", nm, f(g))
    d = V - U; v, c = np.unique(d, return_counts=True); o = c.argsort()[::-1][:6]; print("moved by", {int(v[q]): round(c[q] / n, 4) for q in o})
