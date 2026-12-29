"""unhop.py J NEW [fit] [BY .1] K ..: the digests of J again as NEW, with v3's links that jump from sheet to sheet weighed down. A link that says "one sheet" between two patches whose planes lie over half the sheets' own distance apart (K.spc.npy) holds two sheets under one number; such links get BY of their weight.
Everything else is a hard link to J's file. The solves (K.n, K.mid.npz, K.num.npz) are not taken over: lay.sh NEW makes them. Prints how much of the weight it found. A trial (docs/wsm.md, "v3's quirks")"""
import sys, os, numpy as np
sys.path.insert(0, "max/tools/bench/p3"); AV, sys.argv = sys.argv, sys.argv[:1]
import joinslabs as J
def far(D, k, fit=False):   # links of slab k that jump; all links along a sheet. fit: every link that does not fit its own length, as well links to the next sheet under .6 or over 1.5 of the sheets' distance, and links along a sheet from .3 on
    n, c, E, S = J.graph(D, k); a, b = E["a"], E["b"]; al = J.net(E, S) == 0
    z = np.load(f"{D}/{k}.geo.npz"); s = np.load(f"{D}/{k}.spc.npy") / 8.; m = len(z["c"]); C = np.zeros((n, 3), "f8"); C[:m] = z["c"]; V = np.zeros((n, 3), "f8"); V[:m] = z["v"]; V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9); p = np.zeros(n); p[:len(s)] = s
    i = np.flatnonzero((al | fit) & (p[a] > 0) & (p[b] > 0) & (abs(C[a]).sum(1) > 0) & (abs(C[b]).sum(1) > 0)); q = C[b[i]] - C[a[i]]
    o = np.minimum(abs((q * V[a[i]]).sum(1)), abs((q * V[b[i]]).sum(1))) / np.minimum(p[a[i]], p[b[i]]); return n, c, E, i[np.where(al[i], o > .3, (o < .6) | (o > 1.5)) if fit else o > .5], al
if __name__ == "__main__":
    D, O = AV[1:3]; R = AV[3:]; fit = R[0] == "fit"; R = R[fit:]; BY = float(R.pop(0)) if "." in R[0] else .1
    os.makedirs(O, exist_ok=True)
    for k in map(int, R):
        n, c, E, j, al = far(D, k, fit); w = E["w"].astype("f8"); say = f"slab {k}: {w[j][al[j]].sum() / w[al].sum():.4f} of the weight along a sheet, {w[j][~al[j]].sum() / w[~al].sum():.4f} of that to the next, {len(j)} links"; E = E.copy(); E["w"][j] = np.maximum(E["w"][j] * BY, 1 if E["w"].dtype.kind in "iu" else 0)
        with open(f"{O}/{k}.part", "wb") as f: f.write(b"uwv1 %d %d\n" % (n, len(E))); f.write(c.tobytes()); f.write(E.tobytes())
        os.replace(f"{O}/{k}.part", f"{O}/{k}.g")
        for e in ("s", "geo.npz", "spc.npy", "npz", "rel.npy", "fib.npy"): os.path.exists(f"{D}/{k}.{e}") and not os.path.exists(f"{O}/{k}.{e}") and os.link(f"{D}/{k}.{e}", f"{O}/{k}.{e}")
        print(say, flush=True)
