"""openj.py J K ..: the digests of slabs K .. as an open band: the links over the cut behind the centre line, the only ones that carry the sense of winding, are taken out (J/K.g), and so are the places that two slabs share and put on different sides of it (J/K.npz, oc 0). What is solved and laid from them holds for either sense: every sheet ends at the cut. w/sense is then only the order in which laysheet.py lays the turns side by side. J/K.open says it is done. ready.py calls it when w/open is there, before the signs
   openj.py check J K ..: stops with an error if a digest there still holds such a link (what is solved is looked at, not what was meant to be: on 30 December 2026 digests laid down a second time took the place of the open ones)"""
import sys, os, numpy as np
sys.path.insert(0, "max/tools/bench/p3"); AV, sys.argv = sys.argv, sys.argv[:1]
import joinslabs as J
chk = AV[1] == "check"; D = AV[2 if chk else 1]; ks = sorted(map(int, AV[3 if chk else 2:])); side = lambda k, s: np.where((s >= 1024) & (s < 3072), np.where(s >= 2048, 1, -1), 0)
S = {}
for k in ks:
    f = open(f"{D}/{k}.g", "rb"); n, m = map(int, f.readline().split()[1:]); c = np.fromfile(f, "i4", n); E = np.fromfile(f, [("a", "i4"), ("b", "i4"), ("k", "i4"), ("w", "f4")], m); f.close(); S[k] = J.places(D, k, np.fromfile(f"{D}/{k}.s", "i4"))[:n]
    if chk: o = int((J.over(E, S[k]) != 0).sum()); assert o == 0, f"slab {k}: {o} links lie over the cut: not an open band"; continue
    if os.path.exists(f"{D}/{k}.open"): continue
    o = J.over(E, S[k]) != 0
    with open(f"{D}/{k}.g.part", "wb") as h: h.write(b"uwv1 %d %d\n" % (n, int((~o).sum()))); h.write(c.tobytes()); h.write(E[~o].tobytes())
    os.replace(f"{D}/{k}.g.part", f"{D}/{k}.g"); print(f"slab {k}: {o.sum()} of {m} links lie over the cut and are out, {E['w'][o].sum() / E['w'].sum():.4f} of the weight", flush=True)
if chk: print("OPEN BAND SOUND: no link over the cut in slabs", *ks); sys.exit()
for k in ks:
    if not os.path.exists(f"{D}/{k}.open") and k + 1 in S:
        z = dict(np.load(f"{D}/{k}.npz")); x = side(k, S[k])[z["oa"]] * side(k + 1, S[k + 1])[z["ob"]] < 0; print(f"slabs {k} and {k + 1}: {(x & (z['oc'] >= 8)).sum()} of {(z['oc'] >= 8).sum()} shared places on different sides"); z["oc"] = np.where(x, 0, z["oc"]).astype(z["oc"].dtype); np.savez(f"{D}/{k}.part.npz", **z); os.replace(f"{D}/{k}.part.npz", f"{D}/{k}.npz")
    open(f"{D}/{k}.open", "w").close()
