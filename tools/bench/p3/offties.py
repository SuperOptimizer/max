"""offties.py SHEET.npz J U.n OUT.npz [R 16] [CUTTINGS AIR.json]: the places where the count gave one turn to two sheets that lie on each other, as votes for units.py (TIES=OUT.npz TIEW=1): patch b lies on the next sheet of patch a, and the count's difference between them should be m, one turn more or less than it is (docs/wsm.md, "The saw"; offties.c). SHEET.npz: a laid sheet after pick.py. J: the slabs' digests, U.n: the count it was laid by.
v3 itself never says so: where two pressed sheets are read as one, its links along either run on, and its links across skip one.
A guard (29 December 2026): no vote where the choice of sheets is not clear, or a sheet seen double would force a turn that is not there. Both lie .7 to 1.4 sheets apart by both planes (the two humps' valley lies at .2 to .4); with CUTTINGS (the scan, rawup.py) and AIR.json (airdown.py's mark) both must lie on papyrus too."""
import ctypes, os, sys, time
AV = sys.argv[:]; import numpy as np, leaves; import joinslabs as J
Z = np.load(AV[1]); n = len(Z["x"]); ks = Z["slabs"].tolist(); at = Z["at"]; node = Z["node"].astype("i8"); c = np.fromfile(AV[3], "i4"); assert len(c) == at[-1]
U = np.ascontiguousarray(Z["U"], "f8"); x, nr, E, sp, s = (np.ascontiguousarray(v, "f4") for v in (Z["x"], Z["n"], Z["E"], leaves.spaces(Z, AV[2]), Z["pick"])); nr = nr / np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-6)
up, dn = 0, 0; w1 = []
for i, k in enumerate(ks):   # which way along a patch's normal does the count grow? v3's own links to the next sheet say it
    if i % max(len(ks) // 6, 1): continue
    m, _, e, S = J.graph(J_ := AV[2], k); t = J.net(e, S); z = np.load(f"{J_}/{k}.geo.npz"); q = len(z["c"]); g = (abs(t) == 1) & (e["a"] < q) & (e["b"] < q); e, t = e[g], t[g]; h = ((z["c"][e["b"]] - z["c"][e["a"]]) * z["v"][e["a"]]).sum(1) * t; up += (e["w"] * (h > 0)).sum(); dn += (e["w"] * (h < 0)).sum(); w1.append(np.quantile(e["w"], .9))
sg = 1 if up > dn else -1; print(f"the count grows {'with' if sg > 0 else 'against'} the normals on {max(up, dn) / (up + dn):.4f} of the weight of v3's links to the next sheet; a clear one weighs {np.median(w1):.0f} (nine in ten less)", flush=True); assert max(up, dn) > .9 * (up + dn)
room = 2 * n; out = np.empty((room, 3), "i4"); p_ = lambda v: v.ctypes.data_as(ctypes.c_void_p); L = ctypes.CDLL(os.path.abspath(os.environ.get("OFFTIES", "bin/offties.so"))); L.offties.restype = ctypes.c_int64
k = L.offties(ctypes.c_int64(n), p_(U), p_(x), p_(nr), p_(E), p_(sp), p_(s), ctypes.c_double(float(AV[5]) if len(AV) > 5 else 16.), int(os.environ.get("NT", os.cpu_count() // 2)), p_(out), ctypes.c_int64(room)); assert 0 <= k <= room; out = np.ascontiguousarray(out[:k])
if len(AV) > 7:
    import json; A = json.load(open(AV[7])); G = np.array([[int(v) for v in f.split("_")] for f in os.listdir(AV[6]) if f.count("_") == 2]).max(0) + 1; gy = np.empty((k, 3), "u1"); L.looked.restype = ctypes.c_int64
    assert L.looked(ctypes.c_int64(k), p_(out), p_(U), p_(x), p_(nr), p_(E), AV[6].encode(), p_(G.astype("i4")), int(os.environ.get("NT", os.cpu_count() // 2)), p_(gy)) == k
    ok = gy[:, :2].min(1) >= A["mark"]; dip = (gy[:, :2].min(1).astype("f4") - gy[:, 2]) / (A["papyrus"] - A["air"]); print(f"on papyrus (over {A['mark']:.0f}) both of {ok.mean():.4f} of the pairs; between them the grey falls by, in parts of papyrus less air: " + " ".join(f"{v:.2f}" for v in np.quantile(dip[ok], (.1, .25, .5, .75, .9))), flush=True)
    if len(AV) > 8: np.savez(AV[8], pairs=out, grey=gy)
    out = out[ok]
a, b, d = node[out[:, 0]], node[out[:, 1]], out[:, 2] * sg; f = a > b; a, b, d = np.where(f, b, a), np.where(f, a, b), np.where(f, -d, d); u, i = np.unique(a * at[-1] + b, return_index=True); a, b, d = a[i], b[i], d[i]; m = (c[b] - c[a] + d).astype("i1"); both = np.isin(b, node[s > .3]) & np.isin(a, node[s > .3])
np.savez(AV[4], a=a.astype("i4"), b=b.astype("i4"), m=m, w=np.float32(np.median(w1))); print(f"{len(a)} pairs a sheet apart under one turn ({both.mean():.3f} of them both drawn, at a step of the count), {len(np.unique(np.r_[a, b]))} patches of {n} have one; the other sheet lies a turn further out in {np.mean(d > 0):.3f}")
