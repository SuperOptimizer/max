"""fragvotes.py MAPS ORDERS.tsv OUT [--how rows|any (rows)] [--jobs N (12)]: whole sheets' maps (fragrun.py) to votes, in each sheet's own reading order: OUT/SHEET.npz with vote and voter alike, u8: 255 ink, 1 blank, 0 unknown (soft3d.py --votes puts them into the scan).
Ink: two nets or more over their cutoffs (V3 and V4 .64, Studio .85). Blank: all three low (.28, .28, .21). Then dense.py's filter (within a Gaussian of 2.1 mm ink at most .42 of what is known; no more than a tenth of a patch wider than 1.3 mm; a sheet that loses over half its ink to it loses all) and
specks.py's (no piece under .67 mm2); blank within 1 mm of what went is unknown. --how rows: only sheets whose own rows of writing decided the order (orders.py), the others give nothing, neither ink nor blank. The other order goes through the same: a sheet where the reading order does not keep at least 1.5 times as much ink gives no
labels. Prints cm2 per sheet, both orders; OUT.tsv."""
import os, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy import ndimage as ndi
a = sys.argv[1:]; opt = lambda k, d: a[a.index(k) + 1] if k in a else d
M, F, O = a[:3]; HOW = opt("--how", "rows"); UM = 9.362; A = (UM * 1e-4) ** 2; E8 = np.ones((3, 3))
def votes(q, s):
    v3, v4, st = ((q[n + s].astype(np.float32) - 1) / 254 for n in ("v3", "v4", "st")); ok = (q["st"] > 0) & (q["v3"] > 0) & (q["v4"] > 0); H, W = (v // 4 * 4 for v in ok.shape); z = np.s_[:H, :W]
    ink = (ok & ((v3 > .64).astype(np.uint8) + (v4 > .64) + (st > .85) >= 2))[z]; b = (ok & (v3 < .28) & (v4 < .28) & (st < .21))[z]; full = ink.sum(); m = lambda x: x.reshape(H // 4, 4, W // 4, 4).mean((1, 3)).astype(np.float32); u = 4 * UM / 1000
    L, k = ndi.label(ink, E8); keep = np.zeros_like(ink)
    if k:
        G = lambda x: ndi.gaussian_filter(m(x), 2.1 / u, mode="constant"); up = lambda x: np.kron(x, np.ones((4, 4), np.float32)); x, y = G(ink), G(b); w = ndi.maximum_filter(2 * u * ndi.distance_transform_edt(m(ink) > .5), int(2 / u) | 1); i = np.arange(1, k + 1)
        g = (ndi.mean(up(x / np.maximum(x + y, 1e-6)), L, i) <= .42) & (ndi.mean(up((w > 1.3).astype(np.float32)), L, i) <= .1); d = np.concatenate([[False], g])[L]
        if 2 * d.sum() >= full: L, k = ndi.label(d, E8); n = np.bincount(L.ravel(), minlength=k + 1) * (UM / 1000) ** 2 >= .67; n[0] = False; keep = n[L]
    bad = ink & ~keep; b &= ~(ndi.distance_transform_edt(~bad) < 1000 / UM) if bad.any() else True; return ok, z, keep, b, full * A
def one(r):
    k, o, how, rf, rr = r[0], r[1], r[2], float(r[5]), float(r[6]); q = np.load(f"{M}/{k}.npz"); s = "r" if o == "rev" else ""; ok, z, ink, bl, full = votes(q, s); _, _, i2, _, f2 = votes(q, "" if s else "r"); back = rf if o == "rev" else rr
    use = (HOW == "any" or how == "rows") and ink.sum() > 1.5 * i2.sum(); v = np.zeros(ok.shape, np.uint8); v[z] = np.where(ink, 255, np.where(bl, 1, 0)); 
    if use and ink.any(): np.savez_compressed(f"{O}/{k}.npz", vote=v, voter=v)
    return k, o, how, ok.sum() * A, full, ink.sum() * A, bl.sum() * A, f2, i2.sum() * A, back, "taken" if use and ink.any() else "no"
if __name__ == "__main__":
    os.makedirs(O, exist_ok=True); R = [l.split("\t") for l in open(F).read().split("\n")[1:] if l]; R = [r for r in R if r[1] in ("rev", "fwd")]
    with ProcessPoolExecutor(int(opt("--jobs", "12"))) as e: T = list(e.map(one, R))
    open(O + ".tsv", "w", newline="\n").write("sheet\torder\thow\tread_cm2\tink_voted\tink\tblank\tother_voted\tother_ink\tother_rows\ttaken\n" + "".join("\t".join(str(round(float(v), 4)) if not isinstance(v, str) else v for v in t) + "\n" for t in T))
    for t in T: print(t[0], t[1], t[2], "%.1f cm2: ink voted %.3f, kept %.3f, blank %.2f | other order: %.3f, %.3f, rows %.2f |" % tuple(map(float, t[3:10])), t[10])
    K = [t for t in T if t[10] == "taken"]; print("taken %d of %d sheets, %.0f of %.0f cm2: ink %.2f, blank %.2f cm2" % (len(K), len(T), sum(t[3] for t in K), sum(t[3] for t in T), sum(t[5] for t in K), sum(t[6] for t in K)))
