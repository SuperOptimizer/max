"""place3d.py boxes OUT.txt | score NAME=PRED.zarr...: our 3D nets on PHerc1451's five hand-labelled places with blank, by the measure the 2D teachers were scored with (docs/labels.md, "Teachers"): the same painted and blank pixels (labels/out/teach/places),
a net's value at a pixel its mean over 7 voxels along the sheet's normal, and its greatest, round the mesh moved by -6 .. 6; AUC a place. boxes: what infer.exe has to run for it."""
import glob, os, sys
import numpy as np
from scipy import ndimage as ndi
from scipy.stats import rankdata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zr import read
O = os.path.expanduser("~/labels/out/teach/")
def auc(v, y): r = rankdata(v); p = y.sum(); return (r[y].sum() - p * (p + 1) / 2) / (p * (len(y) - p))
def places():
    for f in sorted(glob.glob(O + "places/PHerc1451*-T*.npz")):
        q = np.load(f); P = q["P"].astype(float); st = q["HW"][0] / P.shape[0]; N = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1)); N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-9); lab = q["lab"]; c = [(lab[:, k] + .5) / st - .5 for k in (0, 1)]
        g = lambda A: np.stack([ndi.map_coordinates(A[..., k], c, order=1, mode="nearest") for k in range(3)], 1)
        p, n = g(P), g(N); ok = np.isfinite(p).all(1) & np.isfinite(n).all(1); yield os.path.basename(f)[:-4], p[ok], n[ok], lab[ok, 2] == 1   # (no mesh: no place)
if __name__ == "__main__":
    if sys.argv[1] == "boxes":
        T = 320; B = set()
        for n, p, m, y in places():
            for s in (-14, 14): B |= {tuple(k) for k in np.unique(((p + s * m) // T).astype(int), axis=0)}
        open(sys.argv[2], "w", newline="\n").write("".join(",".join(str(T * v) for v in b) + f",{T},{T},{T}\n" for b in sorted(B))); print(len(B), "boxes of", T); sys.exit()
    Q = list(places())
    for a in sys.argv[2:]:
        name, z = a.split("=", 1); print(name)
        for n, p, m, y in Q:
            lo = np.floor(p.min(0)).astype(int) - 16; hi = np.ceil(p.max(0)).astype(int) + 17; V = np.zeros((len(p), 25), np.float32); L = np.arange(-12, 13); W = p[:, None] + L[None, :, None] * m[:, None]
            for k in np.unique((W.reshape(-1, 3) // 256).astype(int), axis=0):   # by blocks, not the whole place at once
                s = (W // 256 == k).all(-1); a3 = read(z, *(k * 256 - 1), 258, 258, 258).astype(np.float32); V[s] = ndi.map_coordinates(a3, (W[s] - k * 256 + 1).T, order=1)
            r = {s: (auc(V[:, 12 + s - 3:12 + s + 4].mean(1), y), auc(V[:, 12 + s - 3:12 + s + 4].max(1), y)) for s in (-6, -3, 0, 3, 6)}
            print(f"  {n[10:]:24s} mean " + " ".join(f"{s:+d} {v[0]:.2f}" for s, v in r.items()) + "   greatest " + " ".join(f"{s:+d} {v[1]:.2f}" for s, v in r.items()) + f"   empty {np.mean(V.max(1) == 0):.2f}")
