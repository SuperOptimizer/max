"""prep0139.py OUT [N (24)]: places of 0139 for the teachers, as prep.py's: herculaneum-strips' complete letters (their strokes are a net's map over a cutoff inside a box a person chose, which net is not said), only
canvases more than 2.5 mm from every stos scribble, all of w047 (in no Reader's list) and N others spread evenly in height. Positions in the 2.4 um scan by the refined registration."""
import glob, json, os, sys
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
sys.path.insert(0, "tools"); import stos; from stripface import load
O, N = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 24; os.makedirs(O, exist_ok=True); B = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/"; r = stos.Reg("PHerc0139"); M = r.I[:3]; T = cKDTree(np.concatenate([r.native(p)[::4] for _, _, _, g, p in stos.rows("PHerc0139") if not g])); C = []
for d in sorted(glob.glob("dl/strips/c/PHerc0139/*")):
    a, ok, m = load(d); q = a[ok & ndi.zoom(m["ink"][::4, ::4], 1, order=0)]
    if len(q) and T.query(q)[0].min() * 9.362 > 2500: C.append((d, q[:, 0].mean()))
w = [c for c in C if "w047" in c[0]]; o = sorted([c for c in C if "w047" not in c[0]], key=lambda c: c[1]); o = [o[i] for i in np.unique(np.linspace(0, len(o) - 1, N).astype(int))]; print(len(C), "canvases far from stos' scribbles;", len(w), "of w047,", len(o), "others")
for d, _ in w + o:
    a, ok, m = load(d); ink, v = m["ink"], m["vouched"]; H, W = ink.shape; L = np.where(ndi.distance_transform_edt(ink) > 2, 1, np.where(v & (ndi.distance_transform_edt(~ink) > 6), 0, 2)); s = np.zeros((H, W), bool); s[2::4, 2::4] = True; i, j = np.nonzero(s & np.kron(ok, np.ones((4, 4), bool)) & (L != 2))
    np.savez_compressed(f"{O}/{os.path.basename(d)}.npz", P=a.astype(np.float32), px=4., HW=(H, W), native=B + "20250728140407-9.362um-1.2m-113keV-masked.zarr", fine=B + "20260102150214-2.399um-0.2m-78keV-masked.zarr", um=9.362, M=M, lab=np.stack([i, j, L[i, j]], 1).astype(np.int32), grp=np.zeros(len(i), int))
