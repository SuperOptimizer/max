"""prep.py OUT (in the labels tree): the places of the teachers' comparison, one npz each: P [h, w, 3] mesh nodes zyx in the native scan's voxels (nan: none), px (native pixels a node), HW the map's
size, native and fine scan (raw zarrs in the open bucket), um, M the 3 x 4 matrix native -> fine (x y z order), lab [n, 3] row, column, label (1 ink, 0 blank, 2 other: neither) and grp [n] the place's part an
error is counted over. 1451: the strips' hand drawn strokes; blank is what lies in a complete letter's box and further than 6 px from paint. 0841: the organisers' points on three segments."""
import glob, gzip, json, os, re, sys, urllib.request
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from teachcmp import mesh, carry, place, points, lp
from stripface import load
import tifffile
O = sys.argv[1]; os.makedirs(O, exist_ok=True); B = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
def inv(m): return np.linalg.inv(np.vstack([np.asarray(m)[:3], [0, 0, 0, 1]]))[:3]
f = "dl/strips/1451transform.json"
if not os.path.exists(f): open(f, "wb").write(urllib.request.urlopen("https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHerc1451/transforms/20260319101107_to_20250521151225/transform.json").read())
M = inv(json.load(open(f))["transformation_matrix"]); BX = json.load(open("dl/strips/x/PHerc1451_full_height/boxes.json", encoding="utf8"))["boxes"]
for d in sorted(glob.glob("dl/strips/c/PHerc1451/*")):
    a, ok, m = load(d); r = json.load(open(d + "/record.json", encoding="utf8")); y0, x0 = (4 * k for k in r["strip"]); ink = m["ink"]; H, W = ink.shape; far = ndi.distance_transform_edt(~ink) > 6; core = ndi.distance_transform_edt(ink) > 2; g = np.zeros((H, W), np.int16); box = np.zeros((H, W), bool)
    for k, b in enumerate(BX):
        s = np.s_[max(b["strip_box"][1] - y0, 0):max(b["strip_box"][3] - y0, 0), max(b["strip_box"][0] - x0, 0):max(b["strip_box"][2] - x0, 0)]; g[s] = k + 1; box[s] = True
    s4 = np.zeros((H, W), bool); s4[2::4, 2::4] = True; L = np.where(core, 1, np.where(box & m["vouched"] & far, 0, 2)); up = np.kron(ok, np.ones((4, 4), bool)); i, j = np.nonzero(s4 & up & (L != 2))
    np.savez_compressed(f"{O}/{os.path.basename(d)}.npz", P=a.astype(np.float32), px=4., HW=(H, W), native=B + "PHerc1451/volumes/20250521151225-8.640um-1.2m-116keV-masked.zarr", fine=B + "PHerc1451/volumes/20260319101107-2.399um-0.2m-78keV-masked.zarr", um=8.64, M=M, lab=np.stack([i, j, L[i, j]], 1).astype(np.int32), grp=g[i, j]); print(os.path.basename(d), H, W, "ink", (L[i, j] == 1).sum(), "blank", (L[i, j] == 0).sum())
J = json.load(gzip.open("dl/s3/metadata.json.gz"))["samples"]["PHerc0841"]["volumes"]; M = inv(next(t for t in J["20260319124803"]["properties"]["transforms"])["transformation_matrix"])
def vol(s, v): return B + re.search(r"<Prefix>([^<]*%s-[^<]*masked\.zarr)/<" % v, urllib.request.urlopen(f"{B}?list-type=2&prefix={s}/volumes/&delimiter=/").read().decode())[1]
for g in ("20260220213127", "20260220214732", "20260221022814"):
    D = glob.glob(f"dl/teach/maps/PHerc0841/segments/{g}*")[0]; a = carry(mesh(glob.glob(D + "/mesh/*-on-*.tifxyz")[0]), "PHerc0841", "20260319124803", "20250821151531"); m = tifffile.imread(lp(glob.glob(D + "/ink-detection/*reader-v3*.tif")[0])); P, y = points(glob.glob(f"dl/herculabels/3d/*/PHerc0841/organisers_fine_*/{g}*.parquet")); ij, dd, ok = place(a, P)
    px = np.array(m.shape) / np.array(a.shape[:2]); q = np.round(ij[ok] * px).astype(int); q = np.minimum(q, np.array(m.shape) - 1); L = np.zeros(m.shape, bool); L[tuple(q.T)] = True; n, _ = ndi.label(ndi.binary_dilation(L[::8, ::8], iterations=25)); grp = n[q[:, 0] // 8, q[:, 1] // 8]
    np.savez_compressed(f"{O}/PHerc0841-{g}.npz", P=a, px=px.mean(), HW=m.shape, native=vol("PHerc0841", "20250821151531"), fine=vol("PHerc0841", "20260319124803"), um=9.366, M=M, lab=np.column_stack([q, y[ok]]).astype(np.int32), grp=grp); print(g, m.shape, "ink", y[ok].sum(), "blank", (~y[ok]).sum(), "groups", grp.max())
