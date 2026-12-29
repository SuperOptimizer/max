"""wholeout.py OUT DIR VOLUME [CM 50] [NP]: the complete unwrap (surfmap.py's map OUT, bridged and scanned) for others: DIR/strip-NNN (each CM along, the outer end first, 1 cm shared with the next): x.tif y.tif z.tif (tifxyz: voxels of the scan's finest level, -1: nothing), grade.png (3 trusted, 2 most likely, 1 bridged, 0 nothing), ct.jpg (the scan on the surface, as striprows.py turns it: the outer end left, seen from the core, z growing downwards), meta.json; with OUT.hold.u8 (contest/never.py: ground nobody may train on) never-train.png in the strips that have some (255 there) and its cm2 in each meta.json and in strips.tsv; with OUT.air.u8 (contest/airdown.py) nothing-there.png in the same way, its cm2 in meta.json; DIR/strips.tsv: start and length, cm2 by grade. Rows and columns .075 mm apart. VOX, UM in the environment: finest voxels a cell (8; 2 for a scan whose finest level the tiles were read on) and the size in um of the voxels read (9.362)"""
import sys, os, json, numpy as np
from PIL import Image; Image.MAX_IMAGE_PIXELS = None
from multiprocessing import Pool
O, D, VOL = sys.argv[1:4]; CM = float(sys.argv[4]) if len(sys.argv) > 4 else 50.; h, w, u0, v0, Q = [f(v) for f, v in zip((int, int, float, float, float), open(O + ".txt").read().split())]; VOX, UM = float(os.environ.get("VOX", 8)), float(os.environ.get("UM", 9.362)); px = Q * 2 * UM * 1e-4; n = int(CM / px); ov = int(1 / px)
def one(i):
    a, b = i * n, min((i + 1) * n + ov, w); s = slice(w - b, w - a); g = np.array(np.memmap(O + ".g.u8", "u1", "r", shape=(h, w))[:, s])[:, ::-1]; X = np.array(np.memmap(O + ".xyz.f4", "f4", "r", shape=(h, w, 3))[:, s])[:, ::-1]; I = np.array(np.memmap(O + ".ct.u8", "u1", "r", shape=(h, w))[:, s])[:, ::-1]; nm = f"strip-{i:03d}"; d = f"{D}/{nm}"; os.makedirs(d, exist_ok=True); ok = np.isfinite(X[..., 0]) & (g > 0); P = np.where(ok[..., None], np.rint((X * VOX - .5) * 8) / 8, -1).astype("f4"); k = P[ok]
    for j, c in enumerate("zyx"): Image.fromarray(P[..., j]).save(f"{d}/{c}.tif")
    Image.fromarray(np.where(ok, g, 0).astype("u1")).save(f"{d}/grade.png", optimize=True); Image.fromarray(I).save(f"{d}/ct.jpg", quality=90); q = [float((g[:, :min(n, g.shape[1])] == v).sum() * px * px) for v in (3, 2, 1)]; bb = [k.min(0)[::-1].tolist(), k.max(0)[::-1].tolist()] if len(k) else [[0] * 3] * 2
    U = {}
    if os.path.exists(O + ".hold.u8"):
        e = np.array(np.memmap(O + ".hold.u8", "u1", "r", shape=(h, w))[:, s])[:, ::-1] > 0; q.append(float((e[:, :min(n, g.shape[1])] & (g[:, :min(n, g.shape[1])] >= 2)).sum() * px * px)); U = {"never_train_cm2": round(q[3], 2)}
        if e.any(): Image.fromarray(np.where(e, 255, 0).astype("u1")).save(f"{d}/never-train.png", optimize=True)
    if os.path.exists(O + ".air.u8"):   # contest/airdown.py: the scan shows nothing there
        e = np.array(np.memmap(O + ".air.u8", "u1", "r", shape=(h, w))[:, s])[:, ::-1] > 0; U["nothing_there_cm2"] = round(float(e[:, :min(n, g.shape[1])].sum() * px * px), 2)
        if e.any(): Image.fromarray(np.where(e, 255, 0).astype("u1")).save(f"{d}/nothing-there.png", optimize=True)
    json.dump({"format": "tifxyz", "type": "seg", "uuid": nm, "name": nm, "scale": [1 / (Q * VOX)] * 2, "bbox": bb, "area_cm2": round(sum(q[:2]), 2), "area_bridged_cm2": round(q[2], 2), "strip_start_cm": round(a * px, 2), "volume": VOL, **U}, open(f"{d}/meta.json", "w")); return nm, round(a * px, 2), round((b - a) * px, 2), *[round(v, 1) for v in q]
if __name__ == "__main__":
    os.makedirs(D, exist_ok=True)
    with Pool(int(sys.argv[5]) if len(sys.argv) > 5 else 8) as p: R = p.map(one, range(-(-w // n)), 1)
    open(D + "/strips.tsv", "w").write("name\tstart_cm\tlength_cm\ttrusted_cm2\tlikely_cm2\tbridged_cm2" + ("\tnever_train_cm2" if len(R[0]) > 6 else "") + "\n" + "".join("\t".join(map(str, r)) + "\n" for r in R)); t = np.array([r[3:] for r in R]).sum(0); print(len(R), "strips; cm2 trusted, likely, bridged:", t.round(0).tolist())
