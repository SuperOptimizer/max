"""beside.py SETDIR LABELS.zarr UM OUT.zarr [--jobs N (8)] [--blank .25] [--veto .30] [--in 6] [--out 7]: "blank by its place" (2) also where the scan shows no clear face. soft3d.py teaches nothing on such ground, neither on a sheet nor beside it: about half
of all ground, and half of the false ink lies there (docs/ink-train.md, "Where our nets and the teachers part"). For ink the face's place matters, for sure blank it does not: where the teachers' mean over .05 mm is under --blank, all from --in voxels inside the
sheet to --out in front of its written side becomes 2, as far as LABELS knows nothing there (0). Never where a sheet, this or another, passes at the same distance whose teachers say --veto or more within .05 mm, or lie between the two. SETDIR: soft3d.py's sheets/, maps/ (m) and
order.tsv. No scan is read. OUT: a copy; chunks that stay as they were are links to LABELS' own"""
import glob, json, os, shutil, subprocess, sys, threading, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from numcodecs import Zstd
from scipy import ndimage as ndi
H_ = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H_ + "/..", H_ + "/../teach"]
from sheetrender import mesh, UMP
from stripseg import normals
from labels3d import EXE
a = sys.argv[1:]; opt = lambda k, d: float(a[a.index(k) + 1]) if k in a else d
S, L, UM, O = a[0], a[1], float(a[2]), a[3]; J = int(opt("--jobs", 8)); LO, HI, IN, OUT = opt("--blank", .25), opt("--veto", .30), opt("--in", 6), opt("--out", 7); T = O[:-5] + ".parts"; B = 128; M = json.load(open(L + "/.zarray")); SH = M["shape"]; Z = Zstd(1)
OD = dict(l.split("\t")[:2] for l in open(S + "/order.tsv").read().split("\n")[1:] if l)
lat = lambda g, y, x: ndi.map_coordinates(g, [y, x], order=1, mode="nearest")
def one(k):
    t0 = time.time(); m = np.load(f"{S}/maps/{k}.npz")["m"]; g = mesh(f"{S}/sheets/{k}").astype(np.float64); px = UM / UMP / json.load(open(f"{S}/sheets/{k}/meta.json"))["scale"][0]; h, w = m.shape[0] // 4, m.shape[1] // 4; m = m[:h * 4, :w * 4]
    ok = m > 0; n = ndi.uniform_filter(ok.astype(np.float32), 5); p = ndi.uniform_filter(np.where(ok, (m - 1.) / 254, 0).astype(np.float32), 5) / np.maximum(n, 1e-6)
    no = ndi.maximum_filter(ok & (p >= HI), 5) | (ok & (p >= LO))   # (ink, or not sure: no blank there from any sheet)
    y, x = np.meshgrid((np.arange(h) * 4 + 1.5) / px, (np.arange(w) * 4 + 1.5) / px, indexing="ij"); f = np.isfinite(g[..., 0]); g = np.nan_to_num(g); good = lat(f.astype(np.float32), y, x) > .999; c = np.stack([lat(g[..., i], y, x) for i in range(3)], -1); c[~good] = np.nan
    n = np.nan_to_num(normals(c)) * (-1 if OD[k] == "rev" else 1); cc = np.nan_to_num(c); wt = good.astype(np.float32); D = 128; N0 = max(1, int(np.ceil(UMP / UM * 2 - .35))); P = {}
    e = subprocess.Popen([os.environ.get("SPLAT", EXE), *map(str, SH), "999999", str(IN + .5), str(OUT + .5), str(IN), str(OUT), "tiles", "1"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    def rd():
        while b := e.stdout.read(12): v = np.frombuffer(e.stdout.read(B ** 3), np.uint8); P[tuple(int(u) for u in np.frombuffer(b, np.int32))] = Z.encode(np.minimum(v, 2).tobytes())
    t = threading.Thread(target=rd); t.start(); TI = []
    for i in range(0, h, D):
        for j in range(0, w, D):
            if good[i:i + D, j:j + D].any() and ok[i * 4:(i + D) * 4, j * 4:(j + D) * 4].any(): TI.append((float(np.nanmin(c[max(i - 1, 0):i + D + 1, max(j - 1, 0):j + D + 1, 0])) - 14, i, j))
    for lo, i, j in sorted(TI):
        hh, ww = good[i:i + D, j:j + D].shape; i0, i1, j0, j1 = max(i - 1, 0), min(i + D + 1, h), max(j - 1, 0), min(j + D + 1, w); z = np.s_[i0:i1, j0:j1]; q = np.s_[i * 4:(i + hh) * 4, j * 4:(j + ww) * 4]; F = np.zeros((hh, ww))
        e.stdin.write(np.array([i1 - i0, j1 - j0, hh, ww, i - i0, j - j0, N0, 0], np.int32).tobytes() + np.float64(lo).tobytes())
        for v, ty in ((cc[z], np.float64), (n[z], np.float64), (wt[z], np.float32), (F, np.float64), (F - 99, np.float64), (F + 99, np.float64), (no[q], np.float32), (ok[q], np.uint8)): e.stdin.write(np.ascontiguousarray(v, ty).tobytes())
    e.stdin.close(); t.join()
    if e.wait(): raise SystemExit("splat failed")
    for u, b in P.items(): d = f"{T}/{u[0]}.{u[1]}.{u[2]}"; os.makedirs(d, exist_ok=True); open(f"{d}/{k}", "wb").write(b)
    A = (UMP * 1e-4) ** 2; return k, float(ok.sum() * A), float((ok & ~no).sum() * A), time.time() - t0
def cell(c):
    r = np.zeros(B ** 3, np.uint8)
    for f in os.listdir(f"{T}/{c}"): np.maximum(r, np.frombuffer(Zstd().decode(open(f"{T}/{c}/{f}", "rb").read()), np.uint8), out=r)
    s, d = f"{L}/{c}", f"{O}/{c}"; v = np.frombuffer(Zstd().decode(open(s, "rb").read()), np.uint8) if os.path.exists(s) else np.zeros(B ** 3, np.uint8); k = (r == 1) & (v == 0); n = int(k.sum()); old = np.bincount(v, minlength=3)
    if n: v = v.copy(); v[k] = 2; os.path.lexists(d) and os.remove(d); open(d, "wb").write(Zstd(5).encode(v.tobytes()))
    return n, int(old[2]), int(B ** 3 - old[0] - old[2]), int((r == 1).sum())
def main():
    shutil.rmtree(T, ignore_errors=True); os.makedirs(T); os.makedirs(O); [os.link(f"{L}/{f}", f"{O}/{f}") for f in os.listdir(L)]; K = sorted(k for k in (os.path.basename(f)[:-4] for f in glob.glob(S + "/maps/*.npz")) if OD.get(k) in ("rev", "fwd")); t0 = time.time()
    with ProcessPoolExecutor(J) as e: R = list(e.map(one, K)); t1 = time.time(); X = np.sum(list(e.map(cell, os.listdir(T), chunksize=4)), 0)
    shutil.rmtree(T); print(f"{len(R)} sheets, {sum(r[1] for r in R):.0f} cm2 read, sure blank {sum(r[2] for r in R):.0f}; blank by place {X[1]:,} voxels and {X[0]:,} more (face {X[2]:,}; {X[3]:,} beside sure blank); {t1 - t0:.0f} + {time.time() - t1:.0f} s, a sheet up to {max(r[3] for r in R):.0f} s")
if __name__ == "__main__": main()
