"""soft3d.py SHEETS CT.zarr/LEVEL UM MAPS OUT.zarr [--read rev|fwd (rev) | --order ORDERS.tsv] [--nets v3,v4,st] [--votes: fragvotes.py's maps with --nets vote; two sheets against each other in a voxel: unknown] [--jobs N (12)] [--only SHEET,...] [--fall G (15)] [--follow MM (0)] [--step N (1): the values 1 + kN alone (N >= 2, less than half the bytes)]: the nets' mean on our own sheets (tools/teach/fragrun.py) back into the scan: every pixel of every sheet's written face where all the nets have a value and the face is found on
the CT (stripseg.py's geometry: steady, or it stays unknown) gives its mean p to the shell of labels3d.py (2 voxels in, 1 out), u8: 0 unknown, 1 + round(254 p), 2 blank by its place (inside the sheet and in the air before it; a p that would fall on 2 is written 1). No votes, no filter.
--fall: the least fall in grey levels from papyrus to air at a face (stripseg.py); where it is less the place is unknown, ink, blank and by place (lab/texture.py says what texture alone reaches). --follow: and the gap must run on along the face: only places covered by a disc of MM across in which every place has such a face (lab/openface.py).
--order: a sheet's own reading order (tools/teach/orders.py: sheet, rev, fwd or unknown; unknown gives no labels). --read: the layer order the writing reads in; the written face is on the side that order looks at from (rev: against d_row x d_col, as on PHerc0139). Where sheets meet in a voxel, the mean of theirs. Two passes: OUT.parts/CELL/SHEET, then the cells. Writes OUT.zarr, OUT-c8.zarr and
OUT.tsv: per sheet cm2 read, cm2 with a face, mean p and share over .5 in the reading order and against it, and the correlation of the nets."""
import glob, json, os, subprocess, sys, threading, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from numcodecs import Zstd
from scipy import ndimage as ndi
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "teach")]
import stripseg
from sheetrender import mesh, UMP
from labels3d import EXE, write
a = sys.argv[1:]; opt = lambda k, d: a[a.index(k) + 1] if k in a else d
S, CT, UM, M, O = a[0], a[1], float(a[2]), a[3], a[4]; NN = opt("--nets", "v3,v4,st").split(","); J = int(opt("--jobs", "12")); VOTE = "--votes" in a; STEP = int(opt("--step", "1")); Z = Zstd(3); B = 128; SH = json.load(open(CT + ("/zarr.json" if os.path.exists(CT + "/zarr.json") else "/.zarray")))["shape"]; T = O[:-5] + ".parts"
def lat(g, y, x): return ndi.map_coordinates(g, [y, x], order=1, mode="nearest")
OD = dict(l.split("\t")[:2] for l in open(opt("--order", "")).read().split("\n")[1:] if l) if "--order" in a else None
def room():
    """a sheet begins only while MEMFREE GB of memory are free (sheets of one volume take up to 5 GB each; twenty-six of them once pushed a trainer's machine to its last 2 GB)"""
    want = float(os.environ.get("MEMFREE", "0")) * 1e6
    while want and int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) < want: time.sleep(2 + 6 * np.random.default_rng().random())
def one(k):
    RD = OD[k] if OD else opt("--read", "rev"); SIDE = -1 if RD == "rev" else 1
    if os.path.exists(f"{T}/{k}.json"):
        L = json.load(open(f"{T}/{k}.json"))
        if L["order"] == RD: return L
        [os.remove(f) for f in glob.glob(f"{glob.escape(T)}/*.*.*/{k}")]; os.remove(f"{T}/{k}.json")   # its order was decided anew
    room(); t0 = time.time(); q = np.load(f"{M}/{k}.npz"); m = mesh(f"{S}/{k}").astype(np.float64); px = 1 / json.load(open(f"{S}/{k}/meta.json"))["scale"][0] * UM / UMP; V = [q[n + ("r" if RD == "rev" else "")] for n in NN]; R = [q[u] if (u := n + ("" if RD == "rev" else "r")) in q.files else None for n in NN];   # (None: that side was not read, "against" is nan)
    H, W = V[0].shape
    ok = np.all([v > 0 for v in V], 0)
    if not ok.any(): return dict(sheet=k, read_cm2=0., face_cm2=0., p=0., against=0., over=0., against_over=0., median=0., p90=0., order=RD, r=[], s=time.time() - t0)   # (a piece whose good ground is all narrower than a pixel's four nodes: no answer, no labels; PHerc0842 had such a box, and the whole box failed)
    p = (np.mean(V, 0, dtype=np.float32) - 1) / 254; r = np.full(ok.shape, np.nan, np.float32) if R[0] is None else (np.mean(R, 0, dtype=np.float32) - 1) / 254; A = (UMP * 1e-4) ** 2; h, w = H // 4, W // 4
    y, x = np.meshgrid((np.arange(h) * 4 + 1.5) / px, (np.arange(w) * 4 + 1.5) / px, indexing="ij"); g = np.isfinite(m[..., 0]); mm = np.nan_to_num(m); good = lat(g.astype(np.float32), y, x) > .999; c = np.stack([lat(mm[..., i], y, x) for i in range(3)], -1); c[~good] = np.nan
    n, f, back, gap, st = stripseg.geometry(CT, c, good, SIDE, float(opt("--fall", "15"))); n = np.nan_to_num(n) * SIDE; st = stripseg.follow(st & good & np.isfinite(f), float(opt("--follow", "0")) / (UMP * 8e-3)); f = np.where(st, f, 0); cc = np.nan_to_num(c); wt = good.astype(np.float32); C = [(s + 31) // 32 for s in SH]; P = {}
    e = subprocess.Popen([EXE, *map(str, SH), "999999", "2", "1", "10", "6", "tiles"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    def rd():   # (whole chunks of 128^3, packed as they come)
        while b := e.stdout.read(12): P[tuple(int(v) for v in np.frombuffer(b, np.int32))] = Z.encode(e.stdout.read(B ** 3))
    t = threading.Thread(target=rd); t.start(); D = 128; N0 = max(1, int(np.ceil(UMP / UM * 2 - .35)))
    TI = []   # (the tiles by the lowest z their points reach: what lies wholly under the next one's is finished, and splat lets go of it)
    for i in range(0, h, D):
        for j in range(0, w, D):
            if st[i:i + D, j:j + D].any(): TI.append((float(np.nanmin(c[max(i - 1, 0):i + D + 1, max(j - 1, 0):j + D + 1, 0])) - float(np.abs(f[i:i + D, j:j + D]).max()) - 14, i, j))
    for lo, i, j in sorted(TI):
        s = np.s_[i:i + D, j:j + D]; hh, ww = st[s].shape; i0, i1, j0, j1 = max(i - 1, 0), min(i + D + 1, h), max(j - 1, 0), min(j + D + 1, w); z = np.s_[i0:i1, j0:j1]; q4 = np.s_[i * 4:(i + hh) * 4, j * 4:(j + ww) * 4]
        e.stdin.write(np.array([i1 - i0, j1 - j0, hh, ww, i - i0, j - j0, N0, 0], np.int32).tobytes() + np.float64(lo).tobytes())
        for v, ty in ((cc[z], np.float64), (n[z], np.float64), (wt[z], np.float32), (f[s], np.float64), (back[s], np.float64), (gap[s], np.float64), (p[q4], np.float32), (np.kron(st[s], np.ones((4, 4), bool)) & ok[q4], np.uint8)): e.stdin.write(np.ascontiguousarray(v, ty).tobytes())
    e.stdin.close(); t.join()
    if e.wait(): raise SystemExit("splat failed")
    for u, b in P.items(): d = f"{T}/{u[0]}.{u[1]}.{u[2]}"; os.makedirs(d, exist_ok=True); open(f"{d}/{k}", "wb").write(b)
    s4 = np.kron(st, np.ones((4, 4), bool)); fc = np.zeros(ok.shape, bool); fc[:h * 4, :w * 4] = s4; fc &= ok; z = np.flatnonzero(ok)[::17]; cr = np.corrcoef([v.ravel()[z] for v in V]) if len(z) > 99 else np.zeros((len(V),) * 2)
    L = dict(sheet=k, read_cm2=ok.sum() * A, face_cm2=fc.sum() * A, p=float(p[ok].mean()), against=float(r[ok].mean()), over=float((p[ok] > .5).mean()), against_over=float((r[ok] > .5).mean()) if R[0] is not None else float("nan"), median=float(np.median(p[ok])), p90=float(np.percentile(p[ok], 90)), order=RD, r=[float(cr[i, j]) for i in range(len(V)) for j in range(i)], s=time.time() - t0); L = {a: (float(b) if not isinstance(b, (str, list)) else b) for a, b in L.items()}
    json.dump(L, open(f"{T}/{k}.json", "w")); return L
def cell(c):   # (the mean of the sheets that meet, on the voxels some sheet knows alone: a chunk of six sheets took .4 s with whole fields, now .1, the same bytes)
    F = os.listdir(f"{T}/{c}"); V = []; o, n = np.zeros((2, B ** 3), np.uint8)
    for f in F: v = np.frombuffer(Zstd().decode(open(f"{T}/{c}/{f}", "rb").read()), np.uint8); i = np.flatnonzero(v); x = v[i]; k = x != 2; V.append((i[k], x[k])); o[i[~k]] = 2
    step = lambda y: (1 + np.rint((y - 1.) / STEP) * STEP).clip(0, 255).astype(np.uint8) if STEP > 1 else y
    if len(F) == 1: j, y = V[0]; o[j] = step(y); n[j] = 1; apart = j[:0]
    else:
        s = np.zeros(B ** 3, np.float32); lo = np.full(B ** 3, 255, np.uint8); hi = np.zeros(B ** 3, np.uint8)
        for j, y in V: s[j] += y; n[j] += 1; lo[j] = np.minimum(lo[j], y); hi[j] = np.maximum(hi[j], y)
        j = np.flatnonzero(n); y = np.rint(s[j] / n[j]).astype(np.uint8); y[y == 2] = 1; o[j] = step(y); apart = j[(n[j] > 1) & (lo[j] < 128) & (hi[j] > 128)]
        if VOTE: o[apart] = 0
    return c, Zstd(5).encode(o.tobytes()), o.reshape(16, 8, 16, 8, 16, 8).max(5).max(3).max(1), (len(j), int((o[j] > 128).sum()), int((o == 2).sum()), int((n > 1).sum()), len(apart), int(np.count_nonzero(o) * 200 >= B ** 3)), len(F)
def main():
    os.makedirs(T, exist_ok=True); N = opt("--only", "").split(",") if "--only" in a else sorted(os.path.basename(f)[:-4] for f in glob.glob(M + "/*.npz") if ".tmp" not in f); N = [k for k in N if not OD or OD.get(k) in ("rev", "fwd")]; R = []
    with ProcessPoolExecutor(J) as e:
        for L in e.map(one, N): R.append(L); print(L["sheet"], "%.1f cm2 read, %.1f with a face; p %.3f (against %.3f), over .5 %.4f (%.4f); nets r %s; %.0f s" % (L["read_cm2"], L["face_cm2"], L["p"], L["against"], L["over"], L["against_over"], " ".join("%.2f" % v for v in L["r"]), L["s"]), flush=True)
    if "--parts" in a: return
    os.makedirs(O); m = dict(zarr_format=2, shape=SH, chunks=[B] * 3, dtype="|u1", compressor=dict(id="zstd", level=5), fill_value=0, order="C", filters=None); json.dump(m, open(O + "/.zarray", "w")); D = {}; tot = np.zeros(6, np.int64); w = []
    with ProcessPoolExecutor(J * 2) as e:
        for c, b, s, t, l in e.map(cell, [c for c in os.listdir(T) if c[-5:] != ".json"], chunksize=4): open(f"{O}/{c}", "wb").write(b); tot += t; w.append(l); u = [int(v) for v in c.split(".")]; D.setdefault(tuple(v // 8 for v in u), np.zeros((B,) * 3, np.uint8))[tuple(slice(16 * (v % 8), 16 * (v % 8) + 16) for v in u)] = s
    write(O[:-5] + "-c8.zarr", [(s + 7) // 8 for s in SH], D, B); K = ("read_cm2", "face_cm2", "p", "against", "over", "against_over", "median", "p90")
    open(O[:-5] + ".tsv", "w", newline="\n").write("sheet\torder\t" + "\t".join(K) + "\tnets_r\n" + "".join(L["sheet"] + "\t" + L["order"] + "".join("\t%.5f" % L[k] for k in K) + "\t" + " ".join("%.3f" % v for v in L["r"]) + "\n" for L in R)); q = (UM * 1e-4) ** 2 / 4
    print("ALL %d sheets: read %.0f cm2, with a face %.0f; voxels: face %d (%.0f cm2), p over .5 %d (%.1f cm2, %.4f), by place %d; met by several sheets %d, of them apart across .5 %d; cells of 1/200 %d, sheets a cell median %d" % (len(R), sum(L["read_cm2"] for L in R), sum(L["face_cm2"] for L in R), tot[0], tot[0] * q, tot[1], tot[1] * q, tot[1] / max(tot[0], 1), tot[2], tot[3], tot[4], tot[5], np.median(w)))
if __name__ == "__main__": main()
