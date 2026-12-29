"""fragrun.py SHEETS CT.zarr/LEVEL UM MAPS [--part K/N] [--studio ARG,ARG..] [--jobs N (40)] [--nets v3,v4,st]: every sheet of one of our unwrapped fragments (sheetsget.py) through Reader V3, Reader V4 and Studio, in both layer orders, the sheet turned in its columns (the 8.139 um scans are mirrored, so
turned it reads as written): MAPS/SHEET.npz, u8 v3, v3r, v4, v4r, st, str [H][W] in the sheet's own pixels of 9.362 um, 0 not read, else 1 + round(254 p); r: the layers in reverse (sheetrender.py's layers run along d_row x d_col). Layers are rendered ahead in shared memory
and dropped after use. Largest sheets first, several in one picture with 256 pixels of nothing between them (a run of its own costs a small sheet half a minute of start-up); what is there already is kept. --back: smallest first, to meet another run from the other end (on one GPU too: small sheets are mostly start-up). --nets: only these; what a sheet's maps lack of them is run and added. --part: every N-th sheet from the K-th, for more machines."""
import json, os, queue, subprocess, sys, tempfile, threading, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from sheetrender import mesh, grid, tile, UMP
a = sys.argv[1:]; opt = lambda k, d: a[a.index(k) + 1] if k in a else d
S, CT, UM, O = a[0], a[1], float(a[2]), a[3]; K, N = map(int, opt("--part", "0/1").split("/")); J = int(opt("--jobs", "40")); XS = [t for t in opt("--studio", "").split(",") if t]
X = os.environ.get("INKSDK", "/root/nwc/build/examples/inksdk"); P = (("v3", "ink_9um@reader-v3", "v3.pth", []), ("v4", "ink_9um@reader-v4", "v4.pth", []), ("st", "studio@softloss-20261023", "studio.safetensors", XS)); P = [p for p in P if p[0] in opt("--nets", "v3,v4,st").split(",")]
def done(k):
    if not os.path.exists(f"{O}/{k}.npz"): return False
    with np.load(f"{O}/{k}.npz") as z: return all(p[0] in z.files for p in P)
def render(e, k):
    m = mesh(f"{S}/{k}"); step = 1 / json.load(open(f"{S}/{k}/meta.json"))["scale"][0]; px, n = grid(m, UM, step); H, W = int(m.shape[0] * px), int(m.shape[1] * px); T = []; ok = np.isfinite(m[..., 0]); Q = 384
    for y in range(0, H, Q):
        for x in range(0, W, Q):
            y1, x1 = min(y + Q, H), min(x + Q, W); i0, i1, j0, j1 = int(y / px), min(int(y1 / px) + 2, len(m)), int(x / px), min(int(x1 / px) + 2, m.shape[1])
            if ok[i0:i1, j0:j1].any(): T.append((CT, m[i0:i1, j0:j1], n[i0:i1, j0:j1], px, y, y1, x, x1, i0, j0, UMP / UM))
    o = np.zeros((17, H, W), np.uint8)
    for u, r in zip(T, e.map(tile, T)): o[:, u[4]:u[5], u[6]:u[7]] = r
    return o
def pack(I, W, HM, g=256):  # places on multiples of 256, so the nets' windows fall as they do on a sheet alone
    """shelves: [(item, y, x)] and the height; what does not fit is left over"""
    out, rest = [], []; y = x = h = 0
    for t in I:
        H, w = t[1].shape[1:]
        if x and x + w > W: y, x, h = -(-(y + h + g) // 256) * 256, 0, 0
        if out and y + H > HM: rest.append(t); continue
        out.append((t, y, x)); x = -(-(x + w + g) // 256) * 256; h = max(h, H)
    return out, rest
def main():
    R = [l.split("\t") for l in open(S + "/sheets.tsv").read().split("\n")[1:] if l]; R.sort(key=lambda r: -float(r[4])); L = [r[0] for r in R][K::N]; L = L[::-1] if "--back" in a else L; os.makedirs(O, exist_ok=True); q = queue.Queue(12); t0 = time.time(); area = 0.
    def ahead():
        try: ahead_()
        except BaseException as x: print("render failed:", repr(x)[:300], flush=True); os._exit(1)
    def ahead_():
        with ProcessPoolExecutor(J) as e:
            for k in L:
                if not done(k): t = time.time(); v = render(e, k); q.put((k, v, time.time() - t))
        q.put(None)
    threading.Thread(target=ahead, daemon=True).start(); wait = []; end = False
    while wait or not end:
        while not end and len(wait) < 40 and sum(t[1][0].size for t in wait) < 5e7 and not (wait and q.empty() and sum(t[1][0].size for t in wait) > 2.5e7):
            w = q.get(); end = w is None
            if w and not done(w[0]): wait.append(w)
        if not wait: break
        W = max(4096, max(t[1].shape[2] for t in wait)); wait.sort(key=lambda t: -t[1].shape[1]); put, wait = pack(wait, W, max(10240, wait[0][1].shape[1])); H = max(y + t[1].shape[1] for t, y, _ in put); H = -(-H // 512) * 512; V = np.zeros((17, H, W), np.uint8); tt = []; M = [{} for _ in put]
        for (k, v, _), y, x in put: V[:, y:y + v.shape[1], x:x + v.shape[2]] = v[:, :, ::-1]
        with tempfile.TemporaryDirectory(dir="/dev/shm") as T:
            V.tofile(T + "/v.u8")
            for n, p, c, x in P:
                t = time.time(); r = subprocess.run([X, "run", p, "--ckpt", "dl/w/" + c, "--vol", T + "/v.u8", *map(str, V.shape), "--out", T, "--dir", "b", *x], capture_output=True, text=True); tt.append(time.time() - t)
                if r.returncode: raise SystemExit(put[0][0][0] + r.stdout[-1500:] + r.stderr[-1500:])
                ok = np.fromfile(T + "/valid.u8", np.uint8).reshape(V.shape[1:]) > 0
                for d, s in (("forward", ""), ("reverse", "r")):
                    m = np.where(ok, np.clip(np.rint(1 + 254 * np.fromfile(f"{T}/{d}.f32", np.float32).reshape(ok.shape)), 1, 255), 0).astype(np.uint8)
                    for ((_, v, _), y, x0), D in zip(put, M): D[n + s] = np.where(v[8] == 0, 0, m[y:y + v.shape[1], x0:x0 + v.shape[2]][:, ::-1])
        c = 0.
        for ((k, v, _), _, _), D in zip(put, M):
            if os.path.exists(f"{O}/{k}.npz"): D = {**np.load(f"{O}/{k}.npz"), **D}
            np.savez_compressed(f"{O}/{k}.tmp.npz", **D); os.replace(f"{O}/{k}.tmp.npz", f"{O}/{k}.npz"); c += (v[8] > 0).sum() * (UMP * 1e-4) ** 2
        area += c; print(len(put), "sheets", " ".join(t[0] for t, _, _ in put), "%.1f cm2 on %d x %d; nets" % (c, H, W), *("%.0f" % t for t in tt), "| so far %.0f cm2 in %.0f s" % (area, time.time() - t0), flush=True)
    print("FRAGDONE", S, flush=True)
if __name__ == "__main__": main()
