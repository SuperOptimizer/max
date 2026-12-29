"""cut96.py NPZDIR OUT [--held held.tsv] [--side 232] [--workers 12] [--conns 3] [--list list.txt] [--only PATTERN] [--take N, by lot]: the winding net's boxes for synth's 9.6 um net (`cube train --real 1`), one folder a box.
NPZDIR/**/NAME.npz: ph (turn x 512, -32768: not known), see, m in cells of 9.6 um, and txt, the box's box.txt (`real`, `at`, `n`, `step`). The picture is cut anew about the same middle, --side voxels, at the scan's own voxel (the level whose voxel is 7.5 to 10.5 um; nothing enlarged, nothing averaged); a box wider than that keeps its size.
The labels are read onto cells of 2 of these voxels: from the known cells round a place, each carried to it by its own slope; known where the nearest cell is. What the box did not cover is marked unknown, papyrus or not.
Every wider cube is asked about first (tools/forbid.py: wind, and v3 where v3 made the labels; --held: boxes a run scores itself on, 100 um round them); one that touches such ground is left out, not moved. OUT/cut.tsv: every box and what became of it."""
import json, os, re, shutil, subprocess, sys, tempfile, time, glob, traceback
import multiprocessing as mp, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); [sys.path.insert(0, p) for p in (H + "/../atlas", H + "/..", H)]
import ct, forbid
VB = os.environ.get("VCBOX", H + "/../../out/vcbox"); SHM = os.environ.get("SHM", "/dev/shm/cut96")
def opt(k, d): return type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
def head(txt):
    B = {l.split()[0]: l.split()[1:] for l in txt.splitlines() if l.strip()}; s, scan = B["real"][0].split("/"); st, um = float(B["step"][0]), float(B["um"][0]); um0 = um / st
    lv = min(range(5), key=lambda l: abs(np.log(um0 * 2 ** l / 9.4))); assert 7.5 < um0 * 2 ** lv < 10.5, um0; return dict(scroll=s, scan=scan.replace(".zarr", ""), at=np.array(B["at"], float), n=np.array(B["n"], float), st=st, um0=um0, lv=lv, um=um0 * 2 ** lv, v3=" ".join(B.get("place", [])).startswith("v3"), place=" ".join(B.get("place", [])))
def held(f):
    K = {}
    for l in open(f) if f else ():
        if l[0] != "#" and l.strip(): w = l.split(); K.setdefault(w[1].split("-")[0], []).append((float(w[2]), np.array(w[3:6], float), np.array(w[6:9], float)))
    return K
def slopes(P, k):   # turns a cell along each axis, by the known neighbours; 0 where there is none
    g = np.zeros((3,) + P.shape, "f4")
    for a in range(3):
        d = np.diff(P, axis=a); ok = np.diff(k.astype("i1"), axis=a) == 0; ok &= np.take(k, range(1, P.shape[a]), a) & (abs(d) < .5); d = np.where(ok, d, 0); z = [(0, 0)] * 3; z[a] = (0, 1); u, uk = np.pad(d, z), np.pad(ok, z); z[a] = (1, 0); g[a] = (u + np.pad(d, z)) / np.maximum(uk.astype("f4") + np.pad(ok, z), 1)
    return g
def labels(P16, see, m, h, o, N):
    """on the cells of 2 voxels of the cube o .. o + N of level lv"""
    q = 2 ** h["lv"]; k = P16 != -32768; P = np.where(k, P16 / 512., 0).astype("f4"); G = slopes(P, k); n = P.shape; J = [((o[a] + 2 * np.arange(N // 2) + 1) * q - h["at"][a]) / (4 * h["st"]) - .5 for a in range(3)]   # places in the box's cells, whole at a cell's middle
    F = [np.floor(j).astype(int) for j in J]; f = [(j - i).astype("f4") for j, i in zip(J, F)]; R = [np.rint(j).astype(int) for j in J]; inn = [(r >= 0) & (r < n[a]) for a, r in enumerate(R)]; I = np.ix_(*[np.clip(r, 0, n[a] - 1) for a, r in enumerate(R)]); box = inn[0][:, None, None] & inn[1][:, None] & inn[2]
    sh = (N // 2,) * 3; d3 = lambda v: (v[0][:, None, None], v[1][None, :, None], v[2][None, None, :]); r = d3([j - i for j, i in zip(J, R)]); near = P[I] + sum(G[a][I] * r[a].astype("f4") for a in range(3)); s, w, mm = (np.zeros(sh, "f4") for _ in range(3))
    for c in range(8):
        b = [c >> 2 & 1, c >> 1 & 1, c & 1]; X = [np.clip(F[a] + b[a], 0, n[a] - 1) for a in range(3)]; I8 = np.ix_(*X); W = d3([f[a] if b[a] else 1 - f[a] for a in range(3)]); W = (W[0] * W[1] * W[2]); D = d3([(J[a] - X[a]).astype("f4") for a in range(3)]); v = P[I8] + sum(G[a][I8] * D[a] for a in range(3)); W = np.broadcast_to(W, sh); mm += W * (m[I8] & 1); W = W * (k[I8] & (abs(v - near) < .4)); s += W * v; w += W
    kn = box & k[I] & (w > 0); T = np.where(kn, np.rint(np.where(w > 0, s / np.maximum(w, 1e-9), 0) * 512), -32768); assert abs(T[kn]).max(initial=0) < 32000; return T.astype("<i2"), np.where(box, mm >= .5, 1).astype("u1"), np.where(box, see[I], 0).astype("u1")
def picture(h, o, N, conns):
    d = tempfile.mkdtemp(dir=SHM); u = ct.ASH + f"{h['scroll']}/volumes/{h['scan']}.zarr/{h['lv']}"
    try:
        sh = np.array(ct.meta(u, d + "/z")[0]); a, e = np.maximum(o, 0), np.minimum(o + N, sh); V = np.zeros((N,) * 3, "u1")
        if (e - a < N // 2).any(): return None
        K = np.stack(np.meshgrid(*[np.arange(x // 128, (y - 1) // 128 + 1) for x, y in zip(a, e)], indexing="ij"), -1).reshape(-1, 3); ct.get(u, d + "/z", K, conns); subprocess.run([VB, d + "/z", *map(str, a), *map(str, e - a), d + "/r", "2"], check=True, stdout=subprocess.DEVNULL); V[tuple(slice(x, y) for x, y in zip(a - o, e - o))] = np.fromfile(d + "/r", "u1").reshape(*(e - a)); return V
    finally: shutil.rmtree(d, ignore_errors=True)
def one(a):
    f, out, side, conns, KH = a; nm = os.path.basename(f)[:-4]; d = f"{out}/{nm}"; g0 = ct.GOT[1]
    if os.path.exists(d + "/box.txt"): return nm, "there", 0
    try:
        z = np.load(f); h = head(str(z["txt"])); P, see, m = z["ph"], z["see"], z["m"]; c = P.shape[0]; q = 2 ** h["lv"]; w = c * 4 * h["st"] / q; N = max(side, int(w) // 2 * 2); mid = (h["at"] + 2 * h["st"] * c) / q; o = np.round(mid - N / 2).astype(int); lo, hi = o * q, (o + N) * q; v = h["scan"].split("-")[0]
        for use in ("wind", "v3")[:1 + h["v3"]]:
            if y := FB.ask(use, h["scroll"], v, lo, hi, 0): return nm, "left out: " + y, 0
        for u0, x, y in KH.get(v, []):
            if (lo < y + 100 / h["um0"]).all() and (hi > x - 100 / h["um0"]).all(): return nm, "left out: a box the run scores itself on", 0
        T, mk, se = labels(P, see, m, h, o, N); kn = float((T != -32768).mean())
        if kn < .02: return nm, f"left out: turns known in {kn:.3f} of the cube", 0
        V = picture(h, o, N, conns)
        if V is None: return nm, "left out: mostly outside the scan", 0
        t = f"{out}/.{nm}"; shutil.rmtree(t, ignore_errors=True); os.makedirs(t); V.tofile(t + "/ct.u8"); T.tofile(t + "/ph.i16"); mk.tofile(t + "/m.u8"); se.tofile(t + "/see.u8")
        with open(t + "/box.txt", "w", newline="\n") as b: b.write(f"um {h['um']:.4f}\nn {N} {N} {N}\nreal {h['scroll']}/{h['scan']}.zarr level {h['lv']}\nat {lo[0]} {lo[1]} {lo[2]}\nstep {q}\nplace {h['place']}\n")
        os.rename(t, d); return nm, f"cut {N} {h['um']:.3f} {kn:.3f} {V[V > 0].mean() if (V > 0).any() else 0:.1f}", ct.GOT[1] - g0
    except (Exception, SystemExit) as e: return nm, "FAILED " + repr(e)[:160], 0
def init(): global FB; FB = forbid.load(); os.nice(5) if hasattr(os, "nice") else None
if __name__ == "__main__":
    if len(sys.argv) < 3: raise SystemExit(__doc__)
    src, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True); os.makedirs(SHM, exist_ok=True); KH = held(opt("--held", "")); F = sorted(glob.glob(src + "/**/*.npz", recursive=True)); F = [f for f in F if re.search(opt("--only", ""), f)]; r = np.random.default_rng(1); F = [F[i] for i in r.permutation(len(F))][:opt("--take", 1 << 30)]; t0 = time.time(); n = {}; by = 0
    with mp.get_context("spawn").Pool(opt("--workers", 12), init) as p, open(out + "/cut.tsv", "a") as L:
        for i, (nm, say, b) in enumerate(p.imap_unordered(one, [(f, out, opt("--side", 232), opt("--conns", 3), KH) for f in F]), 1):
            L.write(f"{nm}\t{say}\n"); L.flush(); by += b; k = " ".join(say.split(":")[:2]) if say[0] != "c" else "cut"; k = k if say[0] != "F" else "FAILED"; n[k] = n.get(k, 0) + 1
            if i % 200 == 0 or i == len(F): print(f"{i} of {len(F)}, {time.time() - t0:.0f} s, {by / 1e9:.1f} GB fetched: {n}", flush=True)
