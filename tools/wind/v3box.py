"""v3box.py OUT WSM CKPT [--n 30] [--only SCROLL,..] [--threads 6] [--wide 1] [--part 0/2] [--seed 1]: boxes whose turns WSM v3 has read, for scrolls without an unwrap (docs/wind.md, "v3 as a teacher"). Private: it names prize scrolls.
A place: a cube of 1.54 mm (640^3 at 2.4 um), drawn evenly over the scroll's height and over its radius, from what its mask holds. Round it 288^3 voxels of the scan are read by v3 in nine tiles of 192 that lie differently: one in the middle and eight in the corners.
The tiles are brought onto the middle one (sign, and the shift most cells ask for). A cell counts only where at least two tiles reach and three quarters of them lie within .2 of a turn of their middle value; and, as with every source, within .2 of a turn of a sheet. A box where the tiles do not fit (share of the cells that follow the common shift, mean of the eight, under .8) is left out whole: that tells more than the cells do (docs/unroll.md).
Never: the judge's scrolls, the test scrolls, a scan that reserved.tsv does not list, anything at or above a bar, the ladder's boxes (stream.barred). OUT/SCROLL-SCAN-NNN.syn, packed; OUT/log.tsv: every place, also the refused ones
v3box.py check LIST WSM CKPT: the same reading at the middle of boxes that a real unwrap has numbered (the ones held back): how often two places 12, 32, 64 cells apart come out over half a turn wrong, by the middle tile alone and by the cells the nine agree on
v3box.py list DIR ..: the boxes made so far, as bignet --mix takes them
--wide 1: many boxes. All scans the file of forbidden ground leaves (WIDE too), --n for a scroll of weight 1; three tiles instead of nine (the middle one and two opposite corners; a cell only the middle one reaches counts too); every third box from the most solid fifth of the places; scans of 2.4 um show their own voxels in every second box; places outside the mask are passed over before anything is fetched. --part K/N: every Nth box, for N processes"""
import json, os, pickle, shutil, subprocess, sys, tempfile, threading, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1" if "--wide" in sys.argv else "2")
from concurrent.futures import ThreadPoolExecutor
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, H + "/../atlas"]
import ct, stream
UM, N, C, R, W, CL, FIT = 2.4, 640, 160, 288, 192, .2, .8
F = "vctomo-pag1000-masked"
SCANS = [   # scroll, scan, level, um at that level
    ("PHerc0009B", "20261223152530-8.640um-1.2m-116keV-" + F, 0, 8.64), ("PHerc0306B", "20261202112005-8.640um-1.2m-116keV-" + F, 0, 8.64), ("PHerc0343", "20261223155043-8.640um-1.2m-116keV-" + F, 0, 8.64),
    ("PHerc0343P", "20261223151716-8.640um-1.2m-116keV-" + F, 0, 8.64), ("PHerc0814", "20261223201937-9.362um-1.2m-113keV-" + F, 0, 9.362),
    ("PHerc0841", "20250821151531-9.366um-1.2m-113keV-masked", 0, 9.366), ("PHerc1447", "20261223155235-8.640um-1.2m-116keV-" + F, 0, 8.64), ("PHerc0525", "20261202220017-8.139um-1.65m-99keV-masked", 0, 8.139),
    ("PHerc1482p", "20261201174606-8.139um-1.65m-99keV-masked", 0, 8.139), ("PHerc1585p", "20261205015902-8.139um-1.65m-99keV-masked", 0, 8.139), ("PHerc1592p", "20261204170816-8.139um-1.65m-99keV-masked", 0, 8.139),
    ("PHerc1756p", "20261205132653-8.139um-1.65m-99keV-masked", 0, 8.139), ("cass94snumero", "20261205154307-8.139um-1.65m-99keV-masked", 0, 8.139), ("PHerc1299", "20260309130042-2.399um-0.2m-78keV-masked", 2, 9.596),
    ("PHercMAN5", "20260311104824-2.399um-0.2m-78keV-masked", 2, 9.596), ("PHercMANB", "20260323091048-2.399um-0.2m-78keV-masked", 2, 9.596), ("PHerc0009B", "20250820154339-2.401um-0.3m-77keV-masked", 2, 9.604),
    ("PHerc0814", "20260309142202-2.399um-0.2m-78keV-masked", 2, 9.596), ("PHerc0841", "20260319124803-2.403um-0.2m-77keV-masked", 2, 9.612)]
V24 = "um-0.2m-78keV-masked"
WIDE = [("PHerc0139", "20261223220525-9.362um-1.2m-113keV-" + F, 0, 9.362), ("PHerc0172", "20261206143101-7.910um-53keV-vctomo-pag80-masked", 0, 7.91), ("PHerc1667", "20251217075048-2.399" + V24, 2, 9.596), ("PHercMANBp", "20251216152116-2.399" + V24, 2, 9.596),
    ("PHercParis4", "20260411134726-2.400" + V24, 2, 9.6), ("PHercParis4", "20260323153942-2.400um-0.2m-137keV-masked", 2, 9.6), ("PHerc0139", "20260102150214-2.399" + V24, 2, 9.596),
    *[("PHerc0139", f"{i}-2.403um-0.2m-77keV-masked", 2, 9.612) for i in ("20250820105138", "20250822062710", "20260319133050", "20260319133554")], ("PHerc0009B", "20260319104112-2.401um-0.3m-77keV-masked", 2, 9.604), ("PHerc0343P", "20260304131111-2.215um-0.4m-111keV-masked", 2, 8.86)]
# (PHercParis3 stays out: paused by 27 December)
WT = {**dict.fromkeys("PHerc0139 PHerc0172 PHerc1667 PHercMANBp PHercParis4 PHerc0343P PHerc0841 PHerc1447".split(), .5), **dict.fromkeys("PHerc0525 PHerc1482p PHerc1585p PHerc1592p PHerc1756p cass94snumero".split(), .7)}   # scrolls whose unwraps are learnt from, and stacks of layers: fewer
opt = lambda k, d: type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
VB = os.environ.get("VCBOX", H + "/../../out/vcbox"); PK = os.environ.get("BOXPACK") or os.environ.get("SYNTH", "") + "/out/boxpack"
def cut(u, d, a, e, nc=4):   # e voxels of the scan from a on, z y x
    a, e = np.asarray(a, int), np.asarray(e, int); K = np.stack(np.meshgrid(*[np.arange(x // 128, (x + w - 1) // 128 + 1) for x, w in zip(a, e)], indexing="ij"), -1).reshape(-1, 3); ct.get(u, d + "/z", K, nc); subprocess.run([VB, d + "/z", *map(str, a), *map(str, e), d + "/r", "4"], check=True); v = np.fromfile(d + "/r", "u1").reshape(*e); shutil.rmtree(d + "/z"); os.remove(d + "/r"); return v
class V3:   # one process of v3 for all, a job at a time
    def __init__(s, wsm, ck): s.q = subprocess.Popen([wsm, "serve", ck], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True); s.l = threading.Lock(); s.t = 0.
    def __call__(s, *J):
        with s.l:
            t = time.time(); s.q.stdin.write("".join(j + "\n" for j in J)); s.q.stdin.flush(); n = 0
            while n < len(J):
                l = s.q.stdout.readline()
                if not l: raise RuntimeError("wsm serve ended")
                n += l.startswith("wsm tiles:")
            s.t += time.time() - t
def lin(at, n, clip):   # places on a grid of n -> two taps an axis
    i = np.clip(np.floor(at).astype(int), 0, n - 2); f = (at - i).astype("f4"); return i, np.clip(f, 0, 1) if clip else f
def three(v, A):   # v [n]^3 read linearly at the places A (i, f) of each axis
    for a, (i, f) in enumerate(A): s = [1, 1, 1]; s[a] = -1; f = f.reshape(s); v = np.take(v, i, a) * (1 - f) + np.take(v, i + 1, a) * f
    return v
def enlarge(v, at, st, n):   # as meshbox --from and bignet tiles --um: a cubic (Catmull-Rom), whole numbers, empty where the nearest voxel is. A plane at a time, each axis a small matrix
    M, J = [], []
    for a in range(3):
        x = at[a] + st * np.arange(n); k = np.floor(x).astype(int); d = x - k; w = [((-.5 * d + 1) * d - .5) * d, (1.5 * d - 2.5) * d * d + 1, ((-1.5 * d + 2) * d + .5) * d, (.5 * d - .5) * d * d]; L = v.shape[a] - 1; m = np.zeros((n, L + 1), "f4")
        for j in range(4): np.add.at(m, (np.arange(n), np.clip(k - 1 + j, 0, L)), w[j].astype("f4"))
        M.append(m); J.append(np.clip(np.floor(x + .5).astype(int), 0, L))
    o = np.empty((n, n, n), "u1"); on = v > 0; X = M[2].T
    for z in range(n):
        k = np.flatnonzero(M[0][z]); q = np.tensordot(M[0][z][k], v[k[0]:k[-1] + 1][k - k[0]].astype("f4"), 1); o[z] = np.where(on[J[0][z]][J[1]][:, J[2]], np.rint(M[1] @ q @ X).clip(0, 255), 0)
    return o
def read(d, name, i, h):   # a tile's phase and band
    b = np.fromfile(f"{d}/{name}/t{i:07d}.bin", "u1"); return b[:2 * h ** 3].view("<i2").reshape(h, h, h).astype("f4") / 2048, b[2 * h ** 3:3 * h ** 3].reshape(h, h, h).astype("f4") / 255
def mode(x):
    h = np.histogram(x, np.arange(np.floor(x.min() * 20) - 2, np.ceil(x.max() * 20) + 3) / 20)[0]; e = np.floor(x.min() * 20) - 2; c = np.convolve(h, [1, 2, 3, 2, 1], "same"); i = c.argmax(); m = (e + i + .5) / 20; k = np.abs(x - m) < .25; return float(np.median(x[k])), float(k.mean())
CORN = [(48, 48, 48)] + [(z, y, x) for z in (0, 96) for y in (0, 96) for x in (0, 96)]
def label(d, st, pap, alone=False, use=range(9)):   # the nine tiles -> turn [C]^3, how many tiles reach, how many agree
    at = (R - N * st) / 2 + st * (4 * np.arange(C) + 1.5) - (1 - st) / 2; O = CORN; tl = {} if os.path.exists(d + "/c8") else {tuple(l[4:7]): l[0] for l in ([int(q) for q in s.split()] for s in open(next(f"{d}/v/{f}" for f in os.listdir(d + "/v") if f.endswith(".tsv"))) if s[0].isdigit())}
    use = list(use); P = np.full((len(use), C, C, C), np.nan, "f4"); B = None; q = []
    for k, o in enumerate(O):
        if k not in use: continue
        own = os.path.exists(f"{d}/c{k}")
        if k and not own and o not in tl: raise RuntimeError(f"no tile at {o}")
        p, b = read(d, "c" if k == 0 else f"c{k}" if own else "v", 0 if k == 0 or own else tl[o], W // 2); A = [lin((at - x) / 2 - .25, W // 2, True) for x in o]; p = three(p, A); M = [(at - x > 5) & (at - x < W - 6) for x in o] if k else [np.ones(C, bool)] * 3; m = M[0][:, None, None] & M[1][:, None] & M[2]
        if k == 0: B = three(b, A); P[0] = p; continue
        k = use.index(k)
        c = m & pap; c[1::2] = False; x0, x1 = P[0][c], p[c]
        if len(x0) < 2000: continue
        (a, u), (b_, w) = mode(x0 - x1), mode(x0 + x1); q.append(max(u, w)); P[k] = np.where(m, p + a if u >= w else b_ - p, np.nan)
    S = np.sort(P, 0); n = np.isfinite(P).sum(0); T = np.take_along_axis(S, np.maximum((n - 1) // 2, 0)[None], 0)[0]; hi = np.take_along_axis(S, (n // 2)[None], 0)[0]; T = np.where(n > 1, (T + hi) / 2, T); g = (np.abs(P - T) < .2).sum(0)
    if alone: T = P[0]
    w = np.where(pap & (n > (len(use) > 3)) & (g >= .75 * n), np.clip(B - .3, 0, 1), 0); z = (w * np.exp(2j * np.pi * T)).sum(); T -= np.angle(z) / (2 * np.pi); return T, n, g, float(abs(z) / max(w.sum(), 1e-9)), float(np.mean(q)) if q else 0.
def otsu(c):
    h = np.bincount(c[c >= 1].astype(int), minlength=256)[:256].astype(float); x = np.arange(256); w = h.cumsum(); s = (h * x).cumsum(); a = np.maximum(w, 1); b = np.maximum(w[-1] - w, 1); v = w * (w[-1] - w) * (s / a - (s[-1] - s) / b) ** 2; return v.argmax() + 1
WD = opt("--wide", 0); USE = (0, 1, 8) if WD else range(9)
def box(o, v3, sc, i, r, info):
    s, scan, lv, um = sc; u = ct.ASH + f"{s}/volumes/{scan}.zarr/{lv}"; st = UM / um; q = 2 ** lv; t0 = time.time(); sh, m5, k5, zb, prs = info; say = {}
    # a place: height, then radius, each drawn evenly
    press = WD and i % 3 == 0 and len(prs)
    if press: z = r.choice(prs); y, x, rad, so = zb[z]; j = r.choice(np.flatnonzero(so)); say["pressed"] = 1
    else:
        z = r.choice([z for z in range(len(zb)) if len(zb[z][0])]) if WD else r.integers(0, len(zb)); y, x, rad = zb[z][:3]
        if not len(y): return "nothing at this height", say
        e = r.random() * rad.max(); j = np.argsort(np.abs(rad - e))[:max(20, len(y) // 200)]; j = r.choice(j)
    a = np.round((np.array([z, y[j], x[j]]) + r.random(3)) * k5 - R / 2).astype(int); say["at"] = a.tolist()
    if (a < 0).any() or (a + R > sh).any(): return "at the volume's end", say
    lo = (a + (R - N * st) / 2) * q; v = dict(scan=scan, level=lv, um=um); why = next((y for u in ("wind", "v3") for y in [stream.barred(dict(scroll=s), v, a * q, (a + R) * q, stream.MAPS.get(s, {}), HELD, u)] if y), None)   # (all that v3 sees lies below the bar too)
    if why: return why, say
    d = tempfile.mkdtemp(dir="/dev/shm/v3box")
    try:
        g = cut(u, d, a, [R] * 3, 2 if WD else 4)
        if (g[48:-48, 48:-48, 48:-48] > 0).mean() < .7: return "mostly outside the scan", say
        at0 = (R - N * st) / 2 - (1 - st) / 2
        if WD:
            for k in USE: x = CORN[k]; g[x[0]:x[0] + W, x[1]:x[1] + W, x[2]:x[2] + W].tofile(d + f"/m{k}.u8")
            v3(*[f"{d}/m{k}.u8 {W} {W} {W} {d}/c{k or ''} --minfg 0 --pack 0" for k in USE]); t1 = time.time(); c = three(g.astype("f4"), [lin(at0 + st * (4 * np.arange(C) + 1.5), R, True)] * 3); *_, sharp, fit = label(d, st, c > otsu(c), use=USE)   # the cells read straight from the scan: good enough to see whether the tiles fit
            if fit < FIT: say["fit"] = round(fit, 2); return "the tiles do not fit one another", say
            if sharp < .42: say |= dict(fit=round(fit, 2), sharp=round(sharp, 2)); return "the band does not lie on whole turns", say
        else: g.tofile(d + "/g.u8"); g[48:240, 48:240, 48:240].tofile(d + "/m.u8"); v3(f"{d}/g.u8 {R} {R} {R} {d}/v --overlap 96 --minfg 0 --pack 0", f"{d}/m.u8 {W} {W} {W} {d}/c --minfg 0 --pack 0"); t1 = time.time()
        if WD and lv and i % 2:   # the scan's own voxels of 2.4 um
            u0 = um / q; f = UM / u0; at_ = lo + f / 2 - .5; b0 = np.floor(at_).astype(int) - 2; V = enlarge(cut(u[:-1] + "0", d + "/fine", b0, [int(np.ceil(N * f)) + 6] * 3, 3), list(at_ - b0), f, N); say["own"] = 1
        else: V = enlarge(g, [at0] * 3, st, N)
        c = V.reshape(C, 4, C, 4, C, 4).mean((1, 3, 5), dtype="f4"); thr = otsu(c); pap = c > thr; T, n, ag, sharp, fit = label(d, st, pap, use=USE); has = c >= 1; NT = 0 if WD else 1
        see = has & (n > NT) & (ag >= .75 * n); wide = see.copy()
        for x in range(3): e = np.abs(np.diff(T, axis=x)) > .45; s0 = [slice(None)] * 3; s0[x] = slice(0, -1); see[tuple(s0)] &= ~e
        G = np.stack(np.gradient(T), -1); L = np.linalg.norm(G, axis=-1); see &= (L > 1e-3) & (L < .35) & (np.abs(T - np.rint(T)) <= CL); k = float((see & pap).sum() / max(pap.sum(), 1)); tr = np.percentile(T[see], [1, 99]) if see.any() else [0, 0]; say |= dict(known=round(k, 3), agree=round(float((wide & pap).sum() / max((pap & has).sum(), 1)), 3), turns=round(float(tr[1] - tr[0]), 1), sharp=round(sharp, 2), fit=round(fit, 2))
        if fit < FIT: return "the nine tiles do not fit one another", say
        if sharp < .5: return "the band does not lie on whole turns", say
        if k < .15 or tr[1] - tr[0] < 1.5: return "too little known", say
        b = f"{d}/box"; os.makedirs(b); ph = np.where(see, T, np.nan).astype("<f4"); nv = np.where(see[..., None], np.rint(127 * G / np.maximum(L, 1e-6)[..., None]), 0).astype("i1"); V.tofile(b + "/ct.u8"); ph.tofile(b + "/ph.f32"); ph.tofile(b + "/T.f32"); nv.tofile(b + "/n.i8"); (pap * 1).astype("u1").tofile(b + "/m.u8")
        (see * np.clip(255. * ag / np.maximum(n, 1), 0, 255)).astype("u1").tofile(b + "/see.u8"); open(b + "/box.txt", "w").write(f"um 2.4\norg 0 0 0\nn {N} {N} {N}\ncell 4\nreal {s}/{scan} ash level {lv}\nat {lo[0]:.1f} {lo[1]:.1f} {lo[2]:.1f}\nstep {st * q:.5f}\nplace v3 {s}\nseed 0\n")
        if o == "keep": return b, say
        f = f"{o}/{s}-{scan.split('-')[0]}-{i:03d}"; subprocess.run([PK, b, d + "/b.syn", "--q", "1", "--threads", "3"], check=True, stdout=subprocess.DEVNULL); shutil.move(d + "/b.syn", f + ".part"); os.rename(f + ".part", f + ".syn"); say["s"] = [round(t1 - t0, 1), round(time.time() - t1, 1)]; return "used", say
    finally:
        if o != "keep": shutil.rmtree(d, ignore_errors=True)
HELD = {}
def mean(m, w):   # over a box of w, the nearest odd number of voxels; whole planes added up (a running sum down the first axis of 40 million places takes half a minute)
    m = m.astype("f4")
    for x in range(3):
        h = max(0, int(round((w[x] - 1) / 2))); n = m.shape[x]; c = np.pad(m, [(h, h) if a == x else (0, 0) for a in range(3)]); m = np.zeros_like(m)
        for i in range(2 * h + 1): m += c[tuple(slice(i, i + n) if a == x else slice(None) for a in range(3))]
        m /= 2 * h + 1
    return m
def look(sc):   # where the scan's mask is, at a 32nd of the size or what there is next to it: for each of its planes the places and how far they lie from the middle
    s, scan, lv, um = sc; u = ct.ASH + f"{s}/volumes/{scan}.zarr/"; d = tempfile.mkdtemp(dir="/dev/shm/v3box"); sh = ct.meta(u + str(lv), d + "/a")[0]; l5 = next(l for l in (lv + 5, lv + 4, lv + 3) if ct.fetch(u + f"{l}/zarr.json")); e = ct.meta(u + str(l5), d + "/b")[0]; m = cut(u + str(l5), d, [0, 0, 0], e); shutil.rmtree(d); k = np.array(sh) / np.array(e); Z = []; h = max(1, int(.28 / (um * k[0] / 1000) + .5)) if WD else 1
    if h > 1: x = np.array(m.shape) // h; m = m[:x[0] * h, :x[1] * h, :x[2] * h].reshape(x[0], h, x[1], h, x[2], h).mean((1, 3, 5), dtype="f4"); k = k * h   # (a map of about .28 mm is enough)
    if WD:   # a place counts where three quarters of the cube v3 sees are scan; the most solid fifth by the mean grey of the cube of 1.54 mm
        m = np.where((mean(m > 0, W / k) >= .75) & (mean(m > 0, R / k) >= .5), np.maximum(mean(m, N * UM / um / k), 1e-3), 0); top = np.quantile(m[m > 0], .8)
    else: m = m > 0; top = 1
    for z in range(len(m)):
        y, x = np.nonzero(m[z]); Z.append((y, x, np.hypot(y - y.mean(), x - x.mean()) if len(y) else np.zeros(0), m[z][y, x] >= top))
    ok = [z for z in range(len(m)) if len(Z[z][0]) > 30]; print(s, scan.split("-")[0], "voxels", sh, "planes with papyrus", len(ok), "of", len(m), flush=True); return sh, m, k, Z, np.array([z for z in range(len(m)) if Z[z][3].any()], int)
def told(ck):   # is this net told the way outwards?
    p = os.path.join(os.path.dirname(ck), "net.txt"); return os.path.exists(p) and "\nout 1" in open(p).read()
def bynet(b, d, n, ck):   # (a folder of its own: tiles that lie there already are not read again) our net at the middle of a box, its window of 512 from the box's own picture -> its turn at each cell of 4 voxels, [128]^3
    open(d + "/at", "w").write(f"{n // 2} {n // 2} {n // 2}\n"); shutil.rmtree(d + "/n", ignore_errors=True); os.makedirs(d + "/n"); q = subprocess.run([os.environ["SYNTH"] + "/out/bignet", "tiles", ck, b + "/ct.u8", *[str(n)] * 3, d + "/n", "--side", "512", "--um", "2.4", "--cells", "4", "--at", d + "/at", "--tile", "512", "--minfg", "0", *([x for l in open(b + "/box.txt") if l.startswith("axis ") for x in ("--axis", ",".join(l.split()[1:5]))] if told(ck) else [])], capture_output=True, text=True)
    if q.returncode: raise SystemExit(q.stdout[-400:] + q.stderr[-600:])
    return np.fromfile(d + "/n/t0000000.bin", "u1")[:2 * 128 ** 3].view("<i2").reshape(128, 128, 128).astype("f4") / 2048
def check(lst, wsm, ck):
    nets = dict(x.split("=") for x in opt("--net", "").split(",") if x)   # NAME=CKPT,..: our nets beside it, all on the same pairs, the middle 1.23 mm
    os.makedirs("/dev/shm/v3box", exist_ok=True); v3 = V3(wsm, ck); A = {}
    for b in open(lst).read().split():
        t = dict(l.split(" ", 1) for l in open(b + "/box.txt").read().splitlines() if " " in l); s, scan = t["real"].split()[0].split("/"); at, k = np.array([float(x) for x in t["at"].split()]), float(t["step"]); n = int(t["n"].split()[0]); u0 = UM / k; lv = max(0, round(np.log2(9 / u0))); q = 2 ** lv; st = UM / (u0 * q)
        a = np.round((at + n / 2 * k) / q - R / 2).astype(int); d = tempfile.mkdtemp(dir="/dev/shm/v3box"); g = cut(ct.ASH + f"{s}/volumes/{scan.replace('.zarr', '')}.zarr/{lv}", d, a, [R] * 3); g.tofile(d + "/g.u8"); g[48:240, 48:240, 48:240].tofile(d + "/m.u8"); v3(f"{d}/g.u8 {R} {R} {R} {d}/v --overlap 96 --minfg 0 --pack 0", f"{d}/m.u8 {W} {W} {W} {d}/c --minfg 0 --pack 0")
        at0 = (R - N * st) / 2 - (1 - st) / 2; V = enlarge(g, [at0] * 3, st, N); c = V.reshape(C, 4, C, 4, C, 4).mean((1, 3, 5), dtype="f4"); pap = c > otsu(c); m = n // 4; X = [np.clip(np.rint((((a[i] + at0 + st * (4 * np.arange(C) + 1.5)) * q - at[i]) / k - 1.5) / 4).astype(int), 0, m - 1) for i in range(3)]; get = lambda f, ty: np.fromfile(f"{b}/{f}", ty).reshape(m, m, m)[np.ix_(*X)]; ph, se = get("ph.f32", "<f4"), get("see.u8", "u1")
        for who in ("alone", "agreed", "three", *nets):
            ok = (se > 31) & np.isfinite(ph) & pap
            if nets: I = [(x >= m // 2 - 64) & (x < m // 2 + 64) for x in X]; ok &= I[0][:, None, None] & I[1][:, None] & I[2]
            if who in nets: T = bynet(b, d, n, nets[who])[np.ix_(*[np.clip(x - m // 2 + 64, 0, 127) for x in X])]
            else: T, nn, ag, sharp, fit = label(d, st, pap, who == "alone", (0, 1, 8) if who == "three" else range(9))   # three: as --wide reads
            if who in ("agreed", "three"): ok &= (nn > (who == "agreed")) & (ag >= .75 * nn)
            if who == "alone": al = ok
            o = []
            for h in (12, 32, 64):
                w = [0, 0, 0]
                for x in range(3):
                    f, l = [slice(None)] * 3, [slice(None)] * 3; f[x], l[x] = slice(h, None), slice(0, -h); f, l = tuple(f), tuple(l); e = ok[f] & ok[l]; D1, D2 = (T[f] - T[l])[e], (ph[f] - ph[l])[e]; w[0] += int((np.abs(D1 - D2) > .5).sum()); w[1] += int((np.abs(D1 + D2) > .5).sum()); w[2] += int(e.sum())
                o.append((min(w[:2]) / max(w[2], 1), w[2]))
            A.setdefault((s, who), []).append(o + [ok.sum() / max(al.sum(), 1)]); print(f"{b.split('/')[-1]:22s} {who:7s}", *(f"{h}: {v:.3f}" for h, (v, _) in zip((12, 32, 64), o)), f"of the known papyrus {ok.sum() / max(al.sum(), 1):.2f} fit {fit:.2f} sharp {sharp:.2f}", flush=True)
        shutil.rmtree(d)
    for who in ("alone", "agreed", "three", *nets):
        print("mean of the scrolls", who, *(f"{h}: {np.mean([np.mean([o[i][0] for o in v if o[i][1] > 1000] or [np.nan]) for (s, w), v in A.items() if w == who]):.3f}" for i, h in enumerate((12, 32, 64))), f"kept {np.mean([np.mean([o[3] for o in v]) for (s, w), v in A.items() if w == who]):.2f}")
    v3.q.stdin.close(); v3.q.wait()
def lines(*D):   # list DIR ..: the boxes made so far, a line each for bignet --mix; a box whose tiles fit better stands there more often, once at a fit of .8 to three times at 1
    n = {}
    for d in D:
        fit = {}
        for l in open(d + "/log.tsv"):
            t = l.rstrip("\n").split("\t")
            if t[5] == "used": fit[f"{t[1]}-{t[2]}-{int(t[3]):03d}.syn"] = (t[1], json.loads(t[6])["fit"])
        for f in sorted(os.listdir(d)):
            if f in fit: s, q = fit[f]; n[s] = n.get(s, 0) + 1; print("\n".join([f"{d}/{f}"] * (1 + round((q - FIT) / (1 - FIT) * 2))))
    print(sum(n.values()), "boxes of", len(n), "scrolls:", " ".join(f"{s} {k}" for s, k in sorted(n.items())), file=sys.stderr)
def main():
    if sys.argv[1] == "check": return check(*sys.argv[2:5])
    if sys.argv[1] == "list": return lines(*sys.argv[2:])
    out, wsm, ck = sys.argv[1:4]; os.makedirs(out, exist_ok=True); os.makedirs("/dev/shm/v3box", exist_ok=True); D = os.environ.get("D", "/data/wind"); n, th = opt("--n", 30), opt("--threads", 6); only = opt("--only", "").split(",") if "--only" in sys.argv else None; S = [s for s in SCANS + WIDE * bool(WD) if not only or s[0] in only]; pa, pn = map(int, opt("--part", "0/1").split("/"))
    stream.joinmaps(stream.MAPS, json.load(open(D + "/maps.json"))); HELD.update(stream.kept(D + "/held.tsv")); assert not [s for s in S if stream.F.scroll("v3", s[0]) or stream.F.scroll("wind", s[0]) or stream.F.scans.get(s[1].split("-")[0]) != s[0]]
    v3 = V3(wsm, ck); per = {}; [per.setdefault(s[0], []).append(s) for s in S]; lock = threading.Lock(); t0 = time.time(); got = 0
    def known(sc):   # the map of a scan's places is made once for all processes and starts
        f = f"{out}/{sc[1].split('-')[0]}.map"
        if WD and os.path.exists(f): return pickle.load(open(f, "rb"))
        q = look(sc)
        if WD: pickle.dump(q, open(f"{f}.{os.getpid()}", "wb")); os.replace(f"{f}.{os.getpid()}", f)
        return q
    with ThreadPoolExecutor(8) as e: I = dict(zip([s[:2] for s in S], e.map(known, S)))
    def one(j):
        nonlocal got
        i, sc = j; f = f"{out}/{sc[0]}-{sc[1].split('-')[0]}-{i:03d}.syn"; r = np.random.default_rng([opt("--seed", 1), i, int(sc[1].split("-")[0]) % 2 ** 31])
        for t in range(40):
            if os.path.exists(f) or os.path.exists(out + "/stop"): return
            try: why, say = box(out, v3, sc, i, r, I[sc[:2]])
            except Exception as x: why, say = "failed: " + repr(x)[:200], {}
            with lock: open(out + "/log.tsv", "a").write("\t".join([str(int(time.time())), sc[0], sc[1].split("-")[0], str(i), str(t), why, json.dumps(say)]) + "\n")
            if why == "used":
                with lock: got += 1; got % 10 or print(f"{got} boxes in {time.time() - t0:.0f} s, v3 {v3.t:.0f} s", flush=True)
                return
    J = [(i, s) for i in range(n) for L in per.values() if not WD or i < n * WT.get(L[0][0], 1) for k, s in enumerate(L) if (i // 3 if WD else i) % len(L) == k]; J = J[pa::pn]   # (every scroll gives its first before any gives its second; two scans of a scroll share its places)
    with ThreadPoolExecutor(th) as e: list(e.map(one, J))
    v3.q.stdin.close(); v3.q.wait(); print(f"{got} boxes, {time.time() - t0:.0f} s, v3 {v3.t:.0f} s of them", flush=True)
if __name__ == "__main__": main()
