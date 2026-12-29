"""cut.py SCROLL MAPS OUT BOX..     ground for the flat ink net (docs/flat-ink.md): the pieces of whole boxes of one of our unwraps, cut out of the scan, with what the three readers said there, as a bank of src/flat2d.c.
cut.py ask SCROLL MAPS BOX..        only: how much of each box is free (nothing but the box's own small file is fetched)
MAPS: the unwrap's folder of maps on ash2txt, PHercNNNN/representations/predictions/ink/reader-v3-v4-studio-UNWRAP (boxes/BOX.npz, maps/BOX-NN.parquet). BOX without the scroll's name. OUT/NNNN-BOX.{vc,mz,idx}, .tsv (a line a piece: row, column on the strip in pixels of 9.362 um, z y x of its middle, cm2, share over .5).
A piece: 640 x 640 pixels of 9.362 um (the readers' own ground of a piece of theirs), 32 layers along the normal, papyrus first, the strip at layer 16, so the 17 the readers read are 8 .. 24.
Left out whole, before the scan is asked for: every piece with a node within 2.5 mm of a place that data/forbidden.tsv, data/heldout-ink.tsv, data/scribble-judges.tsv, data/scribble-bands.tsv, the unwrap's own never-train.tsv and flat-slips.tsv, or the bench of docs/ink-gen.md (its scored cells, carried over by tools/wind/maps-measured.json) names, on a painted piece that is kept for the score (data/painted-held.tsv), or above the prize's bar.
Mask 0, so nothing is taught: where the readers gave nothing, where labels must stay unknown (strip.py), and where their mean is over .45 across 4 mm (dark patches, no writing: dense.py's rule).
LAB=DIR.zarr UNIT=its name in the bench: labels drawn in this or another scan of the scroll (chunks of 128^3; missing ones say nothing; ONLY=1: the bench's cells alone): only pieces with some of them, and the eight round each; the face's labels (the most of 7 layers) go into the bank's hand layer and into OUT/NNNN-BOX.hand. ROWS=A:B: those between these rows of nodes.
PIECE=768 (a multiple of 128): larger pieces that lie over one another (a scan of 9.6 um: they stand 656 pixels apart), for reading a place or a strip whole, never for teaching. NOLEARN=1: ground for judging nets (a scroll that is left out): only the bar is asked. BARE=1 (with NOLEARN=1): a strip no reader has read yet: no maps are fetched, every place with ground is to be read (tools/flat/quick.py). PICK=N: at most N pieces of a box, drawn by lot. ENOUGH=CM2: no further box once so much ground is there (the banks that lie in OUT count); a box with under 50 cm2 free is passed over. Everything fetched goes through tools/rent/wire.py and is deleted when the box is done. JOBS (4), TMPDIR. THIN (3): so many outermost layers on either side are left empty (a fifth less disk)."""
import csv, glob, http.client, io, json, os, re, shutil, subprocess, sys, time, urllib.request
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); R = H + "/../.."; sys.path[:0] = [R + "/tools/atlas", R + "/tools", R + "/tools/rent"]
import ct, forbid, patch, strip
OWN = {"0125": dict(top=13188., leave=(205., 228.))}   # what stands in no table: PHerc0125's test slab below the bar, and the crust at 205 to 228 cm from the core that all three readers mark
A = ct.ASH; X = ".exe" if os.name == "nt" else ""; CUT, F2 = R + "/out/cut" + X, R + "/out/flat2d" + X; UM = 9.362; P, NL = int(os.environ.get("PIECE", "640")), 32
BARE = os.environ.get("BARE") == "1"; assert not BARE or os.environ.get("NOLEARN") == "1", "BARE is for reading, never for teaching"
BENCH = os.environ.get("FLATBENCH", "") if BARE else os.environ["FLATBENCH"]   # the bench's units.json and UNIT-va.json (its scored cells)
if os.environ.get("NOWIRE") != "1":
    import wire
    _ask = ct.ask
    def ask(u, h): c, b = _ask(u, h); wire.take(len(b)); return c, b
    ct.ask = ask
def fetch(u): return ct.fetch(u)
def rows(b): return [dict(zip(L[0], l)) for L in [[l.split("\t") for l in b.decode().splitlines() if l and l[0] != "#"]] if L for l in L[1:]]
def tsv(f): return rows(open(f, "rb").read())
class Holds:
    """boxes z y x z y x in the scan's voxels, 2.5 mm round them in it"""
    def __init__(s, n, maps, scan, um):
        s.n, s.scan, s.um, s.m = "PHerc" + n, scan, um, 2500 / um; s.learn = os.environ.get("NOLEARN") != "1"; s.F = forbid.both(); un = maps.rstrip("/").split("studio-")[1]; B = []; s.why = {}
        if s.learn:
            for f in ("never-train.tsv", "flat-slips.tsv"):
                b = fetch(A + f"PHerc{n}/segments/{un}/{f}"); b = b if b and b"\t" in b else None
                for w in rows(b) if b else []:
                    if f[0] == "f" or "ink" in w["not_for"]: B.append([float(w[k]) for k in ("z0", "y0", "x0", "z1", "y1", "x1")])
            for w in tsv(R + "/data/scribble-judges.tsv"):
                if w["scroll"] == s.n: assert w["scan"] == scan, "a judge on another scan"; B.append([float(w[k]) for k in ("z0", "y0", "x0", "z1", "y1", "x1")])
            U = json.load(open(BENCH + "/units.json")); M = json.load(open(R + "/tools/wind/maps-measured.json")).get(s.n, {})
            for u, w in U.items():
                if w["scan"].split("/")[0] != s.n: continue
                o = w["scan"].split("/")[2][:14]; m = np.array(M[o][scan]) if o != scan else np.eye(3, 4)
                for c in json.load(open(f"{BENCH}/{u}-va.json")): q = np.array([[c[0] + a, c[1] + b, c[2] + d] for a in (0, 1) for b in (0, 1) for d in (0, 1)]) * 128. @ m[:, :3].T + m[:, 3]; B.append([*q.min(0), *q.max(0)])
            for w in tsv(R + "/data/scribble-bands.tsv"):   # (whole bands of height where a person's lines are to judge the nets)
                if w["scroll"] == s.n: assert w["scan"] == scan, "a band on another scan"; B.append([float(w["z0"]), -1e9, -1e9, float(w["z1"]), 1e9, 1e9])
            if os.path.exists(f := R + f"/data/dense-hold-{n}.json"): B += [[float(v) for v in b] for b in json.load(open(f))]
        s.own = OWN.get(n, {}) if s.learn else {}; s.B = np.array(B, float).reshape(-1, 6); s.paint = [tuple(int(v) for v in l.split("\t")[0].split("-")[1:3]) for l in open(R + "/data/painted-held.tsv", encoding="utf8") if l.startswith(s.n + "-")]
        s.mid = (0., 0.); r = [w for w in tsv(R + "/data/reserved.tsv") if w["scan"][:14] == scan]; assert r, f"data/reserved.tsv does not know the scan {scan}"; s.bar = float(r[0]["first_barred_z"]) if r[0]["first_barred_z"] != "none" else np.inf
    def no(s, x, top, left):
        """x: the piece's nodes, voxels. Why the piece may not be used, or None"""
        x = x[np.isfinite(x).all(1)]
        if not len(x): return "no ground"
        if x[:, 0].max() + 40 >= s.bar: return "the bar"
        if not s.learn: return None
        if x[:, 0].max() + s.m >= s.own.get("top", np.inf): return "a test slab"
        a, b = s.own.get("leave", (1e9, 1e9)); c = UM * 1e-4
        if (left + P) * c > a and left * c < b: return "a crust that reads as ink"
        if s.F.ask("ink", s.n, s.scan, x.min(0) - s.m, x.max(0) + s.m):   # (the piece's box is asked first, then its nodes, a patch of 8 x 8 at a time)
            for a in np.array_split(x, max(1, len(x) // 64)):
                if y := s.F.ask("ink", s.n, s.scan, a.min(0) - s.m, a.max(0) + s.m): return y
        if len(s.B):
            q = s.B[((s.B[:, :3] < x.max(0) + s.m) & (s.B[:, 3:] > x.min(0) - s.m)).all(1)]
            for b in q:
                if ((x > b[:3] - s.m) & (x < b[3:] + s.m)).all(1).any(): return "a judge's place or the unwrap's own list"
        if any(top < a + 1536 and top + P > a and left < b + 1536 and left + P > b for a, b in s.paint): return "a painted piece"
def ct_mid(S, D): m = json.loads(fetch(ct.url(S["scan"]) + "/zarr.json")); return m["shape"][1] / 2., m["shape"][2] / 2.
def rect(t, um): r, c = divmod(t["row"], 1000000); px = 2 * um / UM; o = (int((strip.N - 1) * 4 * px) + 1 - P) // 2; n = int(((strip.N - 1) * 4 + 1) * px); o = (n - P) // 2; return round(r * 4 * px) + o, round(c * 4 * px) + o, o
class Lab:
    """labels in the scan's own voxels, chunk by chunk"""
    def __init__(s, d): s.d = d; s.z = json.load(open(d + "/.zarray")); assert s.z["chunks"] == [128] * 3 and s.z["order"] == "C"; s.c = {}
    def of(s, n, scan, unit):   # (labels drawn in another scan of the scroll: tools/wind/maps-measured.json carries the places over; ONLY=1: the bench's own cells and nothing beside them)
        o = json.load(open(BENCH + "/units.json"))[unit]; assert o["lab"] in s.d; o = o["scan"].split("/")[2][:14]; s.m = None if o == scan else np.linalg.inv(np.vstack([json.load(open(R + "/tools/wind/maps-measured.json"))["PHerc" + n][o][scan], [0, 0, 0, 1]])); s.only = {tuple(c) for c in json.load(open(f"{BENCH}/{unit}-va.json"))} if os.environ.get("ONLY") == "1" else None; return s
    def at(s, q):
        """q [.., 3] places: the values of the nearest voxels"""
        if s.m is not None: q = q @ s.m[:3, :3].T + s.m[:3, 3]
        q = np.rint(np.where(np.isfinite(q), q, -1e6)).astype(np.int64); k = q >> 7; o = np.zeros(q.shape[:-1], "u1"); u, i = np.unique(k.reshape(-1, 3), axis=0, return_inverse=True); i = i.reshape(o.shape)
        for j, c in enumerate(u):
            c = tuple(int(v) for v in c)
            if min(c) < 0 or s.only is not None and c not in s.only: continue
            if c not in s.c:
                f = s.d + "/%d.%d.%d" % c; s.c[c] = None
                if os.path.exists(f): from numcodecs import get_codec; b = open(f, "rb").read(); s.c[c] = np.frombuffer(get_codec(s.z["compressor"]).decode(b) if s.z["compressor"] else b, "u1").reshape(128, 128, 128)
            if s.c[c] is not None: m = i == j; w = q[m] & 127; o[m] = s.c[c][w[:, 0], w[:, 1], w[:, 2]]
        return o
    def face(s, p, n):
        l = np.stack([s.at(p + n * t) for t in range(-3, 4)]); return np.where((l > 127).any(0), 2, np.where((l == 1).any(0), 1, 0)).astype("u1")
def win(a, o):
    """P x P of a piece's raster from o on; beyond its rim nothing (PIECE=768)"""
    w = np.zeros((*a.shape[:-2], P, P), a.dtype); (y, Y), (x, X) = [(max(o, 0), min(o + P, n)) for n in a.shape[-2:]]; w[..., y - o:Y - o, x - o:X - o] = a[..., y:Y, x:X]; return w
def fitted(a):
    d, t, um = a; S = strip.Strip(d); p = patch.Patch(S(0, t["row"]), um); k, p.lab = S.pixels(t["row"], p.H, p.W, p.px); p.lab &= p.ok & k; import pickle; pickle.dump(p, open(f"{d}/{t['row']}.p", "wb"), 4); return patch.chunks(p.places(), 128)
def drawn(a):
    import pickle; from scipy import ndimage as ndi
    d, t, um, plain, core, m, who = a; p = pickle.load(open(f"{d}/{t['row']}.p", "rb")); L, _ = p.cut(CUT, plain, L=16); o = rect(t, um)[2]; L = win(L[:, -p.y0:, -p.x0:], o)
    if core == "-n": L = L[::-1]
    L = L[:NL].transpose(1, 2, 0).copy(); z = int(os.environ.get("THIN", "3")); L[..., :z] = 0; L[..., NL - z:] = 0; ok = (m[:3] > 0).all(0) & win(p.lab, o) & (L[..., 16] > 0); m = m.copy(); e = ((m[:3].astype("f4").sum(0) - 3) / 762) * ok; c = lambda v: v.reshape(P // 8, 8, P // 8, 8).sum((1, 3)); f = lambda v: ndi.uniform_filter(c(v).astype("f4"), 53, mode="constant"); dark = np.kron(f(e) > .45 * np.maximum(f(ok), 1e-3), np.ones((8, 8), bool)); far = ndi.distance_transform_edt(ok); m[3] = np.where(ok & ~dark, np.where(far >= 16, 2, 1), 0)
    if os.environ.get("LAB"): y, x = np.meshgrid(np.arange(o, o + P), np.arange(o, o + P), indexing="ij"); m[4] = Lab(os.environ["LAB"]).of(*who).face(*p.at(y, x))
    x = strip.Strip(d).cut(*divmod(t["row"], 1000000))[0].reshape(-1, 3) * 2 - .5; g = m[3] > 0
    return np.ascontiguousarray(L).tobytes(), m.tobytes(), (np.nanmean(x, 0), g.sum() * (UM * 1e-4) ** 2, float(e[g].__gt__(.5).mean()) if g.any() else 0., float(dark[ok].mean()) if ok.any() else 0.)
def main():
    a = sys.argv[1:]; asking = a[0] == "ask"; a = a[asking:]; n, maps = a[0], a[1].rstrip("/"); out = None if asking else a[2]; J = int(os.environ.get("JOBS", "4")); H_ = None; E_ = float(os.environ.get("ENOUGH", "1e9")); have = 0.
    if out: have = sum(float(l.split("\t")[5]) for f in glob.glob(f"{out}/{n}-*.tsv") for l in open(f).read().splitlines()[1:])
    for box in a[2 + (not asking):]:
        if have >= E_: print(f"PHerc{n}: {have:.0f} cm2 are enough"); break
        nm = f"PHerc{n}-{box[:24]}"; t0 = time.time(); D = os.path.join(os.environ.get("TMPDIR", "."), f"cut-{n}-{box[:24]}"); shutil.rmtree(D, True); os.makedirs(D)
        if not asking and os.path.exists(f"{out}/{n}-{box}.idx"): print(nm, "is there"); shutil.rmtree(D); continue
        L = []; mb_ = 0
        for x in box.split("+"):
            b = fetch(f"{A}{maps}/boxes/PHerc{n}-{x}.npz")
            if b is None: print(x, "no such box"); continue
            l, S = strip.unbox(b, D); L += l; mb_ += len(b)
        if not L: shutil.rmtree(D); continue
        box = box.split("+")[0]; nm = f"PHerc{n}-{box}"; json.dump(S, open(D + "/strip.json", "w")); scan = S["scan"].rstrip("/").split("/volumes/")[1][:14]; um = S["um"]; H_ = H_ or Holds(n, maps, scan, um); H_.mid = ct_mid(S, D) if H_.mid == (0., 0.) else H_.mid; T = [t for c in L for t in c["t"]]; s = strip.Strip(D); no = {}; K = []; cm = 0; LB = Lab(os.environ["LAB"]).of(n, scan, os.environ["UNIT"]) if os.environ.get("LAB") else None; marked = set()
        for t in T:
            x, g, z = s.cut(*divmod(t["row"], 1000000)); g = s.good(g, z); top, left, _ = rect(t, um); y = H_.no((x * 2. - .5)[::2, ::2].reshape(-1, 3), top, left); 
            if y is None and g.mean() < .15: y = "little ground"
            if y is None and os.environ.get("ROWS"):
                p, q = map(int, os.environ["ROWS"].split(":")); y = None if p <= t["row"] // 1000000 < q else "other rows"
            if y is None and LB is not None:
                w = x[::2, ::2] * 2. - .5
                if (np.stack([LB.at(w + d) for d in np.eye(3)[[0, 0, 1, 1, 2, 2]] * np.array([2, -2] * 3)[:, None]]) > 0).any(0).mean() > .02: marked.add(t["row"])
            if y is None and os.environ.get("COLS"):
                p, q = map(float, os.environ["COLS"].split(":")); y = None if p <= left * UM * 1e-4 and (left + P) * UM * 1e-4 <= q else "other columns"
            if y: no[y] = no.get(y, 0) + 1
            else: K.append(t); cm += g[6:86, 6:86].sum() * (8 * um * 1e-4) ** 2
        if LB is not None:
            near = {r + i * strip.ST * 1000000 + j * strip.ST for r in marked for i in (-1, 0, 1) for j in (-1, 0, 1)}; K = [t for t in K if t["row"] in near]; print(f"{nm}: {len(marked)} pieces with labels, {len(K)} with those beside them")
        N = int(os.environ.get("PICK", "0"))
        if N and len(K) > N: K = [K[i] for i in np.sort(np.random.default_rng(1).permutation(len(K))[:N])]
        print(f"{nm}: {len(T)} pieces, free {len(K)} ({cm:.0f} cm2 before lots), box file {mb_ / 1e6:.1f} MB; left out {no}", flush=True)
        q = [(np.nanmean(np.hypot(*(s.cut(*divmod(t["row"], 1000000))[0][::9, ::9].reshape(-1, 3) * 2 - np.array([0, *H_.mid])).T[1:])), t["row"] % 1000000) for t in T[::7]]; print("   columns and radius go together: %.2f" % np.corrcoef(np.array(q).T)[0, 1])
        if asking or not K or (E_ < 1e9 and cm < 50): shutil.rmtree(D); continue
        import pyarrow.parquet as pq
        F = sorted({c["name"] for c in L}); M = {}; mb = 0; G = {t["row"]: np.zeros((5, P, P), "u1") for t in K}; E = [(t["row"], *rect(t, um)[:2]) for t in K]
        if BARE:
            for g in G.values(): g[:3] = 1
        for f in F if not BARE else ():
            b = fetch(f"{A}{maps}/maps/{f}.parquet")
            if b is None: print("no maps", f); continue
            mb += len(b); q = pq.read_table(io.BytesIO(b), columns=["top", "left", "height", "width", "v3_core", "v4_core", "st_core"])
            for w in q.to_pylist():
                y0, x0, h, v = w["top"], w["left"], w["height"], w["width"]; Z = None
                for r, t, l in E:
                    ya, yb, xa, xb = max(y0, t), min(y0 + h, t + P), max(x0, l), min(x0 + v, l + P)
                    if ya >= yb or xa >= xb: continue
                    if Z is None: Z = np.stack([np.frombuffer(w[k], "u1").reshape(h, v) for k in ("v3_core", "v4_core", "st_core")])
                    d = G[r][:3, ya - t:yb - t, xa - l:xb - l]; e = Z[:, ya - y0:yb - y0, xa - x0:xb - x0]; np.copyto(d, e, where=e > 0)
        z = len(K); K = [t for t in K if (G[t["row"]][:3] > 0).all(0).any()]   # (a strip whose reading is not through has boxes without maps)
        if len(K) < z: print(f"{nm}: {z - len(K)} pieces of {z} without maps")
        if not K: shutil.rmtree(D); continue
        if os.environ.get("BEST"):
            h, v = map(int, os.environ["BEST"].split("x")); at = {}; Q = strip.ST * 1000000; ink = {k: ((g[:3] > 0).all(0).mean(), float(((g[:3].astype("f4").sum(0) - 3) / 762 > .5).mean())) for k, g in G.items()}
            for k in G: w = [k + i * Q + j * strip.ST for i in range(h) for j in range(v)]; at[k] = sum(ink[i][1] for i in w) / len(w) if all(i in ink and ink[i][0] > float(os.environ.get("FULL", ".9")) and ink[i][1] < .15 for i in w) else -1
            k = max(at, key=at.get); w = {k + i * Q + j * strip.ST for i in range(h) for j in range(v)}
            if at[k] < 0: print("no such place"); shutil.rmtree(D); continue
            print(f"the place of {h} x {v} pieces at {divmod(k, 1000000)}: {100 * at[k]:.1f} % ink"); K = [t for t in K if t["row"] in w]
        t1 = time.time(); u = ct.url(S["scan"])
        with ProcessPoolExecutor(J) as ex:
            C = np.unique(np.concatenate(list(ex.map(fitted, [(D, t, um) for t in K], chunksize=2))), axis=0)
            ct.meta(u, D + "/ct"); c = json.load(open(D + "/ct/zarr.json"))["chunk_grid"]["configuration"]["chunk_shape"][0]
            if c == 64: C = np.unique(np.concatenate(list(ex.map(fitted64, [(D, t) for t in K], chunksize=8))), axis=0)
            t2 = time.time(); g0 = ct.GOT[1]; asked, got = ct.get(u, D + "/ct", C, threads=int(os.environ.get("LINES", "6"))); t3 = time.time(); list(ex.map(ct.plain, ct.blocks(D + "/ct", D + "/plain", C))); t4 = time.time()
            os.makedirs(out, exist_ok=True); z = subprocess.Popen([F2, "pack", f"{out}/{n}-{box}.t", str(P), str(P)], stdin=subprocess.PIPE); T_ = []; hand = open(f"{out}/{n}-{box}.hand", "wb") if LB is not None else None
            for t, (v, m, i) in zip(K, ex.map(drawn, [(D, t, um, D + "/plain", S["core"], G[t["row"]], (n, scan, os.environ.get("UNIT", ""))) for t in K])): z.stdin.write(v); z.stdin.write(m); hand and hand.write(m[-P * P:]); T_.append((*rect(t, um)[:2], *np.rint(i[0]).astype(int), "%.4f" % i[1], "%.4f" % i[2], "%.2f" % i[3]))
            z.stdin.close(); hand and hand.close()
            if z.wait(): raise SystemExit("flat2d pack failed")
        open(f"{out}/{n}-{box}.tsv", "w", newline="\n").write("top\tleft\tz\ty\tx\tcm2\tink\tdark\n" + "".join("\t".join(map(str, r)) + "\n" for r in T_)); [os.replace(f"{out}/{n}-{box}.t.{e}", f"{out}/{n}-{box}.{e}") for e in ("vc", "mz", "idx")]; shutil.rmtree(D)
        w = np.array([[float(r[5]), float(r[6]), float(r[7])] for r in T_]); k = w[:, 0]; have += k.sum(); size = sum(os.path.getsize(f"{out}/{n}-{box}.{e}") for e in ("vc", "mz")) / 1e6
        print(f"{nm}: {k.sum():.0f} cm2 taught, ink {100 * (k * w[:, 1]).sum() / max(k.sum(), 1e-6):.1f} %, dark {100 * w[:, 2].mean():.1f} %; maps {mb / 1e6:.0f} MB, scan {(ct.GOT[1] - g0) / 1e6:.0f} MB in {t3 - t2:.0f} s ({got} of {asked} chunks), bank {size:.0f} MB; fits {t2 - t1:.0f} s, unpacked {t4 - t3:.0f} s, all {time.time() - t0:.0f} s", flush=True)
def fitted64(a):
    import pickle; d, t = a; return patch.chunks(pickle.load(open(f"{d}/{t['row']}.p", "rb")).places(), 64)
if __name__ == "__main__": main()
