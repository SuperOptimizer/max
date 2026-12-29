"""atlas.py PLAN DIR LIST      the patches of ATLAS-30K for the flat ink net (docs/flat-ink.md): what the three readers said on both sides (public, community-uploads/forrest/atlas-30k-ink) with the scan's 32 layers, as banks of src/flat2d.c, one a chunk of patches.
atlas.py plan DIR OUT.lst SCROLL=N ..     draws up to N patches of each scroll by lot (DIR/parts of tools/atlas/meta.py, DIR/patches.csv of the publication), in chunks of CHUNK (150) that lie near one another along z; lines `SCROLL-atNN id id ..`
atlas.py cut DIR LINE.. OUT               lines of that list (numbers, or A:B) cut into OUT/SCROLL-atNN.{vc,mz,idx,tsv}. DIR/{xyz,uv} by tools/atlas/xyz.py and uv.py. A piece: 640 x 640, one side of a patch; pos as the corpus' normal points, neg from behind (the layers turned, the picture not mirrored).
Left out: patches that `forbid.both` bars for ink, 2.5 mm round them; scrolls kept out whole are simply not to be named. Mask: 2 on the patch 16 pixels from its rim, 1 nearer, 0 beside it (the scan is there, along the surface carried on). JOBS, LINES, TMPDIR"""
import collections, csv, io, json, os, pickle, shutil, subprocess, sys, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); R = H + "/../.."; sys.path[:0] = [R + "/tools/atlas", R + "/tools"]
import ct, forbid, patch
P, NL, UM = 640, 32, 9.362; PUB = "https://dl.ash2txt.org/community-uploads/forrest/atlas-30k-ink/"; X = ".exe" if os.name == "nt" else ""; CUT, F2 = R + "/out/cut" + X, R + "/out/flat2d" + X; OUT_ = "0841 0009B 1667 0500P2 0172 0846A 0846B Paris4 0306B 0343 0343P 1451 0813 0191 1218 0332 1299".split()
def scan(s): return next(p[:14] for p in s.split("/") if len(p) > 14 and p[:14].isdigit())
def plan(D, out, *A):
    import pyarrow.parquet as pq
    T = [t for i in range(59) for t in pq.read_table(f"{D}/parts/{i}.parquet").to_pylist()]; F = {r["id"]: r["file"] for r in csv.DictReader(open(D + "/patches.csv"))}; B = forbid.both(); n = int(os.environ.get("CHUNK", "150"))
    with open(out, "w") as f:
        for a in A:
            s, k = a.split("="); assert s not in OUT_, s; no = collections.Counter(); K = []
            for t in T:
                if t["scroll"] != "PHerc" + s or t["id"] not in F: continue
                m = 2500 / t["voxel_um"]; l = 2 ** t["scan_level"]; w = scan(t["scan"]); lo, hi = [np.array(t[q][::-1], float) for q in ("box_min_xyz", "box_max_xyz")]; y = B.ask("ink", t["scroll"], w, (lo - m) * (l if level0(w) else 1), (hi + m) * (l if level0(w) else 1))
                if y: no[y] += 1
                else: K.append(t)
            g = np.random.default_rng(3).permutation(len(K))[:int(k)]; K = sorted((K[i] for i in g), key=lambda t: t["centre_xyz"][2]); print(f"{s}: {len(K)} patches, {sum(t['area_cm2'] for t in K):.0f} cm2, left out {dict(no)}", flush=True)
            for i in range(0, len(K), n): f.write(f"{s}-at{i // n:02d} " + " ".join(t["id"] for t in K[i:i + n]) + "\n")
def level0(w):
    """the bars are in the voxels of the level that data/reserved.tsv names"""
    return next((r["level"] == "0" for r in forbid.rows(R + "/data/reserved.tsv") if r["scan"] == w), True)
def fitted(a):
    t, w, D, c = a; p = patch.Patch(patch.Store(D + "/xyz")(t["file"], t["row"]), t["voxel_um"]); pickle.dump(p, open(f"{w}/{t['file']}_{t['row']}.p", "wb"), 4); return patch.chunks(p.places(far=20, rim=6), c)
def drawn(a):
    from scipy import ndimage as ndi
    t, w, D, M = a; q, sys.argv = sys.argv, ["xyz", D]; from uv import Flat; sys.argv = q   # (xyz.py reads its folder from the command line)
    p = pickle.load(open(f"{w}/{t['file']}_{t['row']}.p", "rb")); L, _ = p.cut(CUT, w + "/plain", L=16); h, v = L.shape[1:]; q, _, W, Ht = Flat(D + "/uv")(t["file"], t["row"]); assert (W, Ht) == (M["width"], M["height"]), t["id"]
    y, x = np.meshgrid(np.arange(p.y0, p.y1), np.arange(p.x0, p.x1), indexing="ij"); k = np.zeros((h, v), bool); a, b = np.s_[-p.y0:-p.y0 + p.H, -p.x0:-p.x0 + p.W]; k[a, b] = p.ok; ok = (q >= 0).all(0); c = [np.clip(y / p.px, 0, q.shape[1] - 1), np.clip(x / p.px, 0, q.shape[2] - 1)]
    s = ndi.map_coordinates(ok.astype("f4"), c, order=1) > .999; u = [np.rint(ndi.map_coordinates(q[i], c, order=1) - .5).astype(int).clip(0, n - 1) for i, n in ((1, Ht), (0, W))]; k &= s; O = []
    cy, cx = max(0, (h - P) // 2), max(0, (v - P) // 2); hh, vv = min(h, P), min(v, P)
    for side, z in (("pos", L), ("neg", L[::-1])):
        m = np.zeros((5, h, v), "u1")
        for i, n in enumerate(("v3_", "v4_", "st_")): m[i] = np.where(k, np.frombuffer(M[n + side], "u1").reshape(Ht, W)[u[0], u[1]], 0)
        g = (m[:3] > 0).all(0) & (z[16] > 0); d = ndi.distance_transform_edt(np.pad(g, 1))[1:-1, 1:-1]; m[3] = np.where(g, np.where(d >= 16, 2, 1), 0); A = np.zeros((P, P, NL), "u1"); B = np.zeros((5, P, P), "u1"); A[:hh, :vv] = z[:NL].transpose(1, 2, 0)[cy:cy + hh, cx:cx + vv]; A[..., :3] = 0; A[..., -3:] = 0; B[:, :hh, :vv] = m[:, cy:cy + hh, cx:cx + vv]
        e = B[3] > 0; O.append((A.tobytes(), B.tobytes(), e.sum() * (UM * 1e-4) ** 2, float(((B[:3].astype("f4").sum(0) - 3) / 762 > .5)[e].mean()) if e.any() else 0.))
    return O
def cut(D, *a):
    import pyarrow.parquet as pq
    out = a[-1]; os.makedirs(out, exist_ok=True); L = [l.split() for l in open(D + "/plan.lst")]; J = int(os.environ.get("JOBS", "4")); T = {}
    for i in range(59):
        for t in pq.read_table(f"{D}/parts/{i}.parquet").to_pylist(): T[t["id"]] = t
    F = {r["id"]: r["file"] for r in csv.DictReader(open(D + "/patches.csv"))}
    for l in [L[i] for x in a[:-1] for i in (range(*map(int, x.split(":"))) if ":" in x else [int(x)]) if i < len(L)]:
        o = f"{out}/{l[0]}"; t0 = time.time()
        if os.path.exists(o + ".idx"): continue
        K = [T[i] for i in l[1:]]; w = os.path.join(os.environ.get("TMPDIR", "."), "at-" + l[0]); shutil.rmtree(w, True); os.makedirs(w); G = collections.defaultdict(list); [G[(t["scan"], F[t["id"]])].append(t) for t in K]; by = collections.defaultdict(list); [by[t["scan"]].append(t) for t in K]; M = {}
        for f in sorted({F[t["id"]] for t in K}):
            q = pq.read_table(io.BytesIO(ct.fetch(PUB + f)), columns="id width height v3_pos v4_pos st_pos v3_neg v4_neg st_neg".split(), filters=[("id", "in", l[1:])]); M |= {r["id"]: r for r in q.to_pylist()}
        z = subprocess.Popen([F2, "pack", o + ".t", str(P), str(P)], stdin=subprocess.PIPE); rows = []; mb = ct.GOT[1]
        with ProcessPoolExecutor(J) as ex:
            for s, q in by.items():
                u = ct.url(s); shutil.rmtree(w + "/ct", True); shutil.rmtree(w + "/plain", True); ct.meta(u, w + "/ct"); c = json.load(open(w + "/ct/zarr.json"))["chunk_grid"]["configuration"]["chunk_shape"][0]
                C = np.unique(np.concatenate(list(ex.map(fitted, [(t, w, D, c) for t in q], chunksize=2))), axis=0); ct.get(u, w + "/ct", C, threads=int(os.environ.get("LINES", "24"))); list(ex.map(ct.plain, ct.blocks(w + "/ct", w + "/plain", C)))
                for t, O in zip(q, ex.map(drawn, [(t, w, D, M[t["id"]]) for t in q])):
                    for side, (v, m, cm, ink) in zip("pn", O): z.stdin.write(v); z.stdin.write(m); rows.append((0, 0, *[int(e) for e in t["centre_xyz"][::-1]], "%.4f" % cm, "%.4f" % ink, "0.00", t["id"], side))
        z.stdin.close(); assert not z.wait(); open(o + ".tsv", "w", newline="\n").write("top\tleft\tz\ty\tx\tcm2\tink\tdark\tid\tside\n" + "".join("\t".join(map(str, r)) + "\n" for r in rows)); [os.replace(f"{o}.t.{e}", f"{o}.{e}") for e in ("vc", "mz", "idx")]; shutil.rmtree(w)
        cm = np.array([[float(r[5]), float(r[6])] for r in rows]); print(f"{l[0]}: {len(K)} patches, both sides, {cm[:, 0].sum():.0f} cm2, ink {100 * (cm[:, 0] * cm[:, 1]).sum() / cm[:, 0].sum():.1f} %; {(ct.GOT[1] - mb) / 1e6:.0f} MB in, bank {sum(os.path.getsize(f'{o}.{e}') for e in ('vc', 'mz')) / 1e6:.0f} MB, {time.time() - t0:.0f} s", flush=True)
if __name__ == "__main__": (plan if sys.argv[1] == "plan" else cut)(*sys.argv[2:])
