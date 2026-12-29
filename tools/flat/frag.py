"""frag.py SCROLL UNWRAP N OUT      the sheets of a fragment for the flat ink net (docs/flat-ink.md): N windows of 640 x 640 pixels, drawn by lot from all sheets of UNWRAP that the three readers have read, both faces of each, as banks of src/flat2d.c: OUT/NAME-frNN.{vc,mz,idx,tsv}, CHUNK (120) windows a bank, near one another along z.
SCROLL: PHerc0525, cass94snumero ..; UNWRAP: max-sheets-DATE. On ash2txt, in our folder: segments/UNWRAP/SHEET (tifxyz, a node every 5 voxels) and representations/predictions/ink/reader-v3-v4-studio-UNWRAP (sheets.tsv, maps/*.parquet: v3_fwd .. along the normal d_row x d_col, v3_rev .. against it; or v3_large_y .., the face towards large y).
Which way the layers run was found by Reader V3 anew on single pieces (r .9 with its public map this way, .1 to .6 the other): _fwd is read against d_row x d_col, _rev along it, _large_y towards large y.
Left out: windows of which less than a quarter was read; windows within 2.5 mm of a place that forbid.both bars for ink. Mask: 2 read, 1 near the edge of what was read; 0 not read, or their mean over .45 across 4 mm (dark patches: cut.py's rule). JOBS (4), LINES (24), TMPDIR"""
import collections, io, json, os, pickle, shutil, subprocess, sys, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); R = H + "/../.."; sys.path[:0] = [R + "/tools/atlas", R + "/tools"]
import ct, forbid, patch
P, NL, UM, NETS = 640, 32, 9.362, ("v3_", "v4_", "st_"); X = ".exe" if os.name == "nt" else ""; CUT, F2 = R + "/out/cut" + X, R + "/out/flat2d" + X
def mesh(u):
    import tifffile
    q = np.stack([tifffile.imread(io.BytesIO(ct.fetch(f"{u}/{k}.tif"))) for k in "zyx"], -1).astype("f4"); q[(q <= 0).all(-1) | (q[..., 0] < 0)] = np.nan; return q
def fitted(a):
    """a window's grid, 2 voxels apart, out of the sheet's nodes; its patch, and the scan's pieces it needs"""
    from scipy import ndimage as ndi
    f, um, c = a; g, y0, x0, sy, sx, off = pickle.load(open(f + ".g", "rb")); px = 2 * um / UM; n = int(np.ceil((P + 1) / px)) + 1; e = np.arange(n) * px; y, x = np.meshgrid((y0 + e + off) * sy, (x0 + e + off) * sx, indexing="ij")
    k = np.isfinite(g[..., 0]); v = np.stack([ndi.map_coordinates(np.where(k, g[..., i], 0), [y, x], order=1, mode="constant") for i in range(3)], -1); v[ndi.map_coordinates(k.astype("f4"), [y, x], order=1, mode="constant") < .999] = np.nan
    if np.isfinite(v[..., 0]).mean() < .1: return None
    p = patch.Patch(v, um); pickle.dump(p, open(f + ".p", "wb"), 4); return patch.chunks(p.places(), c)
def drawn(a):
    from scipy import ndimage as ndi
    f, plain = a; p = pickle.load(open(f + ".p", "rb")); L, _ = p.cut(CUT, plain, L=16); L = L[:, -p.y0:-p.y0 + P, -p.x0:-p.x0 + P]; M, faces = pickle.load(open(f + ".m", "rb")); ok = p.ok[:P, :P]; O = []
    up = np.nanmean(p.n[..., 1]) > 0   # (whether the normal points to large y)
    for i, face in enumerate(faces):
        fwd = {"fwd": False, "rev": True, "large_y": up, "small_y": not up}[face]; z = (L if fwd else L[::-1])[:NL].transpose(1, 2, 0).copy(); z[..., :3] = 0; z[..., -3:] = 0
        m = np.zeros((5, P, P), "u1"); m[:3] = M[i]; g = (m[:3] > 0).all(0) & ok & (z[..., 16] > 0); e = ((m[:3].astype("f4").sum(0) - 3) / 762) * g; c = lambda v: v.reshape(P // 8, 8, P // 8, 8).sum((1, 3)); b = lambda v: ndi.uniform_filter(c(v).astype("f4"), 53, mode="constant")
        dark = np.kron(b(e) > .45 * np.maximum(b(g), 1e-3), np.ones((8, 8), bool)); m[3] = np.where(g & ~dark, M[-1], 0); t = m[3] > 0; O.append((z.tobytes(), m.tobytes(), t.sum() * (UM * 1e-4) ** 2, float((e[t] > .5).mean()) if t.any() else 0., float(dark[g].mean()) if g.any() else 0., "+n" if fwd else "-n"))
    return O, np.nanmean(p.s.reshape(-1, 3), 0)
def main(scroll, un, n, out):
    import pyarrow.parquet as pq
    n = int(n); B = f"{ct.ASH}{scroll}/segments/{un}/"; D = f"{ct.ASH}{scroll}/representations/predictions/ink/reader-v3-v4-studio-{un}/"; J = int(os.environ.get("JOBS", "4")); nm = scroll.removeprefix("PHerc"); w = os.path.join(os.environ.get("TMPDIR", "."), "fr-" + nm); shutil.rmtree(w, True); os.makedirs(w); os.makedirs(out, exist_ok=True); t0 = time.time()
    T = [l.split("\t") for l in ct.fetch(D + "sheets.tsv").decode().splitlines()]; T = [dict(zip(T[0], l)) for l in T[1:]]; g = np.random.default_rng(5); W = []
    def maps(f):
        q = pq.ParquetFile(io.BytesIO(ct.fetch(D + "maps/" + f))); return q, [c[3:] for c in q.schema_arrow.names if c.startswith("v3_")]
    F = {f: maps(f) for f in sorted({t["file"] for t in T})}; faces = next(iter(F.values()))[1]; print(scroll, len(T), "sheets, faces", faces, f"{ct.GOT[1] / 1e6:.0f} MB of maps", flush=True)
    E_ = {r["id"]: r["mask"] for q, _ in F.values() for r in q.read(columns=["id", "mask"]).to_pylist()}
    for t in T:
        m = np.frombuffer(E_[t["sheet"]], "u1").reshape(int(t["height"]), int(t["width"])); h, v = m.shape
        a, b = [int(g.integers(0, P)) for _ in "yx"] if min(h, v) > 2 * P else (0, 0)
        for y in range(-a, h, P):
            for x in range(-b, v, P):
                if (q := (m[max(y, 0):y + P, max(x, 0):x + P] > 0).sum() / P ** 2) > .25: W.append((t["sheet"], y, x, q))
    k = g.permutation(len(W))[:n]; print(f"   {len(W)} windows of a quarter read or more, {sum(q[3] for q in W) * (P * UM * 1e-4) ** 2:.0f} cm2; {len(k)} drawn", flush=True); W = [W[i] for i in k]; S = sorted({q[0] for q in W}); T = {t["sheet"]: t for t in T}
    with ThreadPoolExecutor(8) as e: G = dict(zip(S, e.map(lambda s: (mesh(B + s), json.loads(ct.fetch(B + s + "/meta.json"))), S)))
    vol = next(iter(G.values()))[1]["volume"]; um = next(iter(G.values()))[1]["voxel_um"]; assert all(v[1]["volume"] == vol and v[1]["level"] == 0 for v in G.values()); u = ct.ASH + vol + "/0"; scan = vol.split("/volumes/")[1][:14]; bar = forbid.both(); mm = 2500 / um; no = collections.Counter(); K = []
    for i, (s, y, x, q) in enumerate(W):
        z, t = G[s][0], T[s]; h, v = int(t["height"]), int(t["width"])
        if "mesh_rows_a_pixel" in t: sy, sx, off = float(t["mesh_rows_a_pixel"]), float(t["mesh_cols_a_pixel"]), 0.   # (pixel r lies at node r x sy)
        else: sy, sx, off = z.shape[0] / h, z.shape[1] / v, .5
        a, b = max(0, int(y * sy) - 2), max(0, int(x * sx) - 2); c = z[a:int((y + P + 4) * sy) + 4, b:int((x + P + 4) * sx) + 4]; f = c[np.isfinite(c[..., 0])]
        if len(f) < 50: no["no nodes"] += 1; continue
        if r := bar.ask("ink", scroll, scan, f.min(0) - mm, f.max(0) + mm): no[r] += 1; continue
        o = f"{w}/{i}"; pickle.dump((c, y - a / sy, x - b / sx, sy, sx, off), open(o + ".g", "wb"), 4); K.append((float(f[:, 0].mean()), o, s, y, x))
    print("   left out", dict(no), flush=True); K.sort(); M = {}
    for f, (q, _) in F.items():   # (each sheet's maps, cut to its windows)
        for b_ in q.iter_batches(batch_size=1):   # (a sheet at a time: a file is 2 GB unpacked)
            if b_.column("id")[0].as_py() not in S: continue
            r = b_.to_pylist()[0]
            h, v = r["height"], r["width"]; A = None
            for _, o, s, y, x in K:
                if s != r["id"]: continue
                if A is None: A = [np.stack([np.frombuffer(r[c + e], "u1").reshape(h, v) for c in NETS]) for e in faces]; E = np.frombuffer(r["mask"], "u1").reshape(h, v)
                def win(a): z = np.zeros((*a.shape[:-2], P, P), "u1"); b = a[..., max(y, 0):y + P, max(x, 0):x + P]; z[..., max(-y, 0):max(-y, 0) + b.shape[-2], max(-x, 0):max(-x, 0) + b.shape[-1]] = b; return z
                pickle.dump(([win(a) for a in A] + [win(E)], faces), open(o + ".m", "wb"), 4)
    F.clear(); G.clear(); E_.clear(); r = A = E = z = c = f = q = None; import gc, pyarrow; gc.collect(); pyarrow.default_memory_pool().release_unused(); C_ = int(os.environ.get("CHUNK", "120"))
    for i in range(0, len(K), C_):
        o = f"{out}/{nm}-fr{i // C_:02d}"; Q = K[i:i + C_]; t1 = time.time(); g0 = ct.GOT[1]
        if os.path.exists(o + ".idx"): continue
        for d in ("/ct", "/plain"): shutil.rmtree(w + d, True)
        ct.meta(u, w + "/ct"); c = json.load(open(w + "/ct/zarr.json"))["chunk_grid"]["configuration"]["chunk_shape"][0]
        with ProcessPoolExecutor(J) as ex:
            Y = list(ex.map(fitted, [(q[1], um, c) for q in Q], chunksize=2)); Q = [q for q, y in zip(Q, Y) if y is not None]; C = np.unique(np.concatenate([y for y in Y if y is not None]), axis=0); ct.get(u, w + "/ct", C, threads=int(os.environ.get("LINES", "24"))); list(ex.map(ct.plain, ct.blocks(w + "/ct", w + "/plain", C)))
            z = subprocess.Popen([F2, "pack", o + ".t", str(P), str(P)], stdin=subprocess.PIPE); L = []
            for q, (O, at) in zip(Q, ex.map(drawn, [(q[1], w + "/plain") for q in Q])):
                for face, (v, m, cm, ink, dark, d) in zip(faces, O): z.stdin.write(v); z.stdin.write(m); L.append((0, 0, *np.rint(at).astype(int), "%.4f" % cm, "%.4f" % ink, "%.2f" % dark, q[2], face, d, q[3], q[4]))
            z.stdin.close(); assert not z.wait()
        open(o + ".tsv", "w", newline="\n").write("top\tleft\tz\ty\tx\tcm2\tink\tdark\tid\tside\tway\trow\tcol\n" + "".join("\t".join(map(str, r)) + "\n" for r in L)); [os.replace(f"{o}.t.{e}", f"{o}.{e}") for e in ("vc", "mz", "idx")]
        cm = np.array([[float(r[5]), float(r[6]), float(r[7])] for r in L]); print(f"{nm}-fr{i // C_:02d}: {len(Q)} windows, both faces, {cm[:, 0].sum():.0f} cm2 taught, ink {100 * (cm[:, 0] * cm[:, 1]).sum() / max(cm[:, 0].sum(), 1e-6):.1f} %, dark {100 * cm[:, 2].mean():.1f} %; {(ct.GOT[1] - g0) / 1e6:.0f} MB in, bank {sum(os.path.getsize(f'{o}.{e}') for e in ('vc', 'mz')) / 1e6:.0f} MB, {time.time() - t1:.0f} s", flush=True)
    shutil.rmtree(w)
if __name__ == "__main__": main(*sys.argv[1:])
