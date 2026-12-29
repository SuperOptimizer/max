"""prep.py NAME OUT [--segs REGEX] [--dir FOLDER]: a source's surfaces (tools/wind/sources.py) fetched from the bucket, their turns counted and joined to one numbering, and an index of places. Runs on the rented machine, one source at a time, a process a mesh.
OUT/NAME: p000.npy .. [h][w][3] z y x in voxels of the scan's level 0 (NaN: none), g000.npy .. the running turn, growing outwards, tiles.npy, meta.json. A mesh whose points hang together in several pieces gives several surfaces.
How the numbering is joined: in thin slices through the scroll, the points of all surfaces are sorted by angle and radius; two neighbours a sheet's distance apart must be one turn apart, two in one place the same turn. Every such pair votes for the
difference between its two surfaces; the most voted pairs are joined first. What is printed for each joint is the share of its votes that agree, and at the end how many neighbours, all joined, are a turn apart as they should be."""
import http.client, json, os, re, sys, time, urllib.parse, urllib.request, xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.environ.get("SYNTH", os.path.join(H, "../../../synth")) + "/tools"]
import surfs; from sources import SRC, line, allowed; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/.."); import forbid
B = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"; T = 64
def rd(k):
    for t in range(8):
        line()
        try: b = urllib.request.urlopen(B + urllib.parse.quote(k), timeout=120).read(); line(len(b)); return b
        except (OSError, http.client.HTTPException) as e:
            if getattr(e, "code", 0) in (403, 404): raise
            time.sleep(2 ** t)
    raise SystemExit("cannot read " + k)
def ls(prefix, dirs=False):
    tok, F = None, []
    while True:
        q = {"list-type": "2", "prefix": prefix} | ({"delimiter": "/"} if dirs else {}) | ({"continuation-token": tok} if tok else {}); r = ET.fromstring(urllib.request.urlopen(B + "?" + urllib.parse.urlencode(q), timeout=60).read()); n = {"s": r.tag.split("}")[0][1:]}
        F += [c.find("s:Prefix", n).text for c in r.findall("s:CommonPrefixes", n)] if dirs else [c.find("s:Key", n).text for c in r.findall("s:Contents", n)]; t = r.find("s:NextContinuationToken", n)
        if t is None: return F
        tok = t.text
def axisf(A): A = np.asarray(A, float); return lambda z: np.stack([np.interp(z, A[:, 0], A[:, a]) for a in (1, 2)], 1)
def load(k):
    import io, tifffile
    with ThreadPoolExecutor(3) as e: v = list(e.map(lambda a: tifffile.imread(io.BytesIO(rd(f"{k}/{a}.tif"))).astype("f4"), "zyx"))
    P = np.stack(v, -1); P[(P[..., 2] <= 0) | (P[..., 0] < 0) | ~np.isfinite(P).all(-1)] = np.nan; return P
def strip(k):   # one of our own strips, NAME.tar.zst (a file or a link): x, y, z.tif and grade.png (3 trusted, 2 likely, 1 bridged, 0 nothing)
    import io, tarfile, tifffile, zstandard; from PIL import Image
    if k.startswith("http"):
        line()
        for t in range(8):
            try: b = urllib.request.urlopen(urllib.request.Request(k, headers={"User-Agent": "zarr-fetch"}), timeout=300).read(); break
            except (OSError, http.client.HTTPException): time.sleep(2 ** t)
    else: b = open(k, "rb").read()
    F = {}; [F.__setitem__(os.path.basename(m.name), t.extractfile(m).read()) for t in [tarfile.open(fileobj=io.BytesIO(zstandard.ZstdDecompressor().stream_reader(io.BytesIO(b)).read()))] for m in t if m.isfile() and m.name.rsplit(".", 1)[-1] in ("tif", "png")]
    P = np.stack([tifffile.imread(io.BytesIO(F[a + ".tif"])).astype("f4") for a in "zyx"], -1); P[(P < 0).any(-1)] = np.nan; Image.MAX_IMAGE_PIXELS = None; g = np.asarray(Image.open(io.BytesIO(F["grade.png"])))
    assert g.shape == P.shape[:2], (g.shape, P.shape); return P, g
def rawstrip(k):   # a strip as laysheet.py leaves it: NAME.xyz.f4 (z y x in cells of 2 voxels, a voxel's middle at its whole number), .g.u8 the grade, .grit.u8 not to be read, .two.u8 two sheets in one place
    h, w = map(int, open(k.replace(".xyz.f4", ".txt")).read().split()[:2]); u = lambda e: np.fromfile(k.replace("xyz.f4", e + ".u8"), "u1").reshape(h, w); P = np.fromfile(k, "<f4").reshape(h, w, 3) * 2 - .5; P[(P < 0).any(-1)] = np.nan; g = u("g"); g[(u("grit") > 0) | (u("two") > 0)] = 0; return P, g
def fetch(a):
    i, k, d = a
    if ".tar" in k or k.endswith(".f4"): P, g = strip(k) if ".tar" in k else rawstrip(k); np.save(f"{d}/grade{i:03d}.npy", g.astype("u1"))
    else: P = load(k)
    np.save(f"{d}/raw{i:03d}.npy", P); return P.shape, int(np.isfinite(P[..., 0]).sum())
def one(a):   # a mesh -> its pieces: angles followed. Bridged ground carries the count of a strip and is then taken out
    i, d, A, gr = a; P = np.load(f"{d}/raw{i:03d}.npy"); ax = axisf(A); F, L = surfs.follow(surfs.angles(P, ax), True); out = []; c = np.bincount(L[L >= 0]) if (L >= 0).any() else np.zeros(1, int)
    st = float(np.nanmedian(np.linalg.norm(np.diff(P[::7, :4000], axis=1), axis=-1)))
    g_ = f"{d}/grade{i:03d}.npy"; W = None
    if os.path.exists(g_): g0 = np.load(g_); W = np.zeros(g0.shape, "f4"); [W.__setitem__(g0 == int(q), v) for q, v in gr.items()]; P = np.where((W > 0)[..., None], P, np.nan); F = np.where(W > 0, F, np.nan); L = np.where(W > 0, L, -1); os.remove(g_); c = np.bincount(L[L >= 0]) if (L >= 0).any() else c * 0
    for q in np.argsort(-c)[:6]:
        if c[q] < max(2000, .03 * c.max()): break
        m = L == q; y, x = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0)); s = slice(y[0], y[-1] + 1), slice(x[0], x[-1] + 1); p = np.where(m[s][..., None], P[s], np.nan).astype("f4"); f = np.where(m[s], F[s], np.nan)
        n = f"{i:03d}{'abcdef'[len(out)]}"; np.save(f"{d}/p{n}.npy", p); np.save(f"{d}/g{n}.npy", (f / (2 * np.pi)).astype("f4")); W is None or np.save(f"{d}/w{n}.npy", (np.where(m[s], W[s], 0) * 255).astype("u1")); r = surfs.radial(p[::3, ::3], ax); r = np.hypot(r[..., 0], r[..., 1]); g = f[::3, ::3] / (2 * np.pi); ok = np.isfinite(g)
        # the way outwards: along the surface where it runs round more than once
        k = np.polyfit(g[ok], r[ok], 1)[0] if np.ptp(g[ok]) > 1.2 else 0.
        out.append(dict(n=n, mesh=i, points=int(m.sum()), span=float(np.ptp(g[ok])), slope=float(k), sg=surfs.outward(p[::2, ::2], ax), step=st))
    os.remove(f"{d}/raw{i:03d}.npy"); return out
def slices(a):   # thin slices of a surface: slice, angle bin, radius, turn
    d, n, A, Z, half, NB = a; P = np.load(f"{d}/p{n}.npy", mmap_mode="r"); G = np.load(f"{d}/g{n}.npy", mmap_mode="r"); ax = axisf(A); out = []; zr = P[:, ::16, 0]; lo, hi = np.nanmin(np.where(np.isfinite(zr), zr, np.inf), 1), np.nanmax(np.where(np.isfinite(zr), zr, -np.inf), 1)
    for s, z in enumerate(Z):
        y = np.flatnonzero((lo < z + 40 * half) & (hi > z - 40 * half))
        if not len(y): continue
        p, g = np.asarray(P[y[0]:y[-1] + 1]), np.asarray(G[y[0]:y[-1] + 1]); m = np.abs(p[..., 0] - z) < half
        if not m.any(): continue
        p, g = p[m], g[m]; r = p[:, 1:] - ax(p[:, 0]); th = np.arctan2(r[:, 0], r[:, 1]); b = ((th / (2 * np.pi) + .5) * NB[s]).astype(int); q = np.stack([np.full(len(p), s), b, np.round(g * 2)], 1).astype(int); u, w = np.unique(q, axis=0, return_inverse=True); w = w.reshape(-1); c = np.bincount(w)
        out.append(np.column_stack([u[:, :2], np.bincount(w, np.hypot(*r.T)) / c, np.bincount(w, g) / c]))
    return np.concatenate(out) if out else np.zeros((0, 4))
def tiles(a):
    d, i, n = a; P = np.load(f"{d}/p{n}.npy"); h, w = P.shape[:2]; ok = np.isfinite(P[..., 0]); Y, X = np.arange(0, h, T), np.arange(0, w, T); red = lambda f, v: f.reduceat(f.reduceat(v, Y, 0), X, 1); c = red(np.add, ok.astype(int)); lo = red(np.minimum, np.where(ok[..., None], P, np.inf)); hi = red(np.maximum, np.where(ok[..., None], P, -np.inf))
    N = surfs.normals(P.astype("f4")); m = red(np.add, np.nan_to_num(N)); e = red(np.add, np.isfinite(N[..., 0]).astype(int)); R = np.linalg.norm(m, axis=-1) / np.maximum(e, 1)   # 1: flat; less: bent or uneven
    y, x = np.nonzero(c > T * T // 8); return np.column_stack([np.full(len(y), i), y * T, x * T, c[y, x], lo[y, x], hi[y, x], R[y, x]])
def main():
    a = sys.argv[1:]; name, out = a[0], a[1]; allowed([name]); S = SRC[name]; segs = a[a.index("--segs") + 1] if "--segs" in a else S.get("seg", ""); assert not forbid.load().scroll("wind", S["scroll"]); d = f"{out}/{name}"; os.makedirs(d, exist_ok=True); t0 = time.time()
    if "strips" in S: K = sorted(S["strips"]() if callable(S["strips"]) else S["strips"])
    else:
      with ThreadPoolExecutor(16) as e: K = sorted(m.rstrip("/") for v in e.map(lambda g: ls(g + "mesh/" + S["mesh"].rpartition("/")[0] + "/" * ("/" in S["mesh"]), True), [g for g in ls(S["scroll"] + "/segments/", True) if re.search(segs, g) and "ufsm" not in g]) for m in v if m.rstrip("/").endswith(S["mesh"]))
    print(name, len(K), "meshes", flush=True); np_ = min(int(os.environ.get("NP", os.cpu_count() // 2)), 12)
    with ProcessPoolExecutor(np_) as e:
        print("points", sum(c for _, c in e.map(fetch, [(i, k, d) for i, k in enumerate(K)])), f"{time.time() - t0:.0f} s", flush=True)
        if S["umb"]: k, f = S["umb"]; A = np.array(sorted([p["z"] * f, p["y"] * f, p["x"] * f] for p in json.loads(rd(k))["control_points"]), float); A = A[np.r_[True, np.diff(A[:, 0]) > 0]]
        else:   # the middle of the innermost ground, slice by slice: the point that lies inside what is nearest to the middle of all
            C = [np.load(f"{d}/raw{i:03d}.npy", mmap_mode="r")[::8, ::8].reshape(-1, 3) for i in range(len(K))]; C = np.concatenate(C); C = C[np.isfinite(C[:, 0])]; z = np.linspace(*np.percentile(C[:, 0], [.5, 99.5]), int(np.clip(len(C) // 400, 3, 25))); A = []
            for u, v in zip(z[:-1], z[1:]):
                q = C[(C[:, 0] >= u) & (C[:, 0] < v)]
                if len(q) < 200: continue
                m = q[:, 1:].mean(0)
                for _ in range(6):   # the ring of the nearest point in each direction, its middle, again
                    r = q[:, 1:] - m; b = ((np.arctan2(r[:, 0], r[:, 1]) / (2 * np.pi) + .5) * 72).astype(int) % 72; h = np.hypot(*r.T); o = np.lexsort((h, b)); f = np.r_[True, np.diff(b[o]) > 0]; m = q[o[f], 1:].mean(0)
                A.append([(u + v) / 2, *m])
            A = np.array(A); assert len(A), "too few points for an axis"
        print("axis", A[[0, len(A) // 2, -1]].round().tolist(), flush=True); U = [u for v in e.map(one, [(i, d, A.tolist(), S.get("grades")) for i in range(len(K))]) for u in v]; print(len(U), "surfaces", f"{time.time() - t0:.0f} s", flush=True)
        w = np.array([u["points"] * u["span"] for u in U]); sl = np.array([u["slope"] for u in U]); s = 1 if (w * np.sign(sl)).sum() > 0 else -1 if (sl != 0).any() else 0; st = float(np.median([u["step"] for u in U])); print("way outwards", s, "agreed by", float((w * (np.sign(sl) == s)).sum() / max(w[sl != 0].sum(), 1e-9)), "step", st)
        zz = np.concatenate([np.load(f"{d}/p{u['n']}.npy", mmap_mode="r")[::16, ::16, 0].reshape(-1) for u in U]); zz = zz[np.isfinite(zz)]; Z = np.percentile(zz, np.linspace(3, 97, 24)); rr = np.concatenate([np.hypot(*np.moveaxis(surfs.radial(np.asarray(np.load(f"{d}/p{u['n']}.npy", mmap_mode="r")[::16, ::16]), axisf(A)), -1, 0)).reshape(-1) for u in U]); NB = np.full(len(Z), int(2 * np.pi * np.nanmedian(rr) / (1.5 * st)))
        Q = list(e.map(slices, [(d, u["n"], A.tolist(), Z, 1.5 * st, NB) for u in U])); W = np.concatenate([np.column_stack([q, np.full(len(q), i)]) for i, q in enumerate(Q)]); W = W[np.lexsort((W[:, 2], W[:, 1], W[:, 0]))]; same = (np.diff(W[:, :2], axis=0) == 0).all(1); x, y = W[:-1][same], W[1:][same]; dr, dg, own = y[:, 2] - x[:, 2], y[:, 3] - x[:, 3], x[:, 4] == y[:, 4]
        if not s: s = 1   # single turns: the names say it, below
        q = own & (np.abs(np.abs(dg) - 1) < .3); d0 = float(np.median(dr[q])) if q.sum() > 500 else float(np.median(dr[dr > .3 * st])); print("a turn's distance", d0, "voxels from", int(q.sum()))
        D = np.where(dr < .3 * d0, 0, np.where((dr > .6 * d0) & (dr < 1.5 * d0), 1, 9)); v = ~own & (D < 9); off = (D - np.round(s * dg)).astype(int)[v]; i, j = x[v, 4].astype(int), y[v, 4].astype(int); f = i > j; i, j, off = np.where(f, j, i), np.where(f, i, j), np.where(f, -off, off)
        R, c = np.unique(np.column_stack([i, j, off]), axis=0, return_counts=True); best = {}
        for (p, r, o), n in zip(R.tolist(), c.tolist()): b = best.setdefault((p, r), [0, 0, 0]); b[2] += n; b[:2] = [n, o] if n > b[0] else b[:2]
        root = list(range(len(U))); C = [0] * len(U)
        def find(k):
            o = 0
            while root[k] != k: o += C[k]; k = root[k]
            return k, o
        for (p, r), (n, o, al) in sorted(best.items(), key=lambda t: -t[1][0]):
            (a_, oa), (b_, ob) = find(p), find(r)
            if a_ == b_ or n < 20: continue
            root[b_] = a_; C[b_] = o + oa - ob
            if len(U) < 80: print(f"  {U[p]['n']} - {U[r]['n']}: {o:+d}, {n} of {al} votes")
        F = [find(k) for k in range(len(U))]; grp = [f[0] for f in F]; c = np.array([f[1] for f in F]); G1, G2 = s * x[:, 3] + c[x[:, 4].astype(int)], s * y[:, 3] + c[y[:, 4].astype(int)]; joined = np.array(grp)[x[:, 4].astype(int)] == np.array(grp)[y[:, 4].astype(int)]; e_ = np.round(G2 - G1); near = joined & (dr > .6 * d0) & (dr < 1.4 * d0)
        ag = float(np.mean(e_[near] == 1)); print(f"{len(set(grp))} groups; neighbours a turn's distance apart: {near.sum()}, a turn apart in number {np.mean(e_[near] == 1):.4f}, the same {np.mean(e_[near] == 0):.4f}, two {np.mean(e_[near] == 2):.4f}, less than none {np.mean(e_[near] < 0):.4f}")
        t = np.concatenate(list(e.map(tiles, [(d, i, u["n"]) for i, u in enumerate(U)])))
    # how closely packed: a turn's distance about each tile, from the slices nearest to it
    m = np.abs(np.abs(dg) - 1) < .3 if own.any() else np.ones(len(dg), bool); m &= own | near; loc = {}
    for i in range(len(U)): k = m & (x[:, 4] == i); loc[i] = (Z[x[k, 0].astype(int)], (x[k, 3]), dr[k])
    pk = np.full(len(t), np.nan)
    for i, u in enumerate(U):
        zq, gq, dq = loc[i]; r = np.flatnonzero(t[:, 0] == i)
        if len(dq) < 50: continue
        from scipy.spatial import cKDTree; G = np.load(f"{d}/g{u['n']}.npy", mmap_mode="r"); gt = np.array([np.nanmedian(G[int(q[1]):int(q[1]) + T:8, int(q[2]):int(q[2]) + T:8]) if np.isfinite(G[int(q[1]):int(q[1]) + T:8, int(q[2]):int(q[2]) + T:8]).any() else np.nan for q in t[r]]); zt = (t[r, 4] + t[r, 7]) / 2; o = np.isfinite(gt); zs = max(np.median(np.diff(Z)), 1); k = cKDTree(np.column_stack([zq / zs * .1, gq])); _, w = k.query(np.column_stack([zt[o] / zs * .1, gt[o]]), k=min(15, len(dq))); pk[r[o]] = np.median(dq[w], 1)
    t = np.column_stack([t, pk]); np.save(f"{d}/tiles.npy", t); g = {k: n for k, n in enumerate(sorted(set(grp), key=lambda g: -sum(u["points"] for u, h in zip(U, grp) if h == g)))}; inv = {v: k for k, v in g.items()}
    for i, u in enumerate(U): u.update(c=int(c[i]), group=inv[grp[i]], seg=K[u["mesh"]].split("/")[2] if "strips" not in S else os.path.basename(K[u["mesh"]]))
    json.dump(dict(name=name, sense=s, axis=A.tolist(), um0=S["um0"], spacing=d0, step=st, agree=ag, in_first=float(sum(u["points"] for u in U if u["group"] == 0) / sum(u["points"] for u in U)), surfaces=U, bent=float(np.percentile(t[:, 10], 15)), tight=float(np.nanpercentile(pk, 20)) if np.isfinite(pk).any() else 0), open(f"{d}/meta.json", "w"), indent=0)
    for u in U[:140]:
        G = np.load(f"{d}/g{u['n']}.npy", mmap_mode="r")[::9, ::9]; print(f"  {u['n']} {u['seg'][:40]}: group {u['group']}, turns {np.nanmin(s * G) + u['c']:.2f} to {np.nanmax(s * G) + u['c']:.2f}, {u['points']} points, side {u['sg']:+.0f}")
    print(f"{name}: {len(t)} places' tiles, {time.time() - t0:.0f} s", flush=True)
if __name__ == "__main__": main()
