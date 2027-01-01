"""spiral.py SCROLL/segments/NAME WORK OUT: a laid strip (max-unroll-*) or a set of sheets (max-sheets-*) of the public mirror in two more forms, into OUT/SCROLL/segments/NAME:
NAME's whole surface in one file of surface-compressor (SCROLL-NAME.sfc), and a tifxyz folder a wrap (wraps/w001 .. from the core outwards, wraps.tsv). Sheets have their folders already: they get the one file, all sheets side by side, and sheets-in-one.tsv.
README.txt and files.tsv of the folder come along with the new lines in them. Needs numpy, zstandard, tifffile; ./turns and surface-compressor beside this file. MIRROR: another place to read from, say a folder that is not out yet under "python3 -m http.server" (http://127.0.0.1:PORT/)."""
import sys, os, json, re, subprocess, urllib.request, time, hashlib, shutil, math
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np, zstandard, tifffile
from rise import rise
B = os.environ.get("MIRROR", "https://dl.ash2txt.org/community-uploads/forrest/volcomp/"); H = os.path.dirname(os.path.abspath(__file__)) + "/"; NP = int(os.environ.get("NP", "16"))
def get(u, f=None, none=False):
    for t in range(9):
        try:
            with urllib.request.urlopen(urllib.request.Request(B + u, headers={"User-Agent": "curl/8"}), timeout=120) as r:
                b = r.read(); assert len(b) == int(r.headers.get("Content-Length") or len(b))
            if f is None: return b
            os.makedirs(os.path.dirname(f), exist_ok=True); open(f + ".t", "wb").write(b); os.replace(f + ".t", f); return f
        except urllib.error.HTTPError as e:
            if e.code == 404 and none: return None
            if e.code == 404: raise
        except (OSError, AssertionError): pass
        time.sleep(min(60, 3 * 2 ** t))
    raise SystemExit("not reached: " + u)
def names(u): return re.findall(r'href="([^"?./][^"?]*)"', get(u).decode())
def rows(v): return "\n".join("\t".join(str(x) for x in r) for r in v) + "\n"
TIF = dict(compression="zlib", photometric="minisblack", metadata=None, software="max")
def wrap(a):
    k, c0, c1, d, J, S, W = a; w = f"w{k:03d}"; o = f"{d}/wraps/{w}"; os.makedirs(o); t = np.load(W + "/t.npy", mmap_mode="r")[:, c0:c1]; m = t == k
    m[:, 1:] |= (t[:, :-1] == k) & (t[:, 1:] > 0) & (abs(t[:, 1:] - k) == 1); m[:, :-1] |= (t[:, 1:] == k) & (t[:, :-1] > 0) & (abs(t[:, :-1] - k) == 1)   # a point of the next wrap at either end, so that the two meet
    r = np.flatnonzero(m.any(1)); r0, r1 = int(r[0]), int(r[-1]) + 1; m = m[r0:r1]; X = np.array(np.load(W + "/u.xyz.npy", mmap_mode="r")[r0:r1, c0:c1]); g = np.array(np.load(W + "/u.g.npy", mmap_mode="r")[r0:r1, c0:c1]); g = np.where(m, g, 0).astype("u1"); bb = [[], []]
    for i, e in ((2, "x"), (1, "y"), (0, "z")):
        v = np.where(m, X[..., i] * S["mul"] - .5, -1).astype("f4"); bb[0].append(float(v[m].min())); bb[1].append(float(v[m].max())); tifffile.imwrite(f"{o}/{e}.tif", v, rowsperstrip=64, **TIF)
    tifffile.imwrite(o + "/grade.tif", g, rowsperstrip=64, **TIF); u = (S["pt"] * 1e-4) ** 2; A = [round(float((g == q).sum()) * u, 2) for q in (3, 2, 1)]; p = X * S["mul"]; cz = np.interp(p[..., 0][m], S["cz"], S["cy"]); cx = np.interp(p[..., 0][m], S["cz"], S["cx"]); D = np.hypot(p[..., 1][m] - cz, p[..., 2][m] - cx)
    q = np.full(m.shape, np.nan, "f4"); q[m] = np.arctan2(p[..., 1][m] - cz, p[..., 2][m] - cx) / (2 * np.pi); q = np.diff(q, axis=1); q = np.abs(np.nansum(q - np.round(q), 1)); q = q[m.any(1)]; hold = float(np.percentile(q, 98))   # how far round a row goes in this wrap: at most once, unless pieces lie doubly
    json.dump(dict(format="tifxyz", type="seg", uuid=f"{J['scroll']}-{w}", name=w, scale=[1 / S["every"]] * 2, bbox=[[round(x, 3) for x in y] for y in bb], area_cm2=round(A[0] + A[1], 2), area_bridged_cm2=A[2], wrap=k, wraps=S["turns"], volume=S["volume"], voxel_um=S["um0"], strip=J["name"], strip_rows=[r0, r1], strip_columns=[c0, c1], **({"reserved": "holds the top third of a prize scroll: nobody should train on it"} if "RESERVED" in J["name"] else {})), open(o + "/meta.json", "w"))
    return [w, k, c0, c1, r0, r1, c1 - c0, r1 - r0, *A, round(float(np.median(D)) * S["um0"] / 1000, 2), round(hold, 2)]
def places(U, W):
    P = sorted(f for f in names(U + "/map/") if re.fullmatch(r"unroll\.map\.\d+", f))
    with ThreadPoolExecutor(3) as ex: L = list(ex.map(lambda f: get(f"{U}/map/{f}", f"{W}/{f}"), P))
    Z = zstandard.ZstdDecompressor(); f = open(W + "/u.map", "wb"); [shutil.copyfileobj(open(x, "rb"), f, 1 << 24) for x in L]; f.close(); [os.remove(x) for x in L]; f = open(W + "/u.map", "rb"); K = json.loads(f.readline()); h, w, bl = K["h"], K["w"], K["block"]
    print(subprocess.run([H + "uwline", W + "/u.map", W + "/uw-line.txt"], capture_output=True, text=True).stdout.strip().split(": ", 2)[-1], flush=True)   # the strip's own centre line (tools/uw/uwline.c)
    X = np.lib.format.open_memmap(W + "/u.xyz.npy", "w+", "f4", (h, w, 3)); Q = [f.read(n) for n in K["xyz"]]; un = lambda b: np.frombuffer(zstandard.ZstdDecompressor().decompress(b, max_output_size=1 << 31), "u1")
    def one(i):   # as map/readmap.py --turn: the outer end at the left
        q = un(Q[i]).reshape(4, -1).T.copy().view("<i4").reshape(h, -1, 3); q = np.cumsum(np.cumsum(q, 0, dtype="i4"), 1, dtype="i4"); a = np.where((q != 0).any(2, keepdims=True), q / K["scale"], np.nan).astype("f4"); X[:, w - i * bl - a.shape[1]:w - i * bl] = a[:, ::-1]
    with ThreadPoolExecutor(6) as ex: list(ex.map(one, range(len(Q))))
    del Q
    for e, n in K["maps"].items():
        b = f.read(n)
        if e == "g": np.save(W + "/u.g.npy", un(b).reshape(h, w)[:, ::-1])
    f.close(); os.remove(W + "/u.map"); X.flush()
    return X, h, w
def unroll(U, W, O):
    sc, _, nm = U.split("/"); F = names(U + "/"); d = f"{O}/{U}"; on = os.path.exists(W + "/whole.tifxyz/meta.json"); os.makedirs(d, exist_ok=on)   # (on: broken off while the one file was being written; everything else lies there)
    J = json.loads(get(U + "/strip.json", none=True) or b"{}"); J.update(scroll=sc, name=nm)
    if on or os.path.exists(W + "/u.g.npy"): X = np.load(W + "/u.xyz.npy", mmap_mode="r"); h, w = X.shape[:2]   # (there from a run before)
    else: X, h, w = places(U, W)
    scan = J.get("scan") or "https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHercParis3/volumes/20260427095331-2.400um-0.2m-78keV-masked.zarr/2"; lv = int(scan.rstrip("/").split("/")[-1]); vol = scan.split("/volumes/")[1].split(".zarr")[0]; um0 = float(re.search(r"-([\d.]+)um", vol)[1]); every = 8 * 2 ** lv; S = dict(mul=2 * 2 ** lv, every=every, um0=um0, pt=um0 * every, volume=vol)
    c = get(U + "/centre-line-z-y-x.txt", none=True)
    if c: c = np.array([[float(v) for v in l.split()[:3]] for l in c.decode().splitlines() if re.match(r"\s*[-\d.]", l)]); how = "centre-line-z-y-x.txt"   # (voxels of the grid that was solved: cell x 2 - .5)
    else:   # no centre line came with the strip: the middle of its innermost turns, height by height
        z, g = np.asarray(X[:, -1500:, 0]), np.asarray(X[:, -1500:]); ok = z == z; b = (z[ok] * 2 // 256).astype(int); q = g[ok] * 2 - .5; n = np.bincount(b); y, x = (np.bincount(b, q[:, i]) / np.maximum(n, 1) for i in (1, 2)); k = np.flatnonzero(n > 300); s = lambda v: np.convolve(np.pad(v, 4, "edge"), np.ones(9) / 9, "valid"); c = np.stack([k * 256. + 128, s(y[k]), s(x[k])], 1); how = "the middle of the innermost 1,500 columns, height by height"
    # which line to count round: the one that came with the strip or the strip's own, whichever leaves fewer places where the number does not rise outwards
    L = [(how, c)] + ([("the strip's own", np.loadtxt(W + "/uw-line.txt"))] if os.path.exists(W + "/uw-line.txt") else []); E = []
    for i, (_, l) in enumerate(L): np.savetxt(f"{W}/centre{i}.txt", l, "%.1f"); E.append(json.loads(subprocess.run([H + "turns", W + "/u.xyz.npy", f"{W}/centre{i}.txt", "1", f"{W}/t{i}.raw"], check=True, capture_output=True, text=True).stdout))
    F1 = rise(W, L[-1][1], [f"{W}/t{i}.raw" for i in range(len(L))]); i = min(range(len(L)), key=lambda i: F1[i]["all"]); (how, c), t, own = L[i], E[i], i == 1; os.replace(f"{W}/t{i}.raw", W + "/t.raw"); [os.remove(f"{W}/t{k}.raw") for k in range(len(L)) if k != i]
    F1 = dict(zip(("came", "own"), F1)); S.update(cz=(c[:, 0] + .5) * 2 ** lv, cy=(c[:, 1] + .5) * 2 ** lv, cx=(c[:, 2] + .5) * 2 ** lv); S["turns"] = t["turns"]; T = np.fromfile(W + "/t.raw", "<i2").reshape(h, w); np.save(W + "/t.npy", T); os.remove(W + "/t.raw")
    lo = np.full(t["turns"] + 1, w); hi = np.zeros(t["turns"] + 1, int)
    for q in range(0, w, 1024):
        v = np.unique(T[:, q:q + 1024])
        for k in v[v > 0]: j = np.flatnonzero((T[:, q:q + 1024] == k).any(0)); lo[k] = min(lo[k], q + j[0]); hi[k] = max(hi[k], q + j[-1] + 1)
    N = int((T > 0).sum()); A = [(k, max(0, int(lo[k]) - 1), min(w, int(hi[k]) + 1), d, J, S, W) for k in range(1, t["turns"] + 1) if hi[k] > lo[k]]
    if on: R = [[q[0], *map(int, q[1:8]), *map(float, q[8:])] for q in (l.split("\t") for l in open(d + "/wraps/wraps.tsv").read().splitlines()[1:])]; [os.remove(f"{d}/{f}") for f in os.listdir(d) if ".sfc" in f]
    else:
        with ProcessPoolExecutor(NP) as ex: R = list(ex.map(wrap, A))
    np.savetxt(d + "/wraps/centre-z-y-x.txt", np.column_stack([S["cz"], S["cy"], S["cx"]]), "%.0f")
    odd = [r[0] for r in R if r[-1] > 1.5]; open(d + "/wraps/wraps.tsv", "w").write(rows([["wrap", "number", "column0", "column1", "row0", "row1", "columns", "rows", "trusted_cm2", "likely_cm2", "bridged_cm2", "radius_mm", "turns_in_a_row"]] + R))
    # the whole
    s = W + "/whole.tifxyz"; os.makedirs(s, exist_ok=on); mul = S["mul"]; g = np.load(W + "/u.g.npy", mmap_mode="r"); no = 0
    def plane(i, e):
        a = tifffile.memmap(f"{s}/{e}.tif", shape=(h, w), dtype="f4", photometric="minisblack", rowsperstrip=16, metadata=None, bigtiff=True)
        for r in range(0, h, 64): v = X[r:r + 64, :, i] * mul - .5; a[r:r + 64] = np.where(v == v, v, -1)
        a.flush()
    if not on:
        with ThreadPoolExecutor(3) as ex: list(ex.map(lambda q: plane(*q), ((2, "x"), (1, "y"), (0, "z"))))
        tifffile.imwrite(s + "/grade.tif", np.ascontiguousarray(g), rowsperstrip=64, photometric="minisblack", metadata=None); tifffile.imwrite(s + "/wrap.tif", T.astype("u2"), rowsperstrip=32, photometric="minisblack", metadata=None)
    P = X[::8, ::8].reshape(-1, 3); P = P[P[:, 0] == P[:, 0]] * mul - .5; mn, mx = P.min(0), P.max(0); A = [sum(r[i] for r in R) for i in (8, 9, 10)]
    json.dump(dict(format="tifxyz", type="seg", uuid=f"{sc}-{nm}", name=nm, scale=[1 / every] * 2, bbox=[[float(v) for v in mn[::-1]], [float(v) for v in mx[::-1]]], area_cm2=round(A[0] + A[1], 1), area_bridged_cm2=round(A[2], 1), wraps=t["turns"], volume=vol, voxel_um=um0, **({"reserved": "holds the top third of a prize scroll: nobody should train on it"} if "RESERVED" in nm else {})), open(s + "/meta.json", "w"))
    e, n = sfc(s, f"{d}/{sc}-{nm}.sfc", 1.0 if um0 < 5 else .25); shutil.rmtree(s)
    low = int((X[:, :, 0] * mul - .5 <= 0).sum()); txt = f"""
  {sc}-{nm}.sfc
                           the whole surface in one file (surface-compressor, github.com/SuperOptimizer/surface-compressor; "surface-compressor decode FILE.sfc FOLDER" gives a tifxyz): {h:,} rows x {w:,} columns, the outer end at the
                           left as in the strips, a point every {every} voxels of the scan's finest level, places right to {e:g} voxel; with it the grade (3 trusted, 2 most likely, 1 bridged) and the wrap of every point
  wraps/w001 .. w{t['turns']:03d}      the same surface as a tifxyz a wrap (x.tif y.tif z.tif in voxels of the finest level, -1: nothing; grade.tif; meta.json), w001 at the core. A wrap is once round the middle of the innermost turns (wraps/centre-z-y-x.txt, voxels
                           of the finest level{", found from the strip itself" if own else ""}), counted from the ray towards +x, and reaches one point into the next. wraps.tsv: where each lies on the strip, its areas and radius. Going outwards the number fails to rise at {F1["own" if own else "came"]["all"]:.2g} % of the steps from sheet to sheet{"" if not odd else "; turns_in_a_row over 1.5: pieces lie doubly there or their turn is a guess (" + ", ".join(odd) + ")"}.
"""
    return d, txt, dict(name=U, rows=h, columns=w, points=N, turns=t["turns"], wraps=len(R), odd=odd, joins=t["doubtful_joins"], pieces=t["pieces"], over_half=t["steps_over_half"], centre=how, no_rise=F1, doubly=round(100 * sum(r[6] * r[7] for r in R if r[-1] > 1.5) / max(1, sum(r[6] * r[7] for r in R)), 2), sfc_mb=round(n / 1e6, 1), low=low, area=[round(a) for a in A])
def sfc(s, o, err):
    os.makedirs(os.path.dirname(o), exist_ok=True); C = os.environ.get("SFC", H + "surface-compressor"); subprocess.run([C, "encode", s, o, "--error", str(err)], check=True, stdout=subprocess.DEVNULL); r = subprocess.run([os.environ.get("SFCV", C), "verify", o, "--reference", s], check=True, capture_output=True, text=True).stdout; open(os.path.dirname(s) + "/verify.txt", "w").write(r); return err, os.path.getsize(o)
def sheets(U, W, O):
    sc, _, nm = U.split("/"); D = sorted(f[:-1] for f in names(U + "/") if re.fullmatch(r"s\d+/", f)); d = f"{O}/{U}"; os.makedirs(d)
    with ThreadPoolExecutor(12) as ex: list(ex.map(lambda q: get(f"{U}/{q[0]}/{q[1]}", f"{W}/s/{q[0]}/{q[1]}"), [(s, f) for s in D for f in ("x.tif", "y.tif", "z.tif", "meta.json")]))
    J = {s: json.load(open(f"{W}/s/{s}/meta.json")) for s in D}; Z = {s: tifffile.TiffFile(f"{W}/s/{s}/x.tif").pages[0].shape for s in D}; sc1 = {tuple(j["scale"]) for j in J.values()}; vols = {j["volume"] for j in J.values()}; assert len(sc1) == 1 and len(vols) == 1, (sc1, vols); wide = max(8192, max(z[1] for z in Z.values()) + 8, int(math.sqrt(sum((z[0] + 8) * (z[1] + 8) for z in Z.values())) * 1.3)); wide = -(-wide // 64) * 64
    at = {}; y = x = tall = 0
    for s in sorted(D, key=lambda s: -Z[s][0]):   # shelves, the tallest first
        a, b = Z[s]
        if x + b > wide: y += -(-(tall + 4) // 64) * 64; x = tall = 0
        at[s] = (y, x); x += -(-(b + 4) // 64) * 64; tall = max(tall, a)
    h = -(-(y + tall) // 64) * 64; V = {e: np.lib.format.open_memmap(f"{W}/{e}.npy", "w+", "f4", (h, wide)) for e in "xyz"}; I = np.zeros((h, wide), "u2"); n = 0
    for e in "xyz": V[e][:] = -1
    for i, s in enumerate(D):
        a, b = at[s]; q = {e: tifffile.imread(f"{W}/s/{s}/{e}.tif") for e in "xyz"}; ok = (q["z"] > 0) & np.isfinite(q["x"]) & np.isfinite(q["y"]); u = np.s_[a:a + ok.shape[0], b:b + ok.shape[1]]; assert not I[u].any()
        for e in "xyz": V[e][u] = np.where(ok, q[e], -1)
        I[u] = np.where(ok, i + 1, 0); n += int(ok.sum())
    s = W + "/whole.tifxyz"; os.makedirs(s); [tifffile.imwrite(f"{s}/{e}.tif", V[e], rowsperstrip=16, photometric="minisblack", metadata=None, bigtiff=True) for e in "xyz"]; tifffile.imwrite(s + "/sheet.tif", I, rowsperstrip=32, photometric="minisblack", metadata=None); j = J[D[0]]; um = float(j["voxel_um"]); lv = int(j.get("level", 0)); ok = I > 0; bb = [[float(np.asarray(V[e])[ok].min()) for e in "xyz"], [float(np.asarray(V[e])[ok].max()) for e in "xyz"]]
    json.dump(dict(format="tifxyz", type="seg", uuid=f"{sc}-{nm}", name=nm, scale=j["scale"], bbox=bb, area_cm2=round(sum(q.get("area_cm2") or 0 for q in J.values()), 2), sheets=len(D), volume=j["volume"], level=lv, voxel_um=um, note="separate sheets side by side; sheet.tif: 1 for the first line of sheets-in-one.tsv, and so on"), open(s + "/meta.json", "w")); e, z = sfc(s, f"{d}/{sc}-{nm}.sfc", 1.0 if um < 5 else .25)
    open(d + "/sheets-in-one.tsv", "w").write(rows([["number", "sheet", "row0", "column0", "rows", "columns"]] + [[i + 1, s, *at[s], *Z[s]] for i, s in enumerate(D)])); txt = f"""
  {sc}-{nm}.sfc
                           all {len(D)} sheets in one file (surface-compressor, github.com/SuperOptimizer/surface-compressor; "surface-compressor decode FILE.sfc FOLDER" gives a tifxyz): the sheets of the folders s000 .. laid side by side,
                           {h:,} rows x {wide:,} columns, places right to {e:g} voxel; its channel sheet and sheets-in-one.tsv tell which sheet lies where
"""
    return d, txt, dict(name=U, rows=h, columns=wide, points=n, sheets=len(D), sfc_mb=round(z / 1e6, 1))
def fresh(W, d):
    shutil.rmtree(d, ignore_errors=True); shutil.rmtree(W + "/whole.tifxyz", ignore_errors=True); os.path.exists(W + "/u.g.npy") or (shutil.rmtree(W, ignore_errors=True), os.makedirs(W))
def without(L, sc, nm):
    """the README's lines less what an earlier run of this program put in"""
    k = next((i for i, l in enumerate(L) if l.strip().removeprefix("- ").startswith(f"{sc}-{nm}.sfc")), None)
    if k is None: return L
    if L[k].startswith("- "): return L[:k] + L[k + 1:]
    e = next(i for i in range(k, k + 8) if "wraps.tsv: where each lies" in L[i] or "tell which sheet lies where" in L[i]); return L[:k] + L[e + 1:]
def main(U, W, O):
    t0 = time.time(); U = U.strip("/"); W = f"{W}/{U.replace('/', '_')}"; os.path.exists(W + "/whole.tifxyz/meta.json") and os.path.exists(f"{O}/{U}/wraps/wraps.tsv") or fresh(W, f"{O}/{U}"); d, txt, R = (sheets if "/max-sheets" in U else unroll)(U, W, O)
    F = names(U + "/"); r = next(f for f in ("README.txt", "README.md") if f in F); a = get(f"{U}/{r}").decode(); L = without(a.split("\n"), U.split("/")[0], U.split("/")[2]); i = next((k for k, l in enumerate(L) if re.match(r"#*\s*(FILES|Files)\b", l)), None); new = txt.strip("\n").split("\n")
    if r.endswith(".md"): new = ["- " + " ".join(x.strip() for x in "\n".join(new).split("\n"))]
    L = L[:i + 1] + new + L[i + 1:] if i is not None else L + ["", "FILES ADDED ON 31 DECEMBER 2026"] + new
    open(f"{d}/{r}", "w", encoding="utf-8", newline="\n").write("\n".join(L)); f = get(U + "/files.tsv", none=True); sha = lambda p: hashlib.file_digest(open(p, "rb"), "sha256").hexdigest(); N = sorted(os.path.relpath(os.path.join(p, x), d).replace("\\", "/") for p, _, q in os.walk(d) for x in q if x != "files.tsv")
    if f:
        q = [l.split("\t") for l in f.decode().rstrip("\n").split("\n")]; hd = q[0]; new = {}
        with ThreadPoolExecutor(NP) as ex: s = dict(zip(N, ex.map(lambda x: sha(f"{d}/{x}"), N)))
        n = len(hd); R["files_head"] = hd; size = next(i for i, c in enumerate(q[-1]) if c.isdigit()); hx = next(i for i, c in enumerate(q[-1]) if re.fullmatch(r"[0-9a-f]{64}", c)); nam = next(i for i in range(n) if i not in (size, hx))
        for x in N: l = [""] * n; l[nam] = x; l[size] = str(os.path.getsize(f"{d}/{x}")); l[hx] = s[x]; new[x] = l
        body = [l for l in (q if q[0][size].isdigit() else q[1:]) if l[nam] not in new and not l[nam].startswith("wraps/")] + list(new.values()); open(d + "/files.tsv", "w").write(rows(([] if q[0][size].isdigit() else [hd]) + body))
    R.update(readme=r, has_files=bool(f), files=len(N), mb=round(sum(os.path.getsize(f"{d}/{x}") for x in N) / 1e6), seconds=round(time.time() - t0)); shutil.copy(W + "/verify.txt", f"{O}/{U.replace('/', '_')}.verify.txt"); shutil.rmtree(W); open(f"{O}/{U.replace('/', '_')}.json", "w").write(json.dumps(R)); print("DONE", json.dumps(R), flush=True)
if __name__ == "__main__": main(*sys.argv[1:4])
