"""painted.py DOCS.json RAW GEO OUT [ID ..]: what a person painted on the label page (pieces of 1536 x 1536 pixels of 9.362 um of a laid strip) back into the scan: a volume of hand labels a scroll, in the trainer's form (docs/labels.md): OUT/painted-SCROLL.{zarr,-c8.zarr,tsv} and the three as OUT/painted-SCROLL.tar with its .sha256.
DOCS: a file or a folder with the page's documents as they were read (lists, answers of the data base, one inside another: every object with "id" and "edits" counts; of two with one id the one saved last). RAW: pieces*.json (id, top, left, mirror) and ID/p.png (V3, V4, Studio as predicted). GEO: SCROLL.rows.tsv (which box holds a piece of the strip), and a cache: the boxes' files and the scan's pieces come here.
A pixel is ink where it was painted ink, blank where ink was erased by hand; where nothing was painted it is what the page showed, ink or blank by the prediction and the cut, but only on a piece that was marked finished, and not where no net read. Unsure: unknown. All of it only on the strip's own counted ground, off the grit, outside the stretches that are held back and below the bar of a prize scroll; a reserved part is refused.
Then as the teachers' maps (tools/soft3d.py, one map in place of three): 255 ink, 1 blank on the face, 2 blank by its place, 0 unknown; labels with no papyrus under them go (ink.py's rule, the scroll's own threshold). --check: every labelled place of the pieces is looked up in the finished volume.
**Pieces of the scribble page** (tools/scribble, docs/labels.md; "form": "scribble 1") become two sets a scroll without a common voxel: OUT/scribble-SCROLL-line (what a person drew or painted) and OUT/scribble-SCROLL-grown (what grew from it), so that a trainer can weigh them apart. Blank stands only where a person said so or where ground grew from such a line. Lines of the strip map ("scribble 2") are cut into such pieces first (tools/scribble/carve.py). They need no box table: RAW/ID/nodes.npz holds their part of the strip. Judges (a fifth of the pieces) go into sets of their own, scribble-judge-SCROLL-.., and never into the others.
Beside them OUT/scribble-SCROLL.pieces.tsv: the scan's 14 digits, each piece with its box in that scan and what it holds; OUT/scribble-judges.tsv: the judges' boxes of all scrolls; OUT/hand/SCROLL/hand.parquet: the lines on the strip's own pixels, for the dense volumes (docs/labels.md)."""
import base64, csv, glob, hashlib, io, json, os, shutil, subprocess, sys, time, urllib.request, zlib
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
import numpy as np
JOBS, CONN = int(os.environ.get("JOBS", 6)), int(os.environ.get("THREADS", 32)); H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, H + "/.."]
import ct, patch, strip
WEB = "https://dl.ash2txt.org/community-uploads/forrest/volcomp/%s/representations/predictions/ink/%s/boxes/%s.npz"
FROM = dict(PHercParis3="reader-v3-v4-studio-max-unroll-20261226", PHerc0358="reader-v3-v4-studio-max-unroll-20261227"); T = 1536; UM = 9.362; UNK, BLANK, INK = 0, 1, 255
def documents(o, D):
    """every painted document in whatever was read"""
    if isinstance(o, str) and o[:1] in ("[", "{") and ("edits" in o or "scribble 2" in o):
        try: o = json.loads(o)
        except ValueError: return D
    if isinstance(o, dict):
        if isinstance(o.get("id"), str) and (isinstance(o.get("cells"), list) if o.get("form") == "scribble 2" else isinstance(o.get("edits"), str) and (o.get("form") == "scribble 1") == isinstance(o.get("marks"), str)):
            if o["id"] not in D or o.get("saved", "") >= D[o["id"]].get("saved", ""): D[o["id"]] = o
        else: [documents(v, D) for v in o.values()]
    elif isinstance(o, list): [documents(v, D) for v in o]
    return D
def read(f):
    """a file or a folder of files: JSON, or JSON with other text round it (an answer copied as it came)"""
    if os.path.isdir(f): return [read(q) for q in sorted(glob.glob(f + "/*.json") + glob.glob(f + "/*.txt"))]
    t = open(f, encoding="utf8").read(); o = []; i = 0; J = json.JSONDecoder()
    while (i := min([k for k in (t.find("{", i), t.find("[", i)) if k >= 0], default=-1)) >= 0:
        try: v, i = J.raw_decode(t, i); o.append(v)
        except ValueError: i += 1
    return o
def new(d): return d.get("form") == "scribble 1"
def edits(d):
    """what the page saved for each pixel: 0 no word, 1 ink, 2 no ink, 3 unsure; on the scribble page also 4 and 5, ink and no ink that grew from a line"""
    e = np.frombuffer(zlib.decompress(base64.b64decode(d["marks" if new(d) else "edits"])), np.uint8).reshape(T, T); e = np.bitwise_xor.accumulate(e, 0)
    if d.get("size", T) != T or e.max() > (5 if new(d) else 3): raise SystemExit(d["id"] + ": not the page's form")
    return e
def shown(f, src):
    """the prediction as the page shows it: every second pixel, the net or the mean of three, carried up to full size; 0 where V3 read nothing"""
    from PIL import Image
    q = np.asarray(Image.open(f).convert("RGB"))[::2, ::2].astype(np.float32); v = q.mean(-1) if src == "m" else q[..., int(src)]; u = np.asarray(Image.fromarray(np.rint(v).astype(np.uint8)).resize((T, T), Image.BILINEAR)).astype(np.float32); return np.where(np.kron(q[..., 0], np.ones((2, 2))) > 0, u, 0)
def classes(d, raw, part=""):
    """[T, T] as the piece was seen: 0 unknown, 1 blank, 255 ink; of a scribbled piece the lines or the grown ground alone"""
    e = edits(d)
    if new(d): o = np.zeros((T, T), np.uint8); a, b = dict(line=(1, 2), grown=(4, 5))[part]; o[e == a] = INK; o[e == b] = BLANK; return o
    p = shown(raw, str(d.get("source", "m"))); o = np.zeros((T, T), np.uint8)
    if d.get("done"): o[p > 0] = BLANK; o[p >= max(float(d["cut"]) * 254, 1)] = INK
    o[e == 1] = INK; o[e == 2] = BLANK; o[e == 3] = UNK; return o
def fetched(geo, s, b):
    f = f"{geo}/boxes/{b}.npz"
    if not os.path.exists(f):
        os.makedirs(geo + "/boxes", exist_ok=True)
        with urllib.request.urlopen(urllib.request.Request(WEB % (s, FROM[s], b), headers={"User-Agent": "python"}), timeout=120) as r: q = r.read()
        open(f + ".t", "wb").write(q); os.replace(f + ".t", f)
    return f
def piece(w, row, J):
    """strip.py's Strip for one piece of it: out of a box's files, or out of the nodes that lie with a scribbled piece"""
    f = f"{w}/nodes/{row}.txt"
    if os.path.exists(f):
        sys.path.insert(0, H + "/../scribble"); import pieces; return pieces.sheet(J, np.load(open(f).read()))
    s = strip.Strip.__new__(strip.Strip); s.J = J; s.X = None; s.h, s.w = J["h"], J["w"]; s.P = w + "/pieces"; return s
def laid(a):
    """one piece of the strip under one or more painted ones: its sheet and its map; the scan's pieces it needs, what was labelled"""
    import tifffile
    w, row, J, P = a; s = piece(w, row, J); g = s(0, row); p = patch.Patch(g, J["um"]); r, c = divmod(row, 1000000); X = 8 * J["um"] / UM; r, c = round(r * X), round(c * X); a0, b0, c0, e0 = (round(v * X) for v in s.own(row)); b0, e0 = min(b0, p.H), min(e0, p.W); lab = s.pixels(row, p.H, p.W, p.px)[1] & p.ok; m = np.zeros((p.H, p.W), np.uint8)
    for f, top, left in P:
        v = np.load(f, mmap_mode="r"); y0, y1, x0, x1 = max(r + a0, top), min(r + b0, top + T), max(c + c0, left), min(c + e0, left + T)
        if y1 > y0 and x1 > x0: m[y0 - r:y1 - r, x0 - c:x1 - c] = np.maximum(m[y0 - r:y1 - r, x0 - c:x1 - c], v[y0 - top:y1 - top, x0 - left:x1 - left])
    m[~lab] = 0
    if not m.any(): return None
    Z = p.places()
    if J["bar"] and not Z[:, 0].max() < J["bar"] - 8: return None
    k = "%s-r%04d-c%06d" % (J["scroll"], *divmod(row, 1000000)); d = f"{w}/sheets/{k}"; os.makedirs(d); json.dump(dict(scale=[.5, .5], format="tifxyz", type="seg", uuid=k), open(d + "/meta.json", "w")); [tifffile.imwrite(f"{d}/{n}.tif", np.nan_to_num(g[..., i], nan=-1).astype(np.float32)) for i, n in enumerate("zyx")]
    np.savez(f"{w}/maps/{k}.npz", v3=m, v3r=m); C = 128 if "ash2txt" in J["scan"] else 64; A = (patch.UMP * 1e-4) ** 2; return k, np.unique(np.floor(Z / C).astype(int), axis=0), float((m == INK).sum() * A), float((m == BLANK).sum() * A)
def aired(a):
    """tools/airink.py's rule on the parts of one cell: labels at a face with no papyrus under them go"""
    from numcodecs import Zstd
    sys.argv[1:] = "-", "-", "-"; import airink; F, airink.C, t = a; q = airink.ct(airink.key(os.path.dirname(F[0]))) > t; c = np.s_[3:-3, 3:-3, 3:-3]; g = q[c].copy(); n = [0, 0]
    for x in range(3):
        for d in (-1, 1): k = [slice(3, -3)] * 3; k[x] = slice(3 + d, -3 + d); g |= q[tuple(k)]
    for f in F:
        v = np.frombuffer(Zstd().decode(open(f, "rb").read()), np.uint8).reshape(128, 128, 128).copy(); m = (v > 0) & (v != 2); b = m & ~g; n[0] += int(m.sum()); n[1] += int(b.sum())
        if b.any(): v[b] = 0; open(f + ".t", "wb").write(Zstd(3).encode(v.tobytes())); os.replace(f + ".t", f)
    return n
def looked(a):
    """for the test: places that are labelled in the map and in the finished volume (a piece's rim belongs to its neighbours: not in its map), the strongest answer within 6 voxels along the normal; and the same with the map turned left to right"""
    from numcodecs import Zstd
    w, k, O, J = a; q = np.load(f"{w}/maps/{k}.npz")["v3"]; r, c = [int(v[1:]) for v in k.split("-")[-2:]]; p = patch.Patch(piece(w, r * 1000000 + c, J)(0, r * 1000000 + c), J["um"])
    y, x = np.meshgrid(np.arange(2, p.H, 8), np.arange(2, p.W, 8), indexing="ij"); u, n = p.at(y, x); i = np.rint(np.stack([u + n * t for t in range(-6, 7)])).astype(int); v = np.zeros(i.shape[:-1], np.uint8); K = i // 128
    for u in np.unique(K.reshape(-1, 3), axis=0):
        f = O + "/%d.%d.%d" % tuple(u)
        if os.path.exists(f): m = (K == u).all(-1); b = np.frombuffer(Zstd().decode(open(f, "rb").read()), np.uint8).reshape(128, 128, 128); j = i[m] - u * 128; v[m] = b[j[:, 0], j[:, 1], j[:, 2]]
    ink = (v > 128).any(0); blank = ((v > 0) & (v < 128) & (v != 2)).any(0) & ~ink; n = []
    for z in (q[y, x], q[:, ::-1][y, x]): n += [int((ink & (z == INK)).sum()), int((ink & (z == BLANK)).sum()), int((blank & (z == BLANK)).sum()), int((blank & (z == INK)).sum()), int((z == INK).sum()), int((z == BLANK).sum())]
    return n
def under(p, raw, w):
    """the pieces of the strip's grid under a scribbled piece; where each one's nodes lie"""
    f = f"{raw}/{p['id']}/nodes.npz"; z = np.load(f); r0, c0 = int(z["r"]), int(z["c"]); h, w_ = z["g"].shape; n = strip.N; os.makedirs(w + "/nodes", exist_ok=True); L = []; H_, W_ = p["strip"]["h"], p["strip"]["w"]
    for r in range(r0, r0 + h - n + 1):
        if r % strip.ST and r != H_ - n: continue
        for c in range(c0, c0 + w_ - n + 1):
            if (c % strip.ST == 0 or c == W_ - n) and (z["g"][r - r0:r - r0 + n, c - c0:c - c0 + n] >= 2).any(): L.append(r * 1000000 + c); open(f"{w}/nodes/{L[-1]}.txt", "w").write(f)
    return L
def apart(O, L):
    """what the volume L knows goes out of the volume O: the lines and the grown ground have no voxel in common"""
    from numcodecs import Zstd
    rd = lambda f: np.frombuffer(Zstd().decode(open(f, "rb").read()), np.uint8).reshape(128, 128, 128).copy(); n = 0
    for f in glob.glob(O + "/*.*.*"):
        c = os.path.basename(f)
        if not os.path.exists(f"{L}/{c}"): continue
        v = rd(f); m = (rd(f"{L}/{c}") > 0) & (v > 0); n += int(m.sum()); v[m] = 0; open(f, "wb").write(Zstd(5).encode(v.tobytes())); k = [int(q) for q in c.split(".")]; g = O[:-5] + "-c8.zarr/%d.%d.%d" % tuple(q // 8 for q in k); w = rd(g); w[tuple(slice(16 * (q % 8), 16 * (q % 8) + 16) for q in k)] = v.reshape(16, 8, 16, 8, 16, 8).max((1, 3, 5)); open(g, "wb").write(Zstd(5).encode(w.tobytes()))
    return n
def digits(u): return u.rstrip("/").split("/volumes/")[-1][:14]
def place(p, raw):
    """a scribbled piece's box in the scan: its own nodes, first corner and the one past the last"""
    z = np.load(f"{raw}/{p['id']}/nodes.npz"); a, b = p["node"][0] - int(z["r"]), p["node"][1] - int(z["c"]); n = int(np.ceil(T * UM / 8 / p["um"])); x = z["x"][a:a + n, b:b + n]; x = x[np.isfinite(x[..., 0])] * 2 - .5; return [*np.floor(x.min(0)).astype(int).tolist(), *(np.ceil(x.max(0)).astype(int) + 1).tolist()]
def beside(D, P, raw, out, note):
    """the tables beside the volumes, and the lines on the strip's own pixels for the dense volumes: hand_core 0 no word, 255 ink line, 254 ink grown, 1 no-ink line, 2 no-ink grown, 3 not sure"""
    import pyarrow as pa, pyarrow.parquet as pq
    C = np.array([0, 255, 1, 3, 254, 2], np.uint8); H_ = "id\tscroll\tscan\tum\tjudge\tz0\ty0\tx0\tz1\ty1\tx1\tink_line_cm2\tblank_line_cm2\tink_grown_cm2\tblank_grown_cm2\n"; A = (UM * 1e-4) ** 2; J = []
    for s in sorted({P[k]["scroll"] for k in D}):
        R = []; L = []
        for k in sorted(k for k in D if P[k]["scroll"] == s):
            p, d = P[k], D[k]; e = edits(d); n = np.bincount(e.ravel(), minlength=6) * A; l = "\t".join(map(str, [k, s, digits(p["scan"]), p["um"], int(p["judge"]), *place(p, raw), *("%.4f" % n[i] for i in (1, 2, 4, 5))])) + "\n"; L.append(l); J += [l] if p["judge"] else []; v = C[e]
            if p["mirror"]: v = v[:, ::-1]
            R.append(dict(id=k, judge=bool(p["judge"]), unwrap=p["unwrap"], top=p["top"], left=p["left"], height=T, width=T, strip_rows=p["strip"]["h"], strip_columns=p["strip"]["w"], map_height=p["map_height"], map_width=p["map_width"], bar_ink=d["bar_ink"], bar_no_ink=d["bar_no_ink"], reach_mm=d["reach_mm"], source=d["source"], saved=d["saved"], hand_core=v.tobytes()))
        open(f"{out}/scribble-{s.lower()}.pieces.tsv", "w", newline="\n").write(H_ + "".join(L)); os.makedirs(f"{out}/hand/{s}", exist_ok=True); pq.write_table(pa.Table.from_pylist(R), f"{out}/hand/{s}/hand.parquet", compression="zstd")
    open(out + "/scribble-judges.tsv", "w", newline="\n").write(H_ + "".join(J)); print(note, len(D), "pieces,", len(J), "of them judges")
def scroll(s, D, P, raw, geo, out, check, part=""):
    """part: "line" or "grown" of scribbled pieces; without: painted ones"""
    J = None; w = f"{geo}/work-{s}{part}"; shutil.rmtree(w, True); [os.makedirs(f"{w}/{k}") for k in ("sheets", "maps", "masks")]; I = {int(a): b for a, b in csv.reader(open(f"{geo}/{s}.rows.tsv"), delimiter="\t") if a != "row"} if not part else {}; at = {}; t0 = time.time(); box = {}
    for d in D:
        p = P[d["id"]]; m = classes(d, f"{raw}/{p['id']}/p.png", part); X = 8 * p.get("um", UM) / UM; print(p["id"], part or ("finished" if d.get("done") else "not finished"), "" if part else "painted ink %.3f, erased %.3f, unsure %.3f cm2" % tuple(float((edits(d) == i).sum() * (patch.UMP * 1e-4) ** 2) for i in (1, 2, 3)), "ink %.3f, blank %.3f cm2 in all" % tuple(float((m == v).sum() * (patch.UMP * 1e-4) ** 2) for v in (INK, BLANK)), flush=True)
        if not m.any(): continue
        f = f"{w}/masks/{p['id']}.npy"; np.save(f, m[:, ::-1] if p["mirror"] else m); t, l = p["top"], p["left"]
        if part:
            assert J in (None, p["strip"]), "two strips of one scroll"; J = p["strip"]
        for row in under(p, raw, w) if part else I:
            r, c = divmod(row, 1000000)
            if r * X < t + T and (r + 92) * X > t and c * X < l + T and (c + 92) * X > l: at.setdefault(row, []).append((f, t, l))
    if not at: print(s, part, "nothing drawn yet"); shutil.rmtree(w); return
    for b in sorted({I[r] for r in at}) if not part else (): j = strip.unbox(open(fetched(geo, s, b), "rb").read(), w)[1]; assert J in (None, j), "box files of two strips"; J = j
    if J["scroll"] != s or strip.held(J): raise SystemExit(s + ": a part held back for the Grand Prize gives no labels")
    with ProcessPoolExecutor(JOBS) as e: R = [r for r in e.map(laid, [(w, r, J, p) for r, p in sorted(at.items())], chunksize=2) if r]
    C = f"{geo}/ct-{s}"; ct.get(ct.url(J["scan"]), C, np.unique(np.concatenate([r[1] for r in R]), axis=0), CONN); core = "fwd" if J["core"] == "-n" else "rev"; open(w + "/orders.tsv", "w").write("sheet\torder\n" + "".join(f"{r[0]}\t{core}\n" for r in R)); N = f"scribble-{'judge-' if P[D[0]['id']].get('judge') else ''}{s.lower()}-{part}" if part else f"painted-{s.lower()}"; O = f"{w}/{N}.zarr"
    def soft(*x):
        r = subprocess.run([sys.executable, H + "/../soft3d.py", w + "/sheets", C, "%.3f" % J["um"], w + "/maps", O, "--nets", "v3", "--order", w + "/orders.tsv", "--jobs", str(JOBS), *x], capture_output=True, text=True)
        if r.returncode: raise SystemExit("soft3d.py: " + r.stderr[-1500:])
        return r.stdout
    soft("--parts"); F = [[f"{c}/{f}" for f in os.listdir(c)] for c in glob.glob(O[:-5] + ".parts/*.*.*")]; A = J["air"][s]
    with ProcessPoolExecutor(JOBS) as e: Z = list(e.map(aired, [(f, C, A) for f in F], chunksize=2))
    print(soft().strip().split("\n")[-1]); print("off the papyrus (threshold %g): %d of %d labels at a face" % (A, sum(z[1] for z in Z), sum(z[0] for z in Z)))
    if part == "grown" and os.path.exists(f"{out}/{N[:-5]}line.zarr"): print("voxels that the lines know already:", apart(O, f"{out}/{N[:-5]}line.zarr"))
    json.dump(dict(scan=J["scan"].rstrip("/").split("/volumes/")[-1], voxel_um=J["um"], nets=["hand", "v3", "v4", "st"], kind="hand" + (" " + part if part else ""), source=dict(line="drawn by hand over the scan and the predictions of Reader V3, Reader V4 and Studio", grown="grown from lines drawn by hand, over ground where those readers' mean agrees with the line").get(part, "painted by hand on the predictions of Reader V3, Reader V4 and Studio"), pieces=[{k: d[k] for k in ("id", "done", "cut", "source", "saved", "bar_ink", "bar_no_ink", "reach_mm", "judge", "n") if k in d} for d in D], value="255 ink, 1 blank on the face, 2 blank by place, 0 not known; between where the edge of ink runs through a voxel"), open(O + "/.zattrs", "w"))
    if check:
        with ProcessPoolExecutor(JOBS) as e: n = np.sum([v for v in e.map(looked, [(w, r[0], O, J) for r in R]) if v], 0)
        q = lambda a, b: "%.4f" % (n[a] / max(n[a] + n[b], 1)); print(f"CHECK, a place every 8 pixels: ink in the volume is ink in the drawing {q(0, 1)} (drawing turned left to right: {q(6, 7)}), blank is blank {q(2, 3)} (turned {q(8, 9)}); of the ink drawn {n[0] / max(n[4], 1):.3f} came into the volume, of the blank {n[2] / max(n[5], 1):.3f}")
    if J["bar"]:
        import reserved; z = reserved.top(O) if shutil.which("zstd") else max(int(os.path.basename(f).split(".")[0]) for f in glob.glob(O + "/*.*.*")) * 128 + 127; print("highest labelled place z", z, "; the bar", J["bar"]); assert z < J["bar"], "above the bar"
    os.makedirs(out, exist_ok=True); f = f"{out}/{N}.tar"; subprocess.run(["tar", "cf", N + ".tar.t", N + ".zarr", N + "-c8.zarr", N + ".tsv"], check=True, cwd=w); shutil.move(f"{w}/{N}.tar.t", f + ".t"); os.replace(f + ".t", f); h = hashlib.sha256(open(f, "rb").read()).hexdigest(); open(f + ".sha256", "w", newline="\n").write(f"{h}  {N}.tar\n")
    [shutil.rmtree(q, True) for q in (f"{out}/{N}.zarr", f"{out}/{N}-c8.zarr")]; [shutil.move(f"{w}/{N}{x}", f"{out}/{N}{x}") if not os.path.exists(f"{out}/{N}{x}") else os.replace(f"{w}/{N}{x}", f"{out}/{N}{x}") for x in (".zarr", "-c8.zarr", ".tsv")]; shutil.rmtree(w)
    print(f"PAINTED {s}{' ' * bool(part)}{part}: {len(D)} pieces, {len(R)} pieces of the strip; ink {sum(r[2] for r in R):.3f} cm2, blank {sum(r[3] for r in R):.3f} cm2 on counted ground; {f}, {os.path.getsize(f) / 1e6:.1f} MB, {time.time() - t0:.0f} s", flush=True)
def main():
    A = [a for a in sys.argv[1:] if a != "--check"]; docs, raw, geo, out = A[:4]; D = documents(read(docs), {}); P = {p["id"]: p for f in sorted(glob.glob(raw + "/pieces*.json")) for p in json.load(open(f))}; D = {k: v for k, v in D.items() if not A[4:] or k in A[4:]}
    if M := {k: d for k, d in D.items() if d.get("form") == "scribble 2"}:   # (drawn on a whole strip: cut into pieces first)
        sys.path.insert(0, H + "/../scribble"); import carve; L, N = carve.carve(M, raw); D = {**{k: d for k, d in D.items() if k not in M}, **N}; P.update({p["id"]: p for p in L})
    if any("RESERVED" in k for k in D): raise SystemExit("a part held back for the Grand Prize gives no labels")
    if u := [k for k in D if k not in P]: raise SystemExit("not in pieces*.json: " + " ".join(u))
    if not D: raise SystemExit("no painted document found")
    if any(new(d) for d in D.values()):
        for k, d in D.items(): assert not new(d) or bool(d["judge"]) == bool(P[k]["judge"]), k + ": judge on the page, not in the list, or the other way round"
        X = {k: d for k, d in D.items() if new(d)}; D = {k: d for k, d in D.items() if not new(d)}; os.makedirs(out, exist_ok=True); beside(X, P, raw, out, "scribbled:")
        for s, j in sorted({(P[k]["scroll"], bool(P[k]["judge"])) for k in X}): [scroll(s, [X[k] for k in sorted(X) if (P[k]["scroll"], bool(P[k]["judge"])) == (s, j)], P, raw, geo, out, "--check" in sys.argv, q) for q in ("line", "grown")]
    for s in sorted({P[k]["scroll"] for k in D}): scroll(s, [D[k] for k in sorted(D) if P[k]["scroll"] == s], P, raw, geo, out, "--check" in sys.argv)
if __name__ == "__main__": main()
