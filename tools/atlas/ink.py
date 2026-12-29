"""ink.py DIR: the teachers on every patch of ATLAS-30K, both sides, in chunks (docs/labels.md). DIR holds parts/ xyz/ uv/ (meta.py, xyz.py, uv.py), flip/flips.csv, weights w/{v3.pth,v4.pth,ksa.pth,ksb.pth,studio.safetensors}, plan.json (plan.py) and optionally sides.json (id -> +n or -n and why, for patches the table leaves open).
Or, with DIR/strip.json, a laid strip in pieces (strip.py; ONESIDE=1: only its side facing the core, but in the boxes of BOTH=BOX,BOX both): only windows with ground that counts are read, out/CHUNK.parquet holds each piece's own ground (side facing the core and outer side), chunks of one box share the scan's pieces, and a finished box becomes vol/BOX.tar, its volume of labels. JOBSDIR: a folder of lists of chunks, taken as they come.
NETS=cn: instead of the three the organisers' canonical 2 um net (fine.py) on a finer scan of the same grid, FINE=its link (level 0 of the packed copy), on the strip's side facing the core; column cn_core, and out/fine-CHUNK.parquet with the map at 4.8 um.
NETS=v5: Reader V5 alone on level 1 of a 2.4 um scan (fine.py), column v5_core: maps only, never labels.
Env: MAPS (a folder that keeps every patch's maps on its own raster, ID.npz: v3, v4, st from -n, v3r, v4r, str from +n), INKSDK, SOFT3D (tools/soft3d.py), NETS (v3,v4,st,ksa,ksb), JOBS, UNTIL (unix time: no chunk begins after it), LIVE (chunks at a time), ATLAS_TMP and ATLAS_CT (folders for what passes through, in memory where the disk is slow; ATLAS_CT may name several with : between, the first with room is taken).
The stages run beside one another: the CT's pieces; 17 layers a patch; the windows laid out; V3's build and Studio, each in its own line on the same card; the corpus' flat pictures (out/CHUNK.parquet) and the soft labels' parts (tools/soft3d.py --parts, the plain mean of V3, V4 and Studio on the written side; a patch whose side nobody knows is laid both ways, ID and ID~r). A chunk's CT, layers and maps go when it is done; done/CHUNK.json stays."""
import json, os, pickle, shutil, subprocess, sys, threading, time, queue, csv, zlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, H + "/.."]
import ct, flat, nets, patch, zr
from uv import Flat
from strip import Strip, held
D = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else "."; TMP = os.environ.get("ATLAS_TMP") or "/dev/shm"; JOBS = int(os.environ.get("JOBS", "24")); NETS = os.environ.get("NETS", "v3,v4,st,ksa,ksb").split(","); X = os.environ.get("INKSDK", ""); T0 = time.time()
CK = dict(cn="canon.ckpt", v5="reader-v5.pt", v3="v3.pth", v4="v4.pth", ksa="ksa.pth", ksb="ksb.pth", st="studio.safetensors"); ORDER = json.loads(os.environ.get("ORDER", '{"v3":"f","v4":"f","st":"f","ksa":"f","ksb":"f"}'))   # f: the net reads layer 0 first when the papyrus is first (settled on labelled patches, docs/labels.md)
ST = Strip(sys.argv[1]) if len(sys.argv) > 1 and os.path.exists(sys.argv[1] + "/strip.json") else None   # a laid strip (strip.py) in place of the corpus
JUDGE = ST.J.get("judge") if ST else None   # [A, B]: labels of that ground alone, for judging
if JUDGE: os.environ["TOP"] = "%d:%d" % tuple(JUDGE)
RSV = bool(ST) and held(ST.J)   # a part held back for the Grand Prize: maps only, called RESERVED, no labels whatever the plan says
V5 = "v5" in NETS; CN = "cn" in NETS or V5; GAVE = [k for k in NETS if k in ("v3", "v4", "st", "cn", "v5")]   # the nets of the mean that becomes labels (KALAMOS S's maps are written beside it only)
if CN and (len(NETS) != 1 or not ST or not os.environ.get("ONESIDE") or os.environ.get("BOTH")): raise SystemExit("the fine net goes alone, on a strip, on its side facing the core: its maps are never mixed with the others'")
RIM = int(os.environ.get("RIM", "16")); STX = os.environ.get("STX", "").split(); V4X = os.environ.get("V4X", "").split()   # V4X: "--prec 16bit" from nwc 3d1f40b on (Reader V4's maps between its layers in 16 bits, as V3's are by default); KALAMOS S's two nets take the same (four strips on a 3090: at most .014 off 32 bits)
BOTH = os.environ.get("BOTH", "").split(",") if os.environ.get("ONESIDE") else None   # ONESIDE=1: of a strip only the side that faces the core is read, but in the boxes named in BOTH (drawn by lot: both.py) both
CUT = next((f for f in [os.environ.get("MAX_CUT") or os.path.join(os.path.dirname(zr.BOX), "cut" + (".exe" if os.name == "nt" else ""))] if os.path.exists(f)), None)   # (src/cut.c beside box; without it numpy cuts, as before)
def reads(t):
    """the sides read of a piece: 0 the +n side, 1 the -n side"""
    return (0, 1) if not ST or BOTH is None or t["box"] in BOTH else (0 if ST.J["core"] == "+n" else 1,)
def say(*a): print("%6.0f" % (time.time() - T0), *a, flush=True)
def name(t): return f"{t['file']}_{t['row']}"
def fitted(a):
    t, w = a; p = patch.Patch((ST or patch.Store(D + "/xyz"))(t["file"], t["row"]), t["voxel_um"])
    if ST: k, p.lab = ST.pixels(t["row"], p.H, p.W, p.px); p.ok &= k; p.lab &= p.ok & (not RSV)
    c = 128 if "ash2txt" in t["scan"] else 64; Z = p.places()
    if ST and ST.J["bar"] and not Z[:, 0].max() < ST.J["bar"] - 8: return None   # (above the bar with its rim and depth: left out before anything is fetched)
    K = patch.chunks(Z, c); pickle.dump(p, open(f"{w}/{name(t)}.p", "wb"), 4); return K
def drawn(a):
    from zr import read
    t, w, c = a; p = pickle.load(open(f"{w}/{name(t)}.p", "rb")); L, f = p.cut(CUT, c) if CUT else p.layers(lambda *b: read(c, *b)); np.save(f"{w}/{name(t)}.L.npy", L); t.get("pic") and np.save(f"{w}/{name(t)}.mid.npy", L[:, -p.y0:-p.y0 + p.H, -p.x0:-p.x0 + p.W]); 
    k = np.pad(p.ok, ((-p.y0, p.y1 - p.H), (-p.x0, p.x1 - p.W))); s = [i for i, (y, x) in enumerate((y, x) for y in p.ty for x in p.tx) if k[y - p.y0:y - p.y0 + 384, x - p.x0:x - p.x0 + 384].any()] if ST else list(range(len(p.ty) * len(p.tx)))   # windows with ground that counts
    if ST:   # Studio's windows (128 every 64, the middle 96 are used) that reach such ground: the rest of the raster is not shown to it
        m = np.zeros(k.shape, bool)
        for y in range(0, k.shape[0] - 127, 64):
            for x in range(0, k.shape[1] - 127, 64):
                if k[y + 16:y + 112, x + 16:x + 112].any(): m[y:y + 128, x:x + 128] = True
        np.save(f"{w}/{name(t)}.S.npy", k if nets.TILE else m)   # (nets.asked chooses the windows itself)
    return p.y0, p.x0, p.y1, p.x1, p.ty, p.tx, f.mean(1) if f.size else np.zeros(49), s
def side(t, prof):
    """the side held to be written, and why"""
    s = SIDES.get(t["id"]); return tuple(s) if s else ("", "")
def laid(a):
    """one patch's maps: windows blended, on the raster (for the labels) and on the corpus' flat picture"""
    t, w, i0, S, sel = a; p = pickle.load(open(f"{w}/{name(t)}.p", "rb")); n = len(sel); R = {}; Q = reads(t); h = np.s_[-p.y0:-p.y0 + p.H, -p.x0:-p.x0 + p.W]
    for k in NETS:
        for i_, s in enumerate(Q):
            if k in ("cn", "v5"): m = np.load(f"{w}/{name(t)}.cn.npy"); p.ok &= m > 0; p.lab &= (m > 0) & (k != "v5"); R[k, s] = np.clip((m.astype(np.float32) - 1) / 254, 0, 1); continue
            if k == "st": m = (np.load(f"{w}/st.{S}.{s}.npy").astype(np.float32) - 1) / 254
            else: m = nets.blend(p, [q[:, ::-1] if s else q for q in np.load(f"{w}/{k}.npy", mmap_mode="r")[i0 + i_ * n:i0 + i_ * n + n]], sel)
            R[k, s] = np.clip(m[h], 0, 1)
    if "ksa" in NETS:   # KALAMOS S: the mean of its two nets' logits, as in its authors' program
        l = lambda q: np.log(np.clip(q, 1 / 508, 1 - 1 / 508) / (1 - np.clip(q, 1 / 508, 1 - 1 / 508)))
        for s in Q: R["ks", s] = 1 / (1 + np.exp(-(l(R.pop(("ksa", s))) + l(R.pop(("ksb", s)))) / 2))
    from scipy import ndimage as ndi
    far = ndi.distance_transform_edt(np.pad(p.ok, 1))[1:-1, 1:-1]
    if ST: return striped(t, w, p, R, far)
    u, tri, W_, H_ = Flat(D + "/uv")(t["file"], t["row"]); rc = flat.lay(u, tri, W_, H_); inn = np.isfinite(rc[0]); q8 = lambda m: np.where(inn, np.clip(np.rint(1 + 254 * m), 1, 255), 0).astype(np.uint8); o = {}
    for s, e in ((0, "pos"), (1, "neg")):
        f = {k: flat.pick(R[k, s], rc, p.px) for k in ("v3", "v4", "st", "ks") if (k, s) in R}; o["mean_" + e] = q8(np.mean([f[k] for k in ("v3", "v4", "st")], 0)).tobytes()
        for k, m in f.items(): o[f"{k}_{e}"] = q8(m).tobytes()
    if t.get("pic"): M = np.load(f"{w}/{name(t)}.mid.npy"); os.makedirs(D + "/pics", exist_ok=True); np.savez_compressed(f"{D}/pics/{t['id']}.npz", ct=q8(flat.pick(M[7:10].mean(0) / 255, rc, p.px)), **{k: np.frombuffer(v, np.uint8).reshape(H_, W_) for k, v in o.items()})
    o["mask"] = np.where(inn, np.where(flat.pick(far.astype(np.float32), rc, p.px) >= RIM, 2, 1), 0).astype(np.uint8).tobytes(); keep = p.ok & (far >= RIMLAB); u8 = lambda m: np.where(keep, np.clip(np.rint(1 + 254 * m), 1, 255), 0).astype(np.uint8)
    np.savez(f"{w}/maps/{t['id']}.npz", **{k: u8(R[k, 1]) for k in ("v3", "v4", "st")}, **{k + "r": u8(R[k, 0]) for k in ("v3", "v4", "st")}); g = patch.Store(D + "/xyz")(t["file"], t["row"]); import tifffile; d = f"{w}/sheets/{t['id']}"; os.makedirs(d)
    for c, k in enumerate("zyx"): tifffile.imwrite(f"{d}/{k}.tif", np.nan_to_num(g[..., c], nan=-1).astype(np.float32))
    json.dump(dict(scale=[.5, .5], format="tifxyz", type="seg", uuid=t["id"]), open(d + "/meta.json", "w")); k = keep; r = [float(np.corrcoef(R[a, s][k], R[b, s][k])[0, 1]) if k.sum() > 99 else 0. for s in (0, 1) for a, b in (("v3", "v4"), ("v3", "st"), ("v4", "st"))]
    return dict(width=W_, height=H_, **o), dict(over=[float((np.mean([R[k_, s] for k_ in ("v3", "v4", "st")], 0)[k] > .5).mean()) if k.any() else 0. for s in (0, 1)], r=r, cm2=float(k.sum() * (patch.UMP * 1e-4) ** 2))
RIMLAB = int(os.environ.get("RIMLAB", "8"))
def striped(t, w, p, R, far):
    """a strip's piece: its own ground, a pixel 9.362 um (8 a node where the scan's voxel is that, else voxel / 9.362 times as many), steps of 1/63; and its sheet and maps for the labels"""
    import tifffile; r0, c0 = divmod(t["row"], 1000000); a, b, c, e = ST.own(t["row"]); g = lambda i, v: round((i + v) * 4 * p.px) - round(i * 4 * p.px); a, b, c, e = g(r0, a), min(g(r0, b), p.H), g(c0, c), min(g(c0, e), p.W); q = np.s_[a:b, c:e]; core = 0 if ST.J["core"] == "+n" else 1; K = [k for k in ("v3", "v4", "st", "ks", "cn", "v5") if (k, core) in R]; o = {}; Q = [s for s in (core, 1 - core) if (K[0], s) in R]
    for s, n in zip(Q, ("core", "outer")):
        for k in K: v = np.where(p.ok, 1 + 4 * np.rint(63 * R[k, s]), 0).astype(np.uint8); o[f"{k}_{n}"] = v[q].tobytes(); v[q] = 0; o[f"{k}_{n}_rim"] = v.tobytes()   # (_rim: the whole raster but the piece's own ground, for fade.py: no seams between neighbours)
    o["mask"] = np.where(p.ok[q], np.where(far[q] >= RIM, 2, 1), 0).astype(np.uint8).tobytes(); keep = p.lab & (far >= RIMLAB); u8 = lambda m: np.where(keep, np.clip(np.rint(1 + 254 * m), 1, 255), 0).astype(np.uint8); T3 = tuple(GAVE)
    if keep.any():
        np.savez(f"{w}/maps/{t['id']}.npz", **{k + "r" * (1 - s): u8(R[k, s]) for k in T3 for s in Q}); g = ST(0, t["row"]); d = f"{w}/sheets/{t['id']}"; os.makedirs(d); json.dump(dict(scale=[.5, .5], format="tifxyz", type="seg", uuid=t["id"]), open(d + "/meta.json", "w"))
        for i, k in enumerate("zyx"): tifffile.imwrite(f"{d}/{k}.tif", np.nan_to_num(g[..., i], nan=-1).astype(np.float32))
    k = p.ok & (far >= RIMLAB); r = [float(np.corrcoef(R[x, s][k], R[y, s][k])[0, 1]) if k.sum() > 99 else 0. for s in Q for x, y in (("v3", "v4"), ("v3", "st"), ("v4", "st")) if x in GAVE and y in GAVE]
    return dict(top=round(r0 * 4 * p.px) + a, left=round(c0 * 4 * p.px) + c, height=b - a, width=e - c, ptop=round(r0 * 4 * p.px), pleft=round(c0 * 4 * p.px), pheight=p.H, pwidth=p.W, **o), dict(over=[float((np.mean([R[x, s] for x in T3], 0)[k] > .5).mean()) if k.any() else 0. for s in Q], r=r, cm2=float(p.ok[q].sum() * (patch.UMP * 1e-4) ** 2), lab=bool(keep.any()))
def aired(a):
    """tools/airink.py's rule on the sheets' parts of one cell: face labels with no papyrus under them go. T None: only the CT's histogram round the labels"""
    sys.argv[1:] = "-", "-", "-"; import airink; from numcodecs import Zstd; from scipy import ndimage as ndi; F, airink.C, T = a; q = airink.ct(airink.key(os.path.dirname(F[0]))); c = np.s_[3:-3, 3:-3, 3:-3]; n = [0, 0]; h = np.zeros(256, int)
    if T is not None: q = q > T; p = q[c] | q[2:-4, 3:-3, 3:-3] | q[4:-2, 3:-3, 3:-3] | q[3:-3, 2:-4, 3:-3] | q[3:-3, 4:-2, 3:-3] | q[3:-3, 3:-3, 2:-4] | q[3:-3, 3:-3, 4:-2]
    for f in F:
        v = np.frombuffer(Zstd().decode(open(f, "rb").read()), np.uint8).reshape(128, 128, 128).copy(); m = (v > 0) & (v != 2)
        if not m.any(): continue
        if T is None: h += np.histogram(q[c][ndi.binary_dilation(m, iterations=4)], 256, (0, 256))[0]; continue
        g = m & ~p; v[g] = 0; open(f + ".t", "wb").write(Zstd(3).encode(v.tobytes())); os.replace(f + ".t", f); n[0] += int(m.sum()); n[1] += int(g.sum())
    return *n, h
def otsu(h): h = h.astype(float); h[0] = 0; x = np.arange(256); w = h.cumsum(); s = (h * x).cumsum(); return float(np.argmax((s[-1] * w / w[-1] - s) ** 2 / np.maximum(w * (w[-1] - w), 1)))
def volume(b, B):
    """a box is whole: its parts become its volume of labels, VOL/BOX.tar (soft3d.py's cells: where sheets meet, the mean), steps of 8 of 254"""
    P = f"{D}/lab/{b}.parts"; V = D + "/vol"; T = f"{D}/lab/{b}.t"; os.makedirs(V, exist_ok=True)
    if not os.path.isdir(P): say("no labels in", b); return
    t0 = time.time(); [shutil.rmtree(f"{D}/lab/{b}{k}", True) for k in (".t", ".zarr", "-c8.zarr")]; os.makedirs(T + "/none"); os.makedirs(T + "/ct"); L = [json.load(open(f"{P}/{f}")) for f in os.listdir(P) if f[-5:] == ".json"]; ct.meta(ct.url(ST.J["scan"]), T + "/ct"); O = f"{D}/lab/{b}.zarr"
    r = subprocess.run([sys.executable, os.environ.get("SOFT3D", H + "/../soft3d.py"), T + "/none", T + "/ct", "%.3f" % ST.J["um"], T + "/none", O, "--step", "8", "--jobs", str(max(2, JOBS // 3))], capture_output=True, text=True)
    if r.returncode: say("VOLUME FAILED", b, r.stderr[-800:]); return
    json.dump(dict(scan=ST.J["scan"].rstrip("/").split("/volumes/")[-1], voxel_um=ST.J["um"], nets=["canonical-2um"] if CN else GAVE, **(dict(read_from=os.environ["FINE"].rstrip("/").split("/volumes/")[-1]) if CN else {}), kind="soft", studio_window=nets.TILE or "128", value="1 + 254 p, p the plain mean of the nets, not stretched; 0 not known, 2 blank by place"), open(O + "/.zattrs", "w"))
    K = ("read_cm2", "face_cm2", "p", "against", "over", "against_over", "median", "p90"); open(f"{D}/lab/{b}.tsv", "w", newline="\n").write("sheet\torder\t" + "\t".join(K) + "\n" + "".join(l["sheet"] + "\t" + l["order"] + "".join("\t%.5f" % l[k] for k in K) + "\n" for l in sorted(L, key=lambda l: l["sheet"])))
    subprocess.run(["tar", "cf", f"{V}/{b}.tar.t", "-C", D + "/lab", b + ".zarr", b + "-c8.zarr", b + ".tsv"], check=True); mb = os.path.getsize(f"{V}/{b}.tar.t") / 1e6; whole(b, V); [shutil.rmtree(q) for q in (P, T, O, O[:-5] + "-c8.zarr")]; os.remove(f"{D}/lab/{b}.tsv")
    say("VOLUME", b, len(B), "chunks,", len(L), "pieces, read %.0f cm2, with a face %.0f; %.0f MB, %.0f s" % (sum(l["read_cm2"] for l in L), sum(l["face_cm2"] for l in L), mb, time.time() - t0))
MADE, ONE = set(), threading.Lock()
def once(b, B):
    """volume(), once a box in one run: from the box's last chunk, or, where all its chunks were done by a run that was ended before the volume was whole, when that box is passed over (29 December 2026: a box of PHerc0800 hung for 95 minutes)"""
    with ONE:
        if b in MADE: return
        MADE.add(b)
    volume(b, B)
def whole(b, V):
    """VOL/BOX.tar.t becomes VOL/BOX.tar; with TOP=Z or Z:END (heights in the scan's voxels) it is cut there first (way/cuttop.py): BOX.tar for teaching ends 3 mm below Z, BOX.HELDOUT-TOP.tar begins at it, ends at END and is for judging only. So a volume that holds both never leaves this machine"""
    top = os.environ.get("TOP")
    if not top: return os.replace(f"{V}/{b}.tar.t", f"{V}/{b}.tar")
    from way import cuttop; q = f"{D}/lab/{b}.cut"; shutil.rmtree(q, True); os.makedirs(q); os.replace(f"{V}/{b}.tar.t", f"{q}/{b}.tar"); say("CUT", cuttop.cut(top, 3., q + "/o", f"{q}/{b}.tar")); h = f"{q}/o/HELDOUT-TOP/HELDOUT-TOP-{b}.tar"
    if os.path.exists(h): os.replace(h, f"{V}/{b}.HELDOUT-TOP.tar")
    if os.path.exists(f"{q}/o/{b}.tar") and not JUDGE: os.replace(f"{q}/o/{b}.tar", f"{V}/{b}.tar")
    else: say(f"no labels in {b} below the cut")
    shutil.rmtree(q)
SIDES = {}
def sides():
    f = {r["id"]: r["flip"] for r in csv.DictReader(open(D + "/flip/flips.csv"))}; o = {i: ({"0": "+n", "1": "-n"}[v], "table") for i, v in f.items() if v in ("0", "1")}
    if os.path.exists(D + "/sides.json"):
        for i, v in json.load(open(D + "/sides.json")).items(): o.setdefault(i, tuple(v))
    return o
def main():
    ST or SIDES.update(sides()); PLAN = json.load(open(D + "/plan.json")); UNTIL = float(os.environ.get("UNTIL", "1e12")); [os.makedirs(D + "/" + k, exist_ok=True) for k in ("done", "out", "lab", "ct")]; A, B_, C, QF, QS = (queue.Queue(1) for _ in range(5)); nice = getattr(os, "nice", int); pool = ProcessPoolExecutor(JOBS, initializer=nice, initargs=(8,)); pool2 = ProcessPoolExecutor(JOBS, initializer=nice, initargs=(8,)); bad = []
    def guard(f):
        def g():
            try: f()
            except BaseException as e: import traceback; bad.append(e); traceback.print_exc(); sys.stderr.flush(); [p.terminate() for q in (pool, pool2) for p in list(q._processes.values())]; os._exit(3)
        return g
    LIVE = threading.Semaphore(int(os.environ.get("LIVE", "7")))   # chunks at a time from the first stage to the last (memory)
    def todo():
        """the plan's chunks; with JOBSDIR the lists of chunks in that folder instead (NAME.json, in the order of their names, taken as they come; a file STOP ends it)"""
        J = os.environ.get("JOBSDIR")
        if not J: yield from PLAN; return
        import serve
        for L in serve.lists(J): BOX.update({c["name"]: [e["name"] for e in L if e.get("box") == c.get("box")] for c in L if c.get("box")}); yield from L
    BOX = {c["name"]: [] for c in PLAN if c.get("box")}; [BOX[c["name"]].extend(e["name"] for e in PLAN if e["box"] == c["box"]) for c in PLAN if c.get("box")]
    def one():   # the CT
        for c in todo():
            n = c["name"]
            if RSV != ("-RESERVED-" in n) or bool(JUDGE) != ("-JUDGE-" in n): raise SystemExit(n + ": a reserved part's pieces, and only they, are called RESERVED; those of a slab for judging JUDGE")
            if os.path.exists(f"{D}/done/{n}.json"):
                B = BOX.get(n); b = c.get("box")
                if ST and not RSV and B and n == B[-1] and all(os.path.exists(f"{D}/done/{e}.json") for e in B) and os.path.isdir(f"{D}/lab/{b}.parts"): say("volume still to be made:", b); once(b, B)
                continue
            if time.time() > UNTIL: say("time is up before", n); break
            while not ST and not all(os.path.exists(f"{D}/{k}/{f}.idx.npy") for k in ("xyz", "uv") for f in {t["file"] for t in c["t"]}): time.sleep(3)   # (still being fetched)
            LIVE.acquire(); w = f"{TMP}/{n}"; shutil.rmtree(w, True); os.makedirs(w + "/maps"); os.makedirs(w + "/sheets"); t0 = time.time(); K = list(pool.map(fitted, [(t, w) for t in c["t"]], chunksize=4)); up = [t["id"] for t, k in zip(c["t"], K) if k is None]
            if up: say("LEFT OUT, above the bar:", n, *up); c["t"] = [t for t, k in zip(c["t"], K) if k is not None]; K = [k for k in K if k is not None]
            if not K: say("FAILED", n, "lies above the bar"); shutil.rmtree(w); LIVE.release(); continue
            K = np.unique(np.concatenate(K), axis=0); t1 = time.time(); g0 = ct.GOT[1]; d = f"{D}/ct/{n}"; PL = os.environ.get("ATLAS_CT", D + "/ct").split(":"); r = next((q for q in PL if shutil.disk_usage(q).free > len(K) * 64 ** 3 + 1.5e9), PL[-1]) + f"/{n}.raw"; t2 = t1
            if c.get("box"): r = next((f"{q}/{c['box']}.raw" for q in PL if os.path.isdir(f"{q}/{c['box']}.raw")), os.path.dirname(r) + f"/{c['box']}.raw")   # (chunks of one box share its pieces)
            full = lambda k: os.path.exists(f := r + "/c/%d/%d/%d" % tuple(k)) and os.path.getsize(f) in (64 ** 3, 128 ** 3); K = np.array([k for k in K if not full(k)]).reshape(-1, 3)   # (what an interrupted run left is used)
            if len(K): ct.get(ct.url(c["t"][0]["scan"]), d, K, int(os.environ.get("STREAMS", "96"))); t2 = time.time(); list(pool.map(ct.plain, ct.blocks(d, r, K))); shutil.rmtree(d)
            if CN: import fine; fine.fetch(pool, c["t"], w, os.path.dirname(r) + f"/{c['box']}.fine", say)
            d = r; st = dict(name=n, n=len(c["t"]), pieces=len(K), gb=(ct.GOT[1] - g0) / 1e9, fit_s=t1 - t0, ct_s=t2 - t1, plain_s=time.time() - t2); say("ct", n, len(K), "pieces %.2f GB, fit %.0f s, fetch %.0f s, plain %.0f s" % (st["gb"], st["fit_s"], st["ct_s"], st["plain_s"])); A.put((c, w, d, st))
        A.put(None)
    def two():   # layers
        while (x := A.get()):
            c, w, d, st = x; t0 = time.time(); G = list(pool2.map(drawn, [(t, w, d) for t in c["t"]], chunksize=2)); st["draw_s"] = time.time() - t0; say("layers", c["name"], "%.0f s" % st["draw_s"]); B_.put((c, w, d, st, G))
        B_.put(None)
    def three():   # what the nets read, side by side in files, while the card is still at the chunk before
        while (x := B_.get()):
            c, w, d, st, G = x; t0 = time.time()
            if CN: [os.remove(f"{w}/{name(t)}.L.npy") for t in c["t"]]; st.update(sides=1, mosaic_s=0, inner=0, studio="-", windows=0, net_s={}); [q_.put(dict(x=(c, w, d, st, G, np.arange(len(G) + 1)), Q=reads(c["t"][0]), W=None, Y=None, S=[], KS=[], left=len(CARD), t=time.time())) for q_, _ in CARD]; continue
            N = [len(g[7]) for g in G]; Q = reads(c["t"][0]); assert all(reads(t) == Q for t in c["t"]); nq = len(Q); st["sides"] = nq; I = np.r_[0, np.cumsum(N) * nq]; W = nets.Mosaic(int(I[-1]), w + "/W.u8"); S = []; KS = []
            for t, g, i, n in zip(c["t"], G, I, N):
                L = np.load(f"{w}/{name(t)}.L.npy", mmap_mode="r" if nets.TILE else None); M = L[::-1, :, ::-1]; k = 0; P_ = [(y, x_) for y in g[4] for x_ in g[5]]   # M: from the -n side, the papyrus first again
                for j in g[7]:
                    for y, x_ in (P_[j],): q = L[:, y - g[0]:y - g[0] + 384, x_ - g[1]:x_ - g[1] + 384]; [W.put(i + e * n + k, q[::-1, :, ::-1] if s else q) for e, s in enumerate(Q)]; k += 1
                S += [(L, M)[s] for s in Q]
                if ST: m = np.load(f"{w}/{name(t)}.S.npy"); KS += [(m, m[:, ::-1])[s] for s in Q]
            W.V.flush(); Y = nets.Board(S, KS or None, w + "/st.u8") if nets.TILE and "st" in NETS else None; st["mosaic_s"] = time.time() - t0; st["inner"] = nets.INNER; st["studio"] = nets.TILE or "128"; st["windows"] = int(I[-1]); st["net_s"] = {}
            if Y or "st" not in NETS: L = M = S = KS = q = None; [os.remove(f"{w}/{name(t)}.L.npy") for t in c["t"]]   # (laid out: twice in memory is once too often)
            x = dict(x=(c, w, d, st, G, I), Q=Q, W=W, Y=Y, S=S, KS=KS, left=len(CARD), t=time.time()); [q_.put(x) for q_, _ in CARD]; x = W = Y = S = KS = L = M = q = None   # (whoever reads a file last is to free its memory)
        [q_.put(None) for q_, _ in CARD]
    FLAT = [k for k in NETS if k != "st"]; CARD = [(q_, K) for q_, K in ((QF, FLAT), (QS, ["st"] * ("st" in NETS))) if K]; MU = threading.Lock(); going = [len(CARD)]
    def part(q_, K):
        """V3's build, or Studio, each in a line of its own on the same card: V3 and V4 wait for the host most of their time, and the card reads Studio's windows meanwhile (one after the other a chunk took a quarter longer). Whoever ends a chunk last hands it on"""
        while (x := q_.get()):
            c, w, d, st, G, I = x["x"]; Q = x["Q"]; nq = len(Q)
            for k in K:
                t1 = time.time()
                if k in ("cn", "v5"): import fine; fine.read(pool2, X, f"{D}/w/{CK[k]}", c["t"], w, d[:-4] + ".fine", ST, say)
                elif k == "st":
                    if x["Y"]: o, log = nets.board(X, f"{D}/w/{CK[k]}", x["Y"], ORDER[k], extra=STX); x["Y"].remove()
                    else: o, log = nets.studio(X, f"{D}/w/{CK[k]}", x["S"], ORDER[k], extra=STX, keep=x["KS"] or None)
                    for j, m in enumerate(o): s = Q[j % nq]; np.save(f"{w}/st.{j // nq}.{s}.npy", m[:, ::-1] if s else m)
                else: o, log = nets.flat(X, f"{D}/w/{CK[k]}", x["W"], ORDER[k], batch=int(os.environ.get("BATCH", "2")), extra=() if k == "v3" else V4X); np.save(f"{w}/{k}.npy", o)
                o = m = None; st["net_s"][k] = round(time.time() - t1, 1)
            if q_ is QF and x["W"] is not None: x["W"] = None; os.remove(w + "/W.u8")
            with MU: x["left"] -= 1; last = not x["left"]
            if not last: continue
            x["S"] = x["KS"] = None; [os.remove(f) for t in c["t"] if os.path.exists(f := f"{w}/{name(t)}.L.npy")]; say("nets", c["name"], st["windows"], "windows", st["net_s"], "all %.0f s" % (time.time() - x["t"])); C.put(x["x"])
        with MU: going[0] -= 1; end = not going[0]
        if end: nets.close(); C.put(None)
    def four():   # the flat pictures and the labels
        import pyarrow as pa, pyarrow.parquet as pq
        AT = json.load(open(D + "/air.json")) if os.path.exists(D + "/air.json") else {}
        while (x := C.get()):
            c, w, d, st, G, I = x; t0 = time.time(); n = c["name"]; R = list(pool.map(laid, [(t, w, int(i), j, g[7]) for j, (t, i, g) in enumerate(zip(c["t"], I, G))], chunksize=2)); rows = []
            for t, g, (o, q) in zip(c["t"], G, R):
                if ST: rows.append(dict(id=t["id"], grade=ST.J["grade"], z=t["z"], **o)); q["prof"] = [round(float(v), 1) for v in g[6]]; continue
                s = side(t, g[6]); rows.append(dict(id=t["id"], scroll=t["scroll"], scan=t["scan"], voxel_um=round(t["voxel_um"], 3), written_side=s[0], written_side_from=s[1], **o, ct_profile=np.clip(np.rint(g[6]), 0, 255).astype(np.uint8).tobytes())); q["prof"] = [round(float(v), 1) for v in g[6]]
            T_ = pa.Table.from_pylist(rows); T_ = T_.replace_schema_metadata(dict(scan=c["t"][0]["scan"].rstrip("/").split("/volumes/")[-1], voxel_um="%.3f" % c["t"][0]["voxel_um"], studio_window=st["studio"], nwc=os.environ.get("NWC_REV", ""), v4_prec=" ".join(V4X), nets=" ".join(NETS), sides="core outer" if st["sides"] == 2 else "core", **(dict(fine_scan=os.environ["FINE"].rstrip("/").split("/volumes/")[-1], **(dict(v5="reader-v5 (CC BY-NC 4.0), 21 layers 4.8 um apart, shrunk to .625, one pass") if V5 else dict(cn="canonical_2um r152-3ddec-v2-l5-epoch13"))) if CN else {}), **(dict(judge="z %d to %d, right below the bar: for judging nets, never train on it" % tuple(JUDGE)) if JUDGE else {}), **(dict(reserved="top third held back for the Grand Prize: never train on it") if RSV else {}))) if ST else T_   # (which scan the maps were read from, in the file itself)
            if CN and not V5: import fine; fine.out(c["t"], w, f"{D}/out/fine-{n}.parquet", T_.schema.metadata)
            pq.write_table(T_, f"{D}/out/{n}.parquet.t", compression="zstd", compression_level=6, row_group_size=32, use_dictionary=False); os.replace(f"{D}/out/{n}.parquet.t", f"{D}/out/{n}.parquet"); st["lay_s"] = time.time() - t0; t1 = time.time(); od = ["sheet\torder"]
            for t in c["t"]:
                if RSV or not t["lab"] or not os.path.exists(f"{w}/maps/{t['id']}.npz"): continue   # held back: published, but in no volume of labels
                s = ST.J["core"] if ST else side(t, None)[0]; od.append(t["id"] + "\t" + ("fwd" if s == "-n" else "rev"))
                if not s: os.symlink(f"{w}/sheets/{t['id']}", f"{w}/sheets/{t['id']}~r"); os.symlink(f"{w}/maps/{t['id']}.npz", f"{w}/maps/{t['id']}~r.npz"); od.append(t["id"] + "~r\tfwd")
            open(w + "/orders.tsv", "w").write("\n".join(od) + "\n"); s = c["t"][0]["scroll"]; O = f"{D}/lab/{c['box']}.zarr" if ST else f"{D}/lab/atlas-{s.lower()}.zarr"; r = None if len(od) < 2 else subprocess.run(["nice"] * (os.name == "posix") + [sys.executable, os.environ.get("SOFT3D", H + "/../soft3d.py"), w + "/sheets", d, "%.3f" % c["t"][0]["voxel_um"], w + "/maps", O, "--order", w + "/orders.tsv", "--jobs", str(JOBS), "--parts", *(["--nets", "cn"] if CN else [])], capture_output=True, text=True)
            if r: open(f"{D}/done/{n}.soft3d.txt", "w").write(r.stdout + r.stderr)
            if r and not ST and os.path.isdir(O) and not os.path.exists(O + "/.zattrs"): json.dump(dict(scan=c["t"][0]["scan"].rstrip("/").split("/volumes/")[-1], nets=GAVE, kind="soft", value="the plain mean of the nets"), open(O + "/.zattrs", "w"))   # (every volume of labels names its nets: tools/labelnets.py)
            if r and r.returncode: say("SOFT3D FAILED", n, r.stderr[-800:])
            st["soft_s"] = time.time() - t1; t1 = time.time(); P = O[:-5] + ".parts"; ids = {l.split("\t")[0] for l in od[1:]}; F = [[f"{P}/{k}/{q}" for q in os.listdir(f"{P}/{k}") if q in ids] for k in os.listdir(P) if k[-5:] != ".json"] if len(od) > 1 and os.path.isdir(P) else []; F = [f for f in F if f]; z = []
            if F:
                if s not in AT: AT[s] = otsu(sum(h for _, _, h in pool.map(aired, [(f, d, None) for f in F[::max(1, len(F) // 200)]], chunksize=2))); json.dump(AT, open(D + "/air.json", "w"))
                z = list(pool.map(aired, [(f, d, AT[s]) for f in F], chunksize=4))
            st["air"] = [AT.get(s), int(sum(a[0] for a in z)), int(sum(a[1] for a in z))]; st["air_s"] = time.time() - t1; st["q"] = {t["id"]: q for t, (_, q) in zip(c["t"], R)}; st["bytes"] = os.path.getsize(f"{D}/out/{n}.parquet"); json.dump(st, open(f"{D}/done/{n}.json.t", "w")); os.replace(f"{D}/done/{n}.json.t", f"{D}/done/{n}.json"); os.environ.get("MAPS") and shutil.copytree(w + "/maps", os.environ["MAPS"], dirs_exist_ok=True); shutil.rmtree(w); B = BOX.get(n); b = B is None or all(os.path.exists(f"{D}/done/{e}.json") for e in B)
            if b: shutil.rmtree(d); shutil.rmtree(d[:-4] + ".fine", True)
            if b and ST and not RSV: once(c["box"], B)
            LIVE.release(); say("DONE", n, st["n"], "patches; lay %.0f, soft %.0f, air %.0f s;" % (st["lay_s"], st["soft_s"], st["air_s"]), "%.0f MB; air T %s, off the papyrus %d of %d" % (st["bytes"] / 1e6, st["air"][0], st["air"][2], st["air"][1]))
    T = [threading.Thread(target=guard(f)) for f in (one, two, three, *(lambda a=a: part(*a) for a in CARD), four)]; [t.start() for t in T]; [t.join() for t in T]; say("INKEND")
if __name__ == "__main__": main()
