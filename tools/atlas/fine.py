"""fine.py: a laid strip's pieces read by the organisers' canonical 2 um net on a finer scan of the same scroll (ink.py, NETS=cn). FINE: the link of the plain scan, whose packed copy is read (ct.url: voxel for voxel the plain one; the mirror's quality 8 copies lose a seventh of the strokes). FINE_AT "K,O": voxel of the fine scan = K x the strip's voxel + O ("4,1.5": its level 2 against its level 0). NETS=v5 with "1,0" and the strip's own level: the same pixels and layers of 4.8 um, drawn up from 9.6 um voxels (what the net does without the finer scan).
A piece is 88 of its 92 nodes, 32 pixels a node: 2,816 pixels = 7 windows of 512, one every 384, and the 80 nodes that are its own lie 128 pixels inside. 62 layers a voxel apart, papyrus first, the side that is read last, the 31st on the surface; mirrored when that side is -n. Windows without ground that counts are left empty: the net passes over them.
The scan's pieces of 64^3 are fetched for a chunk of the plan at once and stay, packed, until the box is done: turns that touch share them. src/cutfine.c unpacks what one piece needs and cuts its layers.
NETS=v5: Reader V5 instead, as it read PHerc0332 on 24 December 2026: level 1 of a 2.4 um scan (FINE; FINE_AT "2,.5" for a strip on level 2), 21 layers a voxel of 4.8 um apart, each shrunk to .625 (bilinear: 10 pixels a node), tiles of 384 every 192, one pass, layers from the outside inwards. The raster is two nodes wider than the piece on every side, its own ground lies 80 pixels inside. Maps only (column v5_core, 9.362 um): labels are never made of V5, its weights are CC BY-NC 4.0."""
import os, pickle, subprocess, time
from concurrent.futures import FIRST_COMPLETED, wait
import numpy as np
from scipy import ndimage as ndi
import ct, nets, patch, zr
N = 92; V5 = os.environ.get("NETS") == "v5"
if V5: PROF = "reader5@v5"; ND, RIM, T, S, LAY, OUT, SC = 16, -2, 384, 192, 21, 10, .625; NET = ("--dir", "f", "--batch", "1", "--prec", os.environ.get("V5_PREC", "mixed"))
else: PROF = "canonical_2um@r152-3ddec-v2-l5-epoch13"; ND, RIM, T, S, LAY, OUT, SC = 32, 2, 512, 384, 62, 30, 1; NET = ("--dir", "f", "--tile", str(T), "--stride", str(S), "--batch", "1")
SIDE = (N - 2 * RIM) * ND; NS = round(SIDE * SC); V_ = ND / 4   # SIDE: pixels cut, NS: pixels the net sees; OUT: the layer that is read first lies so many voxels outside; V_: fine pixels a vertex step
K_, O_ = (float(v) for v in os.environ.get("FINE_AT", "2,.5" if V5 else "4,1.5").split(",")); name = lambda t: f"{t['file']}_{t['row']}"
def ground(p):
    """the squares of 384 round which the net's windows lie: [SIDE][SIDE], True where a window with ground that counts reaches"""
    f = V_ / p.px; g = (np.arange(NS) + .5) / SC + RIM * ND; i = np.minimum((g / f).astype(int), p.H - 1); j = np.minimum((g / f).astype(int), p.W - 1); k = p.ok[np.ix_(np.maximum(i, 0), np.maximum(j, 0))] & (g >= 0)[:, None] & (g >= 0) & (g < p.H * f + 1)[:, None] & (g < p.W * f + 1); m = np.zeros_like(k)
    for y in range(0, NS - T + 1, S):
        for x in range(0, NS - T + 1, S):
            if k[y:y + T, x:x + T].any(): m[y:y + T, x:x + T] = True
    return m
def wide(m):
    """the net's squares on the pixels that are cut, a little wider: a shrunk pixel is made of two each way"""
    if SC == 1: return m
    i = (np.arange(SIDE) * SC).astype(int); return ndi.binary_dilation(m[np.ix_(i, i)], np.ones((5, 5), bool))
def shrunk(L):
    """layers [n][SIDE][SIDE] at SC of their size, bilinear at the pixels' middles (cv2's INTER_LINEAR, as the author's --scale)"""
    c = np.clip((np.arange(NS) + .5) / SC - .5, 0, SIDE - 1); a = np.minimum(c.astype(int), SIDE - 2); u = (c - a).astype(np.float32); o = np.zeros((len(L), NS, NS), np.uint8)
    for n, q in enumerate(L): q = q.astype(np.float32); q = q[a] + (q[a + 1] - q[a]) * u[:, None]; o[n] = np.rint(q[:, a] + (q[:, a + 1] - q[:, a]) * u)
    return o
def places(p, y, x):
    q = np.stack([y, x]) * (p.px / V_); a, n = p.at(q[0], q[1]); return a * K_ + O_, n   # (a fine pixel is an eighth of a vertex step; for V5 a quarter)
def need(a):
    """the pieces of 64^3 that one piece of the strip needs: points 4 voxels apart in all three directions, each with 3.5 round it"""
    t, w = a; p = pickle.load(open(f"{w}/{name(t)}.p", "rb")); m = ground(p); np.save(f"{w}/{name(t)}.s.npy", m); m = wide(m); np.save(f"{w}/{name(t)}.m.npy", m); v = np.arange(0, SIDE + 3, 4).clip(0, SIDE - 1); g = m[np.ix_(v, v)]
    if not g.any(): np.save(f"{w}/{name(t)}.K.npy", np.zeros((0, 3), int)); return np.zeros((0, 3), int)
    y, x = np.meshgrid(v + RIM * ND, v + RIM * ND, indexing="ij"); q, n = places(p, y[g].astype(float), x[g].astype(float)); R = []
    for d in range(*((-12, 13, 4) if V5 else (-32, 33, 4))):
        e = q + n * d; lo = np.floor((e - 3.5) / 64).astype(np.int64); hi = np.floor((e + 4.5) / 64).astype(np.int64); R.append(patch.chunks(lo * 64. + 1, 64)); j = (lo != hi).any(1); lo, hi = lo[j], hi[j]
        R += [patch.chunks(np.where([[b >> 2 & 1, b >> 1 & 1, b & 1]], hi, lo) * 64. + 1, 64) for b in range(1, 8) if len(lo)]
    K = np.unique(np.concatenate(R), axis=0); np.save(f"{w}/{name(t)}.K.npy", K); return K
def fetch(pool, L, w, F, say):
    """the packed pieces of the fine scan for a chunk of the plan, into the box's folder F"""
    t0 = time.time(); g0 = ct.GOT[1]; K = np.concatenate(list(pool.map(need, [(t, w) for t in L], chunksize=2))); t1 = time.time(); n, new = ct.get(ct.url(os.environ["FINE"]), F, K, int(os.environ.get("STREAMS", "96"))); say("fine scan", len(np.unique(K, axis=0)), "pieces of 64^3,", new, "new, %.2f GB; list %.0f s, fetch %.0f s" % ((ct.GOT[1] - g0) / 1e9, t1 - t0, time.time() - t1))
CUT = os.environ.get("MAX_CUTFINE") or os.path.join(os.path.dirname(zr.BOX), "cutfine" + (".exe" if os.name == "nt" else ""))
def layers(a):
    """a piece's 62 (V5: 21) layers in a file, as the net reads them"""
    t, w, F, core, step = a; t0 = time.time(); o = f"{w}/{name(t)}.f62"; m = np.load(f"{w}/{name(t)}.m.npy")
    if not m.any(): return t, None, 0.
    p = pickle.load(open(f"{w}/{name(t)}.p", "rb")); b = np.array([64, 0, 0, 0, *p.s.shape[:2], *p.r.shape[:2], SIDE, SIDE, RIM * ND, RIM * ND, 0, 0, 0, 0], np.int32); d = np.array([V_, p.m, patch.D, 24, step], np.float64)
    with open(o, "wb") as f: subprocess.run([CUT, F, *((str(-OUT), str(LAY), "0") if core == "+n" else (str(OUT), str(LAY), "1"))], input=b"".join(v.tobytes() for v in (b, d, p.s.astype(np.float64) * K_ + O_, p.n.astype(np.float64), (p.r * K_).astype(np.float32), m.astype(np.uint8))), stdout=f, stderr=subprocess.PIPE, check=True)
    if SC != 1: q = shrunk(np.fromfile(o, np.uint8).reshape(LAY, SIDE, SIDE)); q.tofile(o)
    return t, o, time.time() - t0
def after(a):
    """a piece's map: on ink.py's raster (9.362 um; the mean over a pixel) for the labels, and its own ground at half the scan's step for the picture; 0 not read"""
    t, w, ST = a; p = pickle.load(open(f"{w}/{name(t)}.p", "rb")); f = f"{w}/{name(t)}.net.npy"
    if V5:
        M = np.load(f) if os.path.exists(f) else np.zeros((NS, NS), np.uint8); s = np.load(f"{w}/{name(t)}.s.npy"); ok = (M > 0) & s; j = lambda n: (np.arange(n) * V_ / p.px - RIM * ND + .5) * SC - .5; y, x = np.meshgrid(j(p.H), j(p.W), indexing="ij"); g = dict(order=1, mode="constant", output=np.float32)
        o = ndi.map_coordinates(np.where(ok, (M.astype(np.float32) - 1) / 254, 0), [y, x], **g); k = ndi.map_coordinates(ok.astype(np.float32), [y, x], **g) > .999; np.save(f"{w}/{name(t)}.cn.npy", np.where(k, np.clip(np.rint(1 + 254 * o), 1, 255), 0).astype(np.uint8)); os.path.exists(f) and os.remove(f); return
    M = np.load(f) if os.path.exists(f) else np.zeros((SIDE, SIDE), np.uint8); ok = M > 0; v = (M.astype(np.float32) - 1) / 254; b = RIM * ND; y, x = np.meshgrid(np.arange(p.H) * 8 / p.px - b, np.arange(p.W) * 8 / p.px - b, indexing="ij"); g = dict(order=1, mode="constant", output=np.float32)
    o = ndi.map_coordinates(ndi.gaussian_filter(np.where(ok, v, 0), 1.155), [y, x], **g); k = ndi.map_coordinates(ok.astype(np.float32), [y, x], **g) > .999; np.save(f"{w}/{name(t)}.cn.npy", np.where(k, np.clip(np.rint(1 + 254 * o), 1, 255), 0).astype(np.uint8))
    h = SIDE // 2; q = lambda a: a.reshape(h, 2, h, 2); m = q(v).mean((1, 3)); k = q(ok).all((1, 3)); e = N * ND // 2; b //= 2; G, _ = ST.pixels(t["row"], e, e, 4.); i = np.minimum(((np.arange(h) + b) * p.px / 4 + .5).astype(int), min(p.H, p.W) - 1); k &= G[b:b + h, b:b + h] & p.ok[np.ix_(i, i)]
    r0, r1, c0, c1 = (min(max(z * ND // 2 - b, 0), h) for z in ST.own(t["row"])); r, c = divmod(t["row"], 1000000); np.savez(f"{w}/{name(t)}.fine.npz", at=[r * ND // 2 + b + r0, c * ND // 2 + b + c0], m=np.where(k, 1 + 4 * np.rint(63 * m), 0).astype(np.uint8)[r0:r1, c0:c1]); os.path.exists(f) and os.remove(f)
def passes(X, ck, shape, o, n):
    """the net's map of the layers in file o. n 4: turned and mirrored copies as well, and of the four answers the mean of the middle two (Reader V5's --passes 4). strip.json's "passes", else env PASSES; its "step": scan voxels between two layers"""
    if n == 1: return nets.run(X, PROF, ck, shape, *NET, vol=o)[0]["forward"]
    s = shape.shape; assert n == 4 and s[1] == s[2]; v = np.fromfile(o, np.uint8).reshape(s); M = []
    for k, mirror in ((0, False), (1, False), (0, True), (1, True)): np.ascontiguousarray(np.rot90(v[:, :, ::-1] if mirror else v, k, axes=(1, 2))).tofile(o); m = np.rot90(nets.run(X, PROF, ck, shape, *NET, vol=o)[0]["forward"], -k); M.append(m[:, ::-1] if mirror else m)
    M = np.sort(np.stack(M), 0); return np.where(M[0] > 0, np.rint(M[1:3].mean(0, dtype=np.float32)), 0).astype(np.uint8)
def read(pool, X, ck, L, w, F, ST, say):
    """a chunk's pieces through the net, their layers cut by the pool a few pieces ahead"""
    q = list(L); W = set(); A = []; s = dict(cut=0., net=0., wait=0., pieces=0); core = ST.J["core"]; step = ST.J.get("step", K_ / 2 if V5 else 1.); shape = np.broadcast_to(np.uint8(0), (LAY, NS, NS)); ahead = int(os.environ.get("FINE_AHEAD", "7")); t0 = time.time()
    while q or W:
        while q and len(W) < ahead: W.add(pool.submit(layers, (q.pop(0), w, F, core, step)))
        t1 = time.time(); D, W = wait(W, return_when=FIRST_COMPLETED); s["wait"] += time.time() - t1
        for d in D:
            t, o, c = d.result(); s["cut"] += c
            if o: t1 = time.time(); m = passes(X, ck, shape, o, ST.J.get("passes", int(os.environ.get("PASSES", 1)))); os.remove(o); np.save(f"{w}/{name(t)}.net.npy", m if core == "+n" else m[:, ::-1]); s["net"] += time.time() - t1; s["pieces"] += 1
            A.append(pool.submit(after, (t, w, ST)))
    [a.result() for a in A]; say("fine", {k: round(v, 1) for k, v in s.items()}, "all %.0f s" % (time.time() - t0))
def out(L, w, f, meta):
    """the maps of a chunk at half the fine scan's step: every piece's own ground, 16 pixels a node of the strip, column 0 as the strip has it"""
    import pyarrow as pa, pyarrow.parquet as pq
    R = []
    for t in L: z = np.load(f"{w}/{name(t)}.fine.npz"); m = z["m"]; R.append(dict(id=t["id"], z=t["z"], top=int(z["at"][0]), left=int(z["at"][1]), height=m.shape[0], width=m.shape[1], cn_core=m.tobytes()))
    T_ = pa.Table.from_pylist(R).replace_schema_metadata({**{(k.decode() if isinstance(k, bytes) else k): (v.decode() if isinstance(v, bytes) else v) for k, v in (meta or {}).items()}, "pixels_a_node": str(ND // 2), "value": "0 not read, else 1 + 4 round(63 p)"}); pq.write_table(T_, f + ".t", compression="zstd", compression_level=6, row_group_size=16, use_dictionary=False); os.replace(f + ".t", f)
