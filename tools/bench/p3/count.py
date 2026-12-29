"""count.py draw|cut OUTDIR: 24 radial lines of 300 level-2 voxels on PHercParis3's slab for counting sheets by eye. draw: places by a fixed seed, 12 where the ufsm phase is clear (mean length of its vector along the line .2 and
more), 12 elsewhere, shuffled -> key.npz (not to be read before the counts are written down). cut: the 2.4 um chunks they need by range requests into sparse shards, and the plain cuts -> cuts.npz (radius to the right)."""
import sys, os, json, struct, subprocess, urllib.request as Q, numpy as np, concurrent.futures as C
cmd, D = sys.argv[1:]; os.makedirs(D, exist_ok=True); H = os.environ.get("SCROLL") == "0332"; UWX = os.path.expanduser("~/wsm/tmp/uw-f.exe") if H else "./uw"; FITD = "data/fit0332/" if H else "fit/"; U = np.loadtxt("data/umb/ref.txt" if H else "umb0.txt"); LEN, WID, TAU = 1200, 320, 2 * np.pi
VOL = "https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHercParis3/volumes/20260427095331-2.400um-0.2m-78keV-masked.zarr/0"
if H: VOL = "https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr/0"   # an ESRF scan, allowed; the development slab
ZL, NZL, RMAX, SD = (5160, 12, 1500, 1971) if H else (8368, 6, 4700, 5301)
def box(z, o, n): subprocess.run([UWX, "box", z, *map(str, o), *map(str, n), D + "/b.box"], check=True, stdout=subprocess.DEVNULL); a = np.fromfile(D + "/b.box", np.uint8).reshape(n); os.remove(D + "/b.box"); return a
def cen(z): return np.interp(z, U[:, 0], U[:, 1]), np.interp(z, U[:, 0], U[:, 2])
if cmd == "draw":
    rng = np.random.default_rng(20261224); S = []; T = []; P = {}; n = 0
    while len(S) < 12 or len(T) < 12:
        n += 1; z = int(rng.integers(0, NZL)) * 80 + ZL; r = np.sqrt(rng.uniform(100 ** 2, RMAX ** 2)); t = rng.uniform(0, TAU)
        if z not in P: P[z] = [box(FITD + k, (z // 2, 0, 0), (1, SD, SD))[0].astype(np.float32) for k in ("pc", "ps", "sp")]
        cy, cx = cen(z); R = r + np.arange(300); y, x = (np.rint((c + R * f(t)) / 2).astype(int) for c, f in ((cy, np.sin), (cx, np.cos)))
        if y.min() < 0 or x.min() < 0 or max(y.max(), x.max()) > SD - 1 or (P[z][2][y, x] > 0).mean() < .95: continue
        a = float((np.hypot(P[z][0][y, x] - 128, P[z][1][y, x] - 128) / 127).mean()); L = S if a >= .2 else T
        if len(L) < 12: L.append((z, r, t, a, a >= .2))
    A = np.array(S + T)[rng.permutation(24)]; np.savez(D + "/key.npz", A=A, drawn=n); print("24 lines from", n, "draws")
else:
    A = np.load(D + "/key.npz")["A"]; j = json.loads(Q.urlopen(VOL + "/zarr.json").read()); sh = j["shape"]; SH = j["chunk_grid"]["configuration"]["chunk_shape"][0]; cd = j["codecs"][0]["configuration"]; CH = cd["chunk_shape"][0]; assert cd.get("index_location", "end") == "end"; K = SH // CH; IX = K ** 3 * 16 + 4
    os.makedirs(D + "/l0", exist_ok=True); json.dump(j, open(D + "/l0/zarr.json", "w")); need = {}; G = []
    for z, r, t, _, _ in A:
        cy, cx = cen(z); u = np.arange(LEN) + .5; v = np.arange(WID) - WID / 2 + .5; Y = 4 * (cy + r * np.sin(t)) + u * np.sin(t) + v[:, None] * np.cos(t); X = 4 * (cx + r * np.cos(t)) + u * np.cos(t) - v[:, None] * np.sin(t); Z = int(4 * z); G.append((Z, Y, X))
        for c in {(q, a, b) for q in ((Z - 2) // CH, (Z + 3) // CH) for a, b in set(zip((Y.ravel() // CH).astype(int), (X.ravel() // CH).astype(int))) | set(zip(((Y.ravel() + 1) // CH).astype(int), ((X.ravel() + 1) // CH).astype(int)))}: need.setdefault(tuple(i // K for i in c), set()).add(tuple(i % K for i in c))
    for q, cs in [(q, list(c)) for q, c in need.items()]:   # and every chunk's neighbours: the reader smooths over their borders
        for c in cs:
            for d in np.ndindex(3, 3, 3):
                g = [q[k] * K + c[k] + d[k] - 1 for k in range(3)]
                if min(g) >= 0 and all(g[k] * CH < sh[k] for k in range(3)): need.setdefault(tuple(int(x) // K for x in g), set()).add(tuple(int(x) % K for x in g))
    def rg(u, a, b):
        for _ in range(5):
            try: return Q.urlopen(Q.Request(u, headers={"Range": f"bytes={a}-{b}"}), timeout=90)
            except OSError as e:
                if getattr(e, "code", 0) == 404: return None
        raise SystemExit("cannot read " + u)
    def shard(kv):
        s, cs = kv; u = VOL + "/c/" + "/".join(map(str, s)); q = rg(u, 0, 0); 
        if q is None: return 0
        n = int(q.headers["Content-Range"].split("/")[1]); ix = rg(u, n - IX, n - 1).read(); p = f"{D}/l0/c/{s[0]}/{s[1]}"; os.makedirs(p, exist_ok=True); tot = 0
        with open(f"{p}/{s[2]}", "wb") as f:
            f.truncate(n); f.seek(n - IX); f.write(ix)
            for c in cs:
                o, m = struct.unpack_from("<QQ", ix, 16 * ((c[0] * K + c[1]) * K + c[2]))
                if o != 2 ** 64 - 1: b = rg(u, o, o + m - 1).read(); f.seek(o); f.write(b); tot += m
        return tot
    if os.path.exists(D + "/fetched"): need = {}
    with C.ThreadPoolExecutor(12) as p: print("shards", len(need), "chunks", sum(map(len, need.values())), "MB", round(sum(p.map(shard, need.items())) / 1e6, 1))
    open(D + "/fetched", "w").close(); out = []
    for Z, Y, X in G:
        a0, b0 = int(Y.min()) // CH, int(X.min()) // CH; y0, x0 = a0 * CH, b0 * CH; B = np.zeros((5, (int(Y.max() + 1) // CH + 1 - a0) * CH, (int(X.max() + 1) // CH + 1 - b0) * CH), np.float32)
        for a, b in set(zip((Y.ravel() // CH).astype(int), (X.ravel() // CH).astype(int))) | set(zip(((Y.ravel() + 1) // CH).astype(int), ((X.ravel() + 1) // CH).astype(int))): B[:, (a - a0) * CH:(a - a0 + 1) * CH, (b - b0) * CH:(b - b0 + 1) * CH] = box(D + "/l0", (Z - 2, a * CH, b * CH), (5, CH, CH))
        B = B.mean(0); a, b = Y - .5 - y0, X - .5 - x0; i, k = np.floor(a).astype(int), np.floor(b).astype(int); f, g = a - i, b - k
        out.append((1 - f) * ((1 - g) * B[i, k] + g * B[i, k + 1]) + f * ((1 - g) * B[i + 1, k] + g * B[i + 1, k + 1]))
    out = np.rint(out).astype(np.uint8); np.savez_compressed(D + "/cuts.npz", cuts=out); print(out.shape, "zero share", (out == 0).mean((1, 2)).round(2))
