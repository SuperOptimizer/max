"""versus.py get DIR SCROLL SCANTIME [NAMES]  |  versus.py table DIR O UMB UM F [--map A.json] [--scan URL] [--out FILE] [--dump FILE.npz]: our laid strip beside the published surfaces of the same scroll. For comparing only: nothing here may make a label.
get: DIR/SEGMENT/{x,y,z}.tif of every published segment of SCROLL whose mesh lies on the scan SCANTIME (open bucket); NAMES: a regular expression the segment's name must match.
table: O: lay.sh's strip (O.txt .xyz.f4 .g0.u8 or .g.u8, .ct.u8 .air.u8 if there); UMB: the scroll's middle, z y x a line, voxels of the level read; UM: that voxel; F: voxels of the meshes' level a voxel of the level read (4: meshes on level 0, strip read on level 2).
--map: 3 x 4, z y x of the meshes' scan to z y x of ours, when the strip was made on another scan (tools/wind/maps-measured.json: SCROLL OLD NEW). --scan: a plain zarr level of about 19 um of the MESHES' scan (open bucket), --scan-by: finest voxels one of its voxels is wide (8): how much of their ground lies on nothing (air's grey and the mark as in airdown.py, from this scan).
What it prints: ground of both; how much of theirs lies on our followed ground within 19, 48 and 96 um of it, and without ours within 400 um; where both lie on one sheet (within 40 um across: pressed sheets are some 110 um apart, and at 77 um a tenth of the pairs were neighbours'), whether both count the same turn: ours the angle about the middle unwound along the strip, theirs the angle unwound over their mesh from where their winding begins; one whole number for all numbered windings (names with wNNN), one for each patch without a number; and how often the difference has changed 5 mm, 2 cm and 5 cm further along their winding (a turn kept; what is the same at 5 mm and at 5 cm is scatter of single points, what grows with the way is a slip)."""
import sys, os, re, json, urllib.request, urllib.parse, warnings, numpy as np; from concurrent.futures import ThreadPoolExecutor
warnings.simplefilter("ignore"); A = sys.argv; op = lambda k, d=None: A[A.index(k) + 1] if k in A else d; B = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
def ls(p, d=""):
    o, t = [], ""
    while 1:
        s = urllib.request.urlopen(B + f"?list-type=2&prefix={p}" + ("&delimiter=/" if d else "") + (f"&continuation-token={urllib.parse.quote(t, safe='')}" if t else ""), timeout=60).read().decode(); o += re.findall(r"<Prefix>([^<]+)</Prefix></CommonPrefixes>" if d else r"<Key>([^<]+)</Key>", s); m = re.search(r"<NextContinuationToken>([^<]+)<", s)
        if not m: return o
        t = m.group(1)
def get(D, S, ST, N=""):
    G = []
    for s in ls(f"{S}/segments/", "/"):
        n = s.rstrip("/").split("/")[-1]; assert re.fullmatch(r"[A-Za-z0-9._-]+", n)
        if N and not re.search(N, n): continue
        M = [k for k in ls(s + "mesh/") if f"-on-{ST}-" in k and re.search(r"/[xyz]\.tif$", k)]; M = [k for k in M if "-t2." not in k] if sum("-t2." not in k for k in M) == 3 else M
        if len(M) != 3: print(n, "no mesh on this scan"); continue
        os.makedirs(f"{D}/{n}", exist_ok=True); G += [(k, f"{D}/{n}/{k[-5:]}") for k in M]
    def one(a):
        if not os.path.exists(a[1]): urllib.request.urlretrieve(B + urllib.parse.quote(a[0]), a[1] + ".part"); os.replace(a[1] + ".part", a[1])
    with ThreadPoolExecutor(8) as e: list(e.map(one, G))
    print(len(G) // 3, "segments", sum(os.path.getsize(p) for _, p in G) // 1000000, "MB")
def tif(f):
    from PIL import Image; Image.MAX_IMAGE_PIXELS = None; return np.asarray(Image.open(f)).astype("f4")
def unwind(b):   # angle in turns on a mesh (nan: nothing there) made continuous over the mesh: along a tree of its own neighbours; pieces that hang together only through nothing are set beside each other by the columns' middle angles
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import breadth_first_order, connected_components
    h, w = b.shape; ok = np.isfinite(b); I = np.full(b.shape, -1); I[ok] = np.arange(ok.sum()); n = int(ok.sum()); v = b[ok]; e = []
    for p, q in ((I[1:], I[:-1]), (I[:, 1:], I[:, :-1])): k = (p >= 0) & (q >= 0); e.append((p[k], q[k]))
    p, q = np.concatenate([x[0] for x in e]), np.concatenate([x[1] for x in e]); k = abs((v[p] - v[q] + .5) % 1 - .5) < .25; g = coo_matrix((np.ones(k.sum(), "i1"), (p[k], q[k])), (n, n)).tocsr(); nc, lab = connected_components(g, directed=False); U = np.full(n, np.nan); size = np.bincount(lab, minlength=nc)
    m = np.nanmean(np.exp(2j * np.pi * b), 0); c = np.flatnonzero(np.isfinite(m)); u = np.interp(np.arange(w), c, np.unwrap(np.angle(m[c])) / (2 * np.pi)); col = np.nonzero(ok)[1]
    for l in np.flatnonzero(size >= max(200, .002 * n)):
        s = np.flatnonzero(lab == l)[0]; o, pre = breadth_first_order(g, s, directed=False); d = np.zeros(n); P = np.where(pre < 0, s, pre); d[o] = (v[o] - v[P[o]] + .5) % 1 - .5; d[s] = 0; P[s] = s
        while (P[o] != s).any(): d[o] += d[P[o]]; P[o] = P[P[o]]   # doubling: each point's way back to the root
        t = v[s] + d[o]; U[o] = t + np.rint(np.median(u[col[o]] - t))
    R = np.full(b.shape, np.nan); R[ok] = U; return R
class Scan:
    def __init__(s, url, k): s.u, s.k, s.C = url.rstrip("/"), k, {}; J = json.load(urllib.request.urlopen(s.u + "/.zarray", timeout=60)); s.n = J["chunks"][0]; s.sep = J.get("dimension_separator", "."); s.c = J.get("compressor"); assert J["dtype"] == "|u1"
    def chunk(s, c):
        for i in range(4):
            try: b = urllib.request.urlopen(f"{s.u}/" + s.sep.join(map(str, c)), timeout=60).read(); break
            except urllib.error.HTTPError as e:
                if e.code in (403, 404): return None
            except OSError: pass
        else: raise OSError(f"scan: {c}")
        if s.c: import numcodecs; b = numcodecs.get_codec(s.c).decode(b)
        return np.frombuffer(b, "u1").reshape((s.n,) * 3)
    def at(s, P):   # P: voxels of the finest level
        q = np.maximum(np.rint((P + .5) / s.k - .5), 0).astype(int); K = q // s.n; u, i = np.unique(K, axis=0, return_inverse=True); i = i.ravel(); o = np.zeros(len(q), "u1"); j = np.argsort(i, kind="stable"); e = np.searchsorted(i[j], np.arange(len(u) + 1))
        def one(a):
            c = s.chunk(u[a])
            if c is not None: r = j[e[a]:e[a + 1]]; x = q[r] - u[a] * s.n; o[r] = c[x[:, 0], x[:, 1], x[:, 2]]
        with ThreadPoolExecutor(24) as E: list(E.map(one, range(len(u))))
        return o
def table(D, O, UMB, UM, F):
    from scipy.spatial import cKDTree
    out = []; say = lambda *a: (out.append(" ".join(map(str, a))), print(*a, flush=True)); MAP = json.load(open(op("--map"))) if op("--map") else None; MAP = np.array(MAP) if MAP else None
    t = open(O + ".txt").read().split(); h, w, Q = int(t[0]), int(t[1]), float(t[4]); mm = Q * 2 * UM * 1e-3; C = np.array([[float(v) for v in l.split()[:3]] for l in open(UMB) if re.match(r"^[\d. ]+$", l.strip()) and len(l.split()) >= 3]); C = C[np.argsort(C[:, 0])]
    ang = lambda p: np.arctan2(p[..., 1] - np.interp(p[..., 0], C[:, 0], C[:, 1]), p[..., 2] - np.interp(p[..., 0], C[:, 0], C[:, 2])) / (2 * np.pi); st = 2; X = np.asarray(np.memmap(O + ".xyz.f4", "f4", "r", shape=(h, w, 3))[::st, ::st]) * 2 - .5; lay = lambda e: np.asarray(np.memmap(O + e, "u1", "r", shape=(h, w))[::st, ::st]); g = lay(".g0.u8" if os.path.exists(O + ".g0.u8") else ".g.u8"); a = np.full(g.shape, np.nan, "f4"); k = np.isfinite(X).all(-1) & (g > 0); a[k] = ang(X[k]).astype("f4")
    own = unwind(a[::3, ::3]); m = np.nanmean(own, 0); c = np.flatnonzero(np.isfinite(m)); s = np.sign(m[c[-1]] - m[c[0]]); u = m[c]; own = np.repeat(np.repeat(own, 3, 0), 3, 1)[:a.shape[0], :a.shape[1]]; own = own + (a - own + .5) % 1 - .5; own = (own * s).astype("f4")   # our turn: the angle unwound over the strip itself
    px = (st * mm / 10) ** 2; good = k & (g >= 2); V = X[good]; NO = np.flatnonzero(good); T = cKDTree(V); og = own[good]; gg = g[good]; zr = np.percentile(V[:, 0], [.1, 99.9])
    air = lay(".air.u8") if os.path.exists(O + ".air.u8") else None; say(f"ours: {w * mm / 1000:.2f} m, {abs(u[-1] - u[0]):.1f} turns; trusted {(g == 3).sum() * px:.0f} cm2, likely {(g == 2).sum() * px:.0f}, bridged {(g == 1).sum() * px:.0f}" + (f"; on nothing {(air > 0).sum() * px:.0f} cm2, all graded bridged: {((air > 0) & (g >= 2)).sum() == 0}" if air is not None else ""))
    sc = Scan(op("--scan"), int(op("--scan-by", 8))) if op("--scan") else None; S = []; lags = (5, 20, 50)
    for n in sorted(d for d in os.listdir(D) if os.path.exists(f"{D}/{d}/x.tif")):
        G = np.stack([tif(f"{D}/{n}/{c}.tif") for c in "zyx"], -1); f = 1; ok = (G > 0).all(-1)
        d0 = np.linalg.norm(G[:, 1:] - G[:, :-1], axis=-1)[ok[:, 1:] & ok[:, :-1]]; f = max(1, int(.2 / (np.median(d0) * UM / F * 1e-3))); G = G[::f, ::f]; ok = ok[::f, ::f]; G = np.where(ok[..., None], G, np.nan).astype("f8")
        G0 = G
        if MAP is not None: G = G @ MAP[:, :3].T + MAP[:, 3]
        G = (G + .5) / F - .5; b = ang(G) * s; U = unwind(b); ok &= np.isfinite(U); du, dv = np.full_like(G, np.nan), np.full_like(G, np.nan); du[:, 1:-1] = (G[:, 2:] - G[:, :-2]) / 2; dv[1:-1] = (G[2:] - G[:-2]) / 2; N = np.cross(du, dv); ar = np.linalg.norm(N, axis=-1); ok &= np.isfinite(ar) & (ar > 0); y, x = np.nonzero(ok)
        if len(y) < 200: print(n, "too small"); continue
        P, N, ar = G[ok], N[ok] / ar[ok][:, None], ar[ok] * (UM * 1e-4) ** 2; d, j = T.query(P, distance_upper_bound=600 / UM, workers=-1); hit = np.isfinite(d); jj = np.where(hit, j, 0); v = V[jj] - P; dn = np.where(hit, abs((v * N).sum(1)), 1e9); dt = np.sqrt(np.maximum((v ** 2).sum(1) - dn ** 2, 0)); near = hit & (dt < 25); on = near & (dn * UM < 40); W = re.search(r"(?:^|-)w(\d+)", n); W = int(W.group(1)) if W else None
        cmu = np.nanmean(np.where(ok, U, np.nan), 0); c = np.flatnonzero(np.isfinite(cmu)); first = min(cmu[c[0]], cmu[c[-1]]); K = np.full(ok.shape, np.nan); q = np.zeros(len(y)); q[:] = np.nan; q[on] = og[jj[on]] - (U[ok][on] - first); K[ok] = q; e = float(np.angle(np.nanmean(np.exp(2j * np.pi * K))) / (2 * np.pi)) if on.any() else 0.; K = np.rint(K - e); step = float(np.nanmedian(np.linalg.norm(du[ok], axis=1))) * UM * 1e-3, float(np.nanmedian(np.linalg.norm(dv[ok], axis=1))) * UM * 1e-3
        gu = np.nanmedian(abs(np.diff(U, axis=1))) / step[0], np.nanmedian(abs(np.diff(U, axis=0))) / step[1]; ax = 1 if gu[0] >= gu[1] else 0; L = K if ax == 1 else K.T; kept = []
        for l in lags: i = int(round(l / step[0 if ax == 1 else 1])); z = L[:, i:] - L[:, :-i] if 0 < i < L.shape[1] else np.zeros((0,)); z = z[np.isfinite(z)]; kept.append((int((z != 0).sum()), len(z)))
        inz = (P[:, 0] >= zr[0]) & (P[:, 0] <= zr[1]); S.append(dict(P0=G0[ok].astype("f4") if sc else None, N0=N.astype("f4"), ok=ok, name=n, w=W, e=e, K=K[ok], g=np.where(on, gg[jj], 0), ar=ar, dn=dn, near=near, inz=inz, P=P, node=np.where(on, NO[jj], -1), ct=None, kept=kept, U=U[ok] - first, turns=float(np.nanmax(cmu) - np.nanmin(cmu)), k0=float(np.nanmedian(K)) if on.any() else np.nan))
        r = S[-1]; print(f"{n[:46]:46} {ar.sum():7.1f} cm2, {r['turns']:5.2f} turns, begins {e:+.2f}, on ours {ar[on].sum() / ar.sum():.2f}, difference {r['k0'] - (W or 0):.0f}", flush=True)
    if sc:
        from scipy.ndimage import gaussian_filter1d; from scipy.ndimage import uniform_filter; P0, N0 = (np.concatenate([r.pop(k) for r in S]) for k in ("P0", "N0")); ct = np.mean([c.astype("f4") for c in np.split(sc.at(np.concatenate([P0 + N0 * e * sc.k / 2 for e in (-2, -1, 0, 1, 2)])), 5)], 0); gr = np.concatenate([r["g"] for r in S]); i = 0
        for r in S:   # five half steps through the sheet, and the points beside it
            z = np.zeros(r["ok"].shape, "f4"); z[r["ok"]] = ct[i:i + len(r["ar"])]; z = uniform_filter(z, 3) / np.maximum(uniform_filter(r["ok"].astype("f4"), 3), .1); r["ct"] = z[r["ok"]]; ct[i:i + len(r["ar"])] = r["ct"]; i += len(r["ar"])
        H = np.bincount(np.rint(ct).astype(int), minlength=256).astype(float); H[:4] = 0; z = gaussian_filter1d(H, 1.5); p = float(np.median(ct[gr == 3])); i = [i for i in range(8, int(.75 * p)) if z[i] >= z[i - 3:i + 4].max() and z[i] > 0]; i = max(i, key=lambda i: z[i]) if i else .45 * p; thr = i + .35 * (p - i); say(f"their scan: air's grey {i}, papyrus {p:.0f}, mark {thr:.0f}")
        c = lay(".ct.u8").astype("f4"); d = (g > 0).astype("f4"); c = uniform_filter(c * d, 3) / np.maximum(uniform_filter(d, 3), .1); t = json.load(open(O + ".air.json"))["mark"] if os.path.exists(O + ".air.json") else thr; say(f"  ours measured in the same way (scan under {t:.0f}): of the trusted ground on nothing {(c[g == 3] < t).mean():.3f}, likely {(c[g == 2] < t).mean():.3f}, bridged {(c[g == 1] < t).mean():.3f}")
    num = [r for r in S if r["w"] is not None]; free = [r for r in S if r["w"] is None]
    if num:   # one whole number for all windings; where they begin drifts with the turns, but must stay within half a turn of the middle one: the line printed shows it
        v = np.array([r["k0"] - r["w"] + r["e"] for r in num]); wt = np.array([r["ar"][r["g"] > 1].sum() for r in num]); i = np.argsort(v); mid = v[i][np.searchsorted(np.cumsum(wt[i]), wt.sum() / 2)]; say("numbered windings: ours less theirs, turns from the middle one, by surface: " + ", ".join(f"w{r['w']:03d} {x - mid:+.2f}" for r, x in zip(num, v)))
        for r in num: r["K"] = r["K"] - r["w"] + np.rint(r["e"] - mid)
        if op("--dump"): np.savez_compressed(op("--dump"), **{f"w{r['w']:03d}_{k}": v for r in num for k, v in (("ok", r["ok"]), ("K", r["K"].astype("f4")), ("P", r["P"].astype("f4")), ("U", r["U"].astype("f4")), ("g", r["g"].astype("u1")), ("node", r["node"].astype("i4")))})   # for looking where the two part: place, turns between the two, our grade and our strip's node
    for r in free: z = r["K"][np.isfinite(r["K"])]; r["K"] = r["K"] - (np.median(z) if len(z) else 0)
    def part(R, t):
        if not R: return
        c = lambda k: np.concatenate([r[k] for r in R]); ar, dn, near, inz, K, gr = map(c, ("ar", "dn", "near", "inz", "K", "g")); z = ar[inz].sum(); q = lambda m: ar[m & inz].sum() / z
        say(f"{t}: {len(R)} surfaces, {ar.sum():.0f} cm2, {z:.0f} in the height of our strip"); say("  of that on our followed ground within " + ", ".join(f"{um} um {q(near & (dn * UM < um)):.3f}" for um in (19, 48, 96)) + f"; none of ours within 400 um {q(~near | (dn * UM > 400)):.3f}")
        if R[0]["ct"] is not None: ct = c("ct"); say(f"  of theirs on nothing (scan under {thr:.0f}) {q(ct < thr):.3f}, outside the mask {q(ct <= 1):.3f}; where ours is on one sheet with it {ar[(ct < thr) & (gr > 1)].sum() / max(ar[gr > 1].sum(), 1e-9):.3f}")
        for v, nm in ((3, "trusted"), (2, "likely")): m = (gr == v) & np.isfinite(K); say(f"  our {nm} ground on one sheet with theirs: {ar[m].sum():.0f} cm2, same turn {ar[m & (K == 0)].sum() / max(ar[m].sum(), 1e-9):.3f}, one off {ar[m & (abs(K) == 1)].sum() / max(ar[m].sum(), 1e-9):.3f} (ours more {ar[m & (K == 1)].sum() / max(ar[m].sum(), 1e-9):.3f})")
        say("  the difference of the two counts changes over " + ", ".join(f"{l} mm {sum(r['kept'][i][0] for r in R) / max(sum(r['kept'][i][1] for r in R), 1):.4f}" for i, l in enumerate(lags)) + " of the pairs along their winding")
    part(num, "windings with a number"); part(free, "patches without a number")
    if num:
        say("by winding of theirs (turn: cm2 on our followed ground, same turn" + (", on nothing" if sc else "") + "):"); t = np.concatenate([np.floor(r["U"]) + r["w"] for r in num]); K, gr, ar = (np.concatenate([r[k] for r in num]) for k in ("K", "g", "ar")); ct = np.concatenate([r["ct"] for r in num]) if sc else None; m = np.isfinite(K) & (gr > 1)
        say("  " + " | ".join(f"{int(i)}: {ar[m & (t == i)].sum():.0f}, {ar[m & (t == i) & (K == 0)].sum() / max(ar[m & (t == i)].sum(), 1e-9):.2f}" + (f", {ar[(t == i) & (ct < thr)].sum() / ar[t == i].sum():.2f}" if sc else "") for i in np.unique(t) if ar[t == i].sum() > 1))
    op("--out") and open(op("--out"), "w", newline="\n").write("\n".join(out) + "\n")
if __name__ == "__main__":
    if A[1] == "get": get(*A[2:6])
    else: table(A[2], A[3], A[4], float(A[5]), float(A[6]))
