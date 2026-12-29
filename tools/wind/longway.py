"""longway.py fetch DIR | v3 DIR WSM CKPT [--name v2] | read DIR CKPT --side 512 [--name N] | say DIR NAME-SIDE .. | boxes | test: how far a winding net drifts over 4 to 10 mm along one sheet. Beside judge.py, whose ways are .3 to 1 mm long (docs/fibre.md, "The bundles as a judge").
The ways (ways-long.npz, made by tools/bench/fib/longways.py): gaps cut into known ground of PHerc0358's and PHerc1447's lower parts, on vctomo, where a bundle of traced H fibres and the laid strip say the same: both rims lie on one sheet. Up to three fibres a gap. So the turn must come out at the far rim as it was at the near one (it may grow by the angle gone round, under a tenth of a turn).
A net is read in windows of the size it learnt with, one round every .4 mm of a fibre; two windows that follow each other share a piece of the fibre and are joined by its middle difference, nothing else holds the count: this is the drift a solver has to catch, not what it leaves. Each window's sign is taken from the way outwards. WRONG: the middle of a gap's fibres is over half a turn off at the far rim. `say` also gives the share by the length of the way along single fibres; there the fibre itself may leave the sheet for a while and come back, so read those rows against v3's.
  fetch DIR          the scans' pieces round the ways, packed (--side 1024: more round them; default 512, enough for v3); at most --threads 6 connections, one fetch at a time on a machine; --dry: only how much is still to come. Goes on where it stopped
  v3 DIR WSM CKPT    v3's own reading (or v2's: --name), tiles of 192 round the same places -> DIR/v3-long.npy
  read DIR CKPT      a net's (synth's bignet; BIGNET, AXES as in judge.py) -> DIR/NAME-SIDE-long.npy;  --only N: the first N gaps of each scroll (they lie in random order); --skip N: not the first N
  say DIR A B ..     (A:.93: this net counts .93 of a turn for a turn, where the file has no steps from sheet to sheet to tell it by) the figures side by side, every net against the first, pair by pair; errors: places drawn anew
HOW FAR A WRONG BUNDLE SPOILS IT. Of all bundles that speak 4 % (PHerc0358) and 2 % (PHerc1447) say another number than the strip; those gaps are NOT in here. What is left wrong are gaps where fibres and strip err alike: fewer, but not known; take f = .04 and .02 as the most. A net wrong at w then reads w + f (1 - 2 w): .15 reads up to .18 and .16; .02 up to .06 and .04. So under some .05 a figure says nothing. Two nets on the same gaps: their difference shrinks by 2 f, at most a twelfth, and its sign stays.
WHAT ELSE IT DOES NOT SHOW. The strip was made from v3's votes, and gaps where they led it astray are mostly gone: v3 looks better here than it is, so it is no measure for "better than v3". Fibres are traced where the papyrus is in fair order: worse ground is not asked about. Both scrolls are sources of the winding nets (s0358v, s1447): `boxes` prints where the gaps lie (z y x from and to, a scan a line), for a training to keep clear of."""
import json, os, shutil, subprocess, sys, tempfile
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); X_ = ".exe" if os.name == "nt" else ""; SY = os.environ.get("SYNTH", H + "/../../../synth"); VB = os.environ.get("VCBOX", H + "/../../out/vcbox" + X_)
Z = dict(np.load(os.environ.get("WAYSLONG", H + "/ways-long.npz"))) if os.path.exists(os.environ.get("WAYSLONG", H + "/ways-long.npz")) else None; LEG, OFF = .4, 5.
def legs(g, um):   # a gap's fibres in pieces of some .4 mm that share their ends, then its steps to the next sheet: rows of Z["P"], or -1 - row of Z["R"]
    n = max(int(round(LEG * 1000 / um / 6)), 2); o = []
    for i in np.flatnonzero(Z["gap"] == g):
        a, e = Z["off"][i], Z["off"][i + 1]; c = np.r_[np.arange(a, e - 1, n), e - 1]
        if len(c) > 2 and c[-1] - c[-2] < n // 2: c = np.delete(c, -2)
        o += [np.arange(x, y + 1) for x, y in zip(c, c[1:])]
    return o, [-1 - np.flatnonzero(Z["rgap"] == g)[j] for j in range((Z["rgap"] == g).sum())]
def pts(l): return Z["P"][l].astype(float) if np.ndim(l) else Z["R"][-1 - l].astype(float)
def items(L):   # what one window must hold whole: two pieces of a fibre that follow each other (so neighbouring windows share a piece, by which they are joined), a lone piece, a step across
    f = [i for i, l in enumerate(L) if np.ndim(l)]; o = [(i, i + 1) for i in f if i + 1 in f and L[i][-1] == L[i + 1][0]]; k = {i for q in o for i in q}; return o + [(i,) for i in range(len(L)) if i not in k]
def windows(L, R):   # as few windows of R voxels as hold all the items: (middle, items), and the items
    I = items(L); q = [np.concatenate([pts(L[i]) for i in t]) for t in I]; lo, hi = np.array([x.min(0) for x in q]), np.array([x.max(0) for x in q]); mid = (np.round((lo + hi) / 4) * 2).astype(int); h = R // 2 - 3; ins = np.array([((lo >= c - h) & (hi <= c + h)).all(1) for c in mid]); left = np.ones(len(I), bool); o = []
    while left.any():
        n = (ins & left).sum(1); k = n.argmax()
        if not n[k]: break   # (an item longer than the window: not read)
        o.append((mid[k], [I[i] for i in np.flatnonzero(ins[k] & left)])); left &= ~ins[k]
    return o
def side(S, um): return int(S * 2.4 / um + 1e-6) // 2 * 2
def fetch(D, S, threads=6, dry=False):
    sys.path.insert(0, H + "/../atlas"); import ct, socket, time
    one = socket.socket()   # one fetch at a time on a machine: the line is everybody's
    while not dry:
        try: one.bind(("127.0.0.1", 47653)); break
        except OSError: print("another fetch is running, this one waits", flush=True); time.sleep(20)
    for s, scan in enumerate(Z["scan"]):
        K = []
        for g in np.flatnonzero(Z["sc"] == s):
            for c, _ in windows(sum(legs(g, Z["um"][s]), []), side(min(S, 512), Z["um"][s])): h = max(side(S, Z["um"][s]) // 2, 96); K.append(np.stack(np.meshgrid(*[np.arange(max(x - h, 0) // 128, (x + h - 1) // 128 + 1) for x in c], indexing="ij"), -1).reshape(-1, 3))
        K = np.unique(np.concatenate(K), axis=0); d = f"{D}/z{s}"; F = [f"{d}/c/%d/%d/%d" % tuple(k) for k in K]; z = [os.path.getsize(f) for f in F if os.path.exists(f)]; n = len(F) - len(z); print(scan, len(K), "pieces of 128^3,", n, f"still to come, some {n * (np.mean(z) if z else 3e5) / 1e9:.2f} GB" + ("" if z else " (at .3 MB each)"), flush=True)
        if not dry: print(" ", ct.get(ct.ASH + str(scan).replace("/", "/volumes/", 1) + ("" if str(scan)[-1].isdigit() else "/0"), d, K, threads), flush=True)
def field(f, h):   # a tile's turns, half the voxels an axis
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(np.fromfile(f, "u1")[:2 * h ** 3].view("<i2").reshape(h, h, h) / 2048., .7)
def at(v, p, o): from_ = ((p - o) / 2 - .25).T; from scipy.ndimage import map_coordinates; return map_coordinates(v, from_, order=1, mode="nearest")
SKIP = int(sys.argv[sys.argv.index("--skip") + 1]) if "--skip" in sys.argv else 0
def loop(D, S, only, tiles):   # tiles(gap, scan, box's corner, box, middles in it) -> for each middle its field and the field's corner in the box
    V, RV = np.full(len(Z["P"]), np.nan), np.full(len(Z["R"]), np.nan); done = 0
    for s in range(len(Z["scan"])):
        um = Z["um"][s]; G = np.flatnonzero(Z["sc"] == s)[SKIP:][:only or None]
        for g in G:
            A, B = legs(g, um); L = A + B; W = windows(L, side(S, um)); h = max(side(S, um) // 2, 96); C = np.array([c for c, _ in W]); a = np.maximum(C.min(0) - h, 0) // 2 * 2; e = C.max(0) + h - a; e += e % 2; st = {}; by = {}
            for k, ((c, t), (v, o)) in enumerate(zip(W, tiles(g, s, a, e, C - a))):
                w = sorted({i for q in t for i in q}); f = [i for i in w if np.ndim(L[i])]; sg = 1.
                if f: x, n = np.concatenate([pts(L[i]) - a for i in f]), np.concatenate([Z["N"][L[i]].astype(float) for i in f]); sg = -1. if np.median(at(v, x + OFF * n, o) - at(v, x - OFF * n, o)) < 0 else 1.
                for i in w: st[k, i] = sg * at(v, pts(L[i]) - a, o)
                for q in t: by[q] = k   # the window an item is read in
            for i, l in enumerate(L):
                if not np.ndim(l):
                    if (i,) in by: q = st[by[(i,)], i]; RV[-1 - l] = q[1] - q[0]
                    continue
                if l[0] in Z["off"]: k = by.get((i, i + 1), by.get((i,))); V[l] = np.nan if k is None else st[k, i] - st[k, i][0]; continue   # a fibre begins
                m = by.get((i - 1, i))
                if k is None or m is None: k = None; continue   # (nothing is known past a piece not read)
                V[l] = st[m, i] + np.median(V[L[i - 1]] - st[m, i - 1]); k = m
            done += 1; print(f"gap {done}: {str(Z['scan'][s])[:9]} {Z['gap_mm'][g]:.1f} mm, {len(W)} windows", flush=True)
    return np.r_[V, RV]
def box(D, s, a, e, T): subprocess.run([VB, f"{D}/z{s}", *map(str, a), *map(str, e), T + "/box.u8", "8"], check=True, stdout=subprocess.DEVNULL); return T + "/box.u8"
def read(D, ck, S, name, only=0):
    AX = json.load(open(os.environ["AXES"])) if "AXES" in os.environ else None; B = (os.environ.get("BIGNET") or SY + "/out/bignet" + X_).split("|")
    with tempfile.TemporaryDirectory(dir="/dev/shm" if os.path.isdir("/dev/shm") else None) as T:
        def tiles(g, s, a, e, C):
            um = Z["um"][s]; R = side(S, um); f = box(D, s, a, e, T) if D else T + "/none"; np.savetxt(T + "/at", C, "%d", newline="\n"); ax = []
            if AX: A = np.array(AX[str(Z["scan"][s]).replace(".zarr", "")]["axis"], float); ax = ["--axis", ",".join(f"{np.interp(a[0] + z, A[:, 0], A[:, i]) - a[i]:.1f}" for z in (0, e[0]) for i in (1, 2))]
            q = subprocess.run([*B, "tiles", ck, f, *map(str, e), T, "--side", str(S), "--um", f"{um:.4f}", "--at", T + "/at", "--tile", str(R), "--minfg", "0", *ax], capture_output=True, text=True)
            if q.returncode: raise SystemExit(q.stdout[-500:] + q.stderr[-800:])
            for k, c in enumerate(C): f = f"{T}/t{k:07d}.bin"; v = field(f, R // 2); os.remove(f); yield v, c - R // 2
        V = loop(D, S, only, tiles)
    if D: np.save(f"{D}/{name}-{S}-long.npy", V)
    return V
def v3(D, wsm, ck, only=0, name="v3"):
    q = subprocess.Popen([wsm, "serve", ck], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    with tempfile.TemporaryDirectory(dir="/dev/shm" if os.path.isdir("/dev/shm") else None) as T:
        T = T.replace("\\", "/")
        def tiles(g, s, a, e, C):
            b = np.fromfile(box(D, s, a, e, T), "u1").reshape(*e); t = np.zeros((192 * len(C), 192, 192), "u1")   # the windows one upon the other: one job, so that the card is not kept waiting
            for k, c in enumerate(C): lo, hi = np.maximum(c - 96, 0), np.minimum(c + 96, e); o = lo - c + 96; t[192 * k:192 * (k + 1)][tuple(slice(x, x + z - y) for x, y, z in zip(o, lo, hi))] = b[tuple(slice(y, z) for y, z in zip(lo, hi))]
            assert not os.path.exists(T + "/w"); t.tofile(T + "/w.u8"); q.stdin.write(f"{T}/w.u8 {192 * len(C)} 192 192 {T}/w --overlap 0 --minfg 0 --pack 0\n"); q.stdin.flush()
            while True:
                l = q.stdout.readline(); assert l, "wsm serve ended"
                if l.startswith("wsm tiles:"): break
            I = {tuple(map(int, r[4:7])): int(r[0]) for r in (l.split() for l in open(next(f"{T}/w/{f}" for f in os.listdir(T + "/w") if f.endswith(".tsv"))) if l.strip() and l[0].isdigit())}; assert len(I) == len(C), "not a tile a window"
            F = [field(f"{T}/w/t{I[192 * k, 0, 0]:07d}.bin", 96) for k in range(len(C))]; shutil.rmtree(T + "/w")   # gone before the first is handed out: wsm keeps tiles that are there, and nobody asks for a line after the last one
            for v, c in zip(F, C): yield v, c - 96
        V = loop(D, 512, only, tiles)
    q.stdin.close(); q.wait(); np.save(f"{D}/{name}-long.npy", V)
def ends(V, t=None):   # a net's gaps: the middle of the fibres' drift at the far rim, in its own turns; nan: not read. And what it counts for a turn
    n = len(Z["P"]); t = t or (np.nanmedian(abs(V[n:])) if len(V) > n else 1.); d = V[Z["off"][1:] - 1] / t; return np.array([np.median(x) if len(x := d[(Z["gap"] == g) & np.isfinite(d)]) else np.nan for g in range(len(Z["sc"]))]), t
def say(D, names, Vs=None):
    T_ = [float(n.split(":")[1]) if ":" in n else None for n in names]; names = [n.split(":")[0] for n in names]; Vs = Vs or [np.load(f"{D}/{n}-long.npy") for n in names]; E = [ends(V, t) for V, t in zip(Vs, T_)]; ok = np.isfinite([e for e, _ in E]).all(0); n = len(Z["P"]); W = np.array([abs(e) > .5 for e, _ in E]).astype(float); rng = np.random.default_rng(1); pl = np.array([f"{s}{p}" for s, p in zip(Z["sc"], Z["place"])]); mm = Z["gap_mm"]
    def err(k, x): u = np.unique(pl[k]); by = [np.flatnonzero(k & (pl == q)) for q in u]; return np.std([x[np.concatenate([by[j] for j in rng.integers(0, len(u), len(u))])].mean() for _ in range(1000)])
    for t, k in [(str(z).split("/")[0] + ", all", ok & (Z["sc"] == s)) for s, z in enumerate(Z["scan"])] + [("both, 4 to 6 mm", ok & (mm < 6)), ("both, 6 mm and over", ok & (mm >= 6)), ("both, all", ok)]:
        if k.sum() < 8: continue
        print(f"{t}: {k.sum()} gaps of {len(np.unique(pl[k]))} places, {np.median(mm[k]):.1f} mm in the middle")
        for i, m in enumerate(names): print(f"  {m:16s} wrong at the far rim {100 * W[i, k].mean():5.1f} +- {100 * err(k, W[i]):.1f} %" + (f"; against {names[0]} {100 * (W[i] - W[0])[k].mean():+5.1f} +- {100 * err(k, W[i] - W[0]):.1f}" if i else "") + f"; middle drift {np.median(abs(E[i][0][k])):.2f} turns; a turn counts {E[i][1]:.2f}")
    L = np.flatnonzero(ok[Z["gap"]]); st = {s: 6 * Z["um"][s] / 1000 for s in range(len(Z["um"]))}; print("along single fibres, over half a turn off after .5, 1, 2.5, 4, 6 mm, % (errors: places drawn anew):")
    for m, V, (_, t) in zip(names, Vs, E):
        r = []
        for mm_ in (.5, 1, 2.5, 4, 6):
            x = np.array([(np.sum(d), len(d)) for i in L for a, e, j in [(Z["off"][i], Z["off"][i + 1], int(round(mm_ / st[Z["sc"][Z["gap"][i]]])))] for d in [abs(V[a + j:e] - V[a:max(e - j, a)]) / t > .5 if e - a > j else np.zeros(0)]], float); q = pl[Z["gap"][L]]; u = np.unique(q); x = np.array([x[q == y].sum(0) for y in u]); b = x[rng.integers(0, len(u), (1000, len(u)))].sum(1); r.append(f"{100 * x[:, 0].sum() / max(x[:, 1].sum(), 1):5.1f} +- {100 * np.std(b[:, 0] / np.maximum(b[:, 1], 1)):.1f}" if x[:, 1].sum() else "   -      ")
        print(f"  {m:16s}", "  ".join(r))
    G = np.unique(Z["gap"][L]); O = []; print(f"one number a gap: the share over half a turn off 2.5, 4 and 6 mm on and at the far end, the four averaged ({len(G)} gaps; errors: places drawn anew):")
    for V, (_, t) in zip(Vs, E):
        o = np.full(len(Z["sc"]), np.nan)
        for g in G: o[g] = np.mean([np.mean(abs(np.concatenate(d)) / t > .5) for q in (2.5, 4, 6, None) for d in [[V[a + j:e] - V[a:e - j] for i in np.flatnonzero(Z["gap"] == g) for a, e in [(Z["off"][i], Z["off"][i + 1])] for j in [int(round(q / st[Z["sc"][g]])) if q else e - a - 1] if e - a > j > 0]] if d])
        O.append(o)
    k = np.isfinite(O).all(0)
    for i, m in enumerate(names): print(f"  {m:16s} {100 * O[i][k].mean():5.1f} +- {100 * err(k, O[i]):.1f}" + (f"; against {names[0]} {100 * (O[i] - O[0])[k].mean():+5.1f} +- {100 * err(k, O[i] - O[0]):.1f}" if i else ""))
def boxes():
    w = np.repeat(Z["gap"], np.diff(Z["off"]))
    for s, scan in enumerate(Z["scan"]): print(json.dumps(dict(scan=str(scan), um=float(Z["um"][s]), boxes=[[*map(int, Z["P"][w == g].min(0)), *map(int, Z["P"][w == g].max(0) + 1)] for g in np.flatnonzero(Z["sc"] == s)])))
def test():   # a stand-in for the net answers a slope across the sheets that also drifts along them, its sign thrown anew in every window: the drift must come out
    global Z
    r = np.random.default_rng(5); P, off, gap, R, rg, N = [], [0], [], [], [], []
    for g in range(24):
        for k in range(3): n = r.integers(80, 160); P.append(np.c_[np.full(n, 500. + 20 * k), 600 + .3 * 6 * np.arange(n), 700 + .954 * 6 * np.arange(n)]); off.append(off[-1] + n); gap.append(g); N.append(np.tile([0, .954, -.3], (n, 1)))
        for j in (5, 40, 75): R.append(np.stack([P[-1][j], P[-1][j] + 14 * N[-1][0]])); rg.append(g)
    Z = dict(P=np.concatenate(P), off=np.array(off), gap=np.array(gap), R=np.array(R), rgap=np.array(rg), N=np.concatenate(N), sc=np.arange(24) % 2, um=np.array([9.362, 8.64]), scan=np.array(["a/a.zarr", "b/b.zarr"]), gap_mm=np.array([6 * 9e-3 * (off[3 * g + 3] - off[3 * g + 2]) for g in range(24)]), place=np.arange(24) // 2); al = np.array([0, .3, .954])
    for slope in (.0002, .0012):   # turns a voxel along the sheet
        with tempfile.TemporaryDirectory() as D:
            f = D + "/net.py"; open(f, "w").write(f"""import sys, numpy as np
a = sys.argv; T, R = a[7], int(a[a.index('--tile') + 1]); h = R // 2; r = np.random.default_rng(int(open(a[a.index('--at') + 1]).read().split()[1]))
for k, l in enumerate(open(a[a.index('--at') + 1])):
    c = np.array(l.split(), int); g = [2 * np.arange(h) + .5 + c[q] - h for q in range(3)]; w = np.array([0, .954, -.3]) / 14 + {slope} * np.array([0, .3, .954]); v = r.choice([-1, 1]) * (w[1] * g[1][:, None] + w[2] * g[2] - w @ c + np.zeros((h, 1, 1)))
    open(f'{{T}}/t{{k:07d}}.bin', 'wb').write(np.round(v * 2048).astype('<i2').tobytes() + bytes(h ** 3))
"""); os.environ["BIGNET"] = sys.executable + "|" + f; import contextlib, io
            with contextlib.redirect_stdout(io.StringIO()): V = read("", "none", 512, "t")
            i = np.array(off[1:]) - 1; j = np.array(off[:-1]); w = slope * ((Z["P"][i] - Z["P"][j]) @ al); e = abs(V[i] - w); print("slope", slope, "largest error at the far rim, turns", e.max().round(3), "of a drift of", w.max().round(2), "; a step across", np.median(V[len(Z['P']):]).round(3)); assert e.max() < .06
            say("", ["a", "b"], [V, V])
if __name__ == "__main__":
    a = sys.argv[1:]; o = lambda k, d: a[a.index(k) + 1] if k in a else d; S, only = int(o("--side", 512)), int(o("--only", 0))
    if a[0] == "test": test()
    elif a[0] == "fetch": fetch(a[1], S, int(o("--threads", 6)), "--dry" in a)
    elif a[0] == "v3": v3(*a[1:4], only, o("--name", "v3"))
    elif a[0] == "read": read(a[1], a[2], S, o("--name", "net"), only)
    elif a[0] == "say": say(a[1], a[2:])
    elif a[0] == "boxes": boxes()
