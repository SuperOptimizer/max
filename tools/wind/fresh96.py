"""fresh96.py pick OUT.tsv --n 16000 [--keep FILE,..] [--old LIST] [--worst FILE] [--seed 1]    places for boxes that no unwrap has numbered, for the 9.6 um net (synth docs/next.md); private: it names prize scrolls
fresh96.py pick OUT.tsv --judge2 [--n 240]          the second judge's boxes (docs/forbidden.md): on the ten scrolls of the winding net's judge, on their vctomo scans, as many on each, a box's length or more apart; the file of forbidden places is asked for `judge2` alone. OUT is data/judge2.tsv
fresh96.py run PLACES.tsv OUT [--batch 48] [--workers 12] [--cut 10] [--conns 4] [--n N] [--stop UNIX]   fetches them, has WSM v3 number them (dense96.py: nine windows a box, a cell counts where they agree), packs them: OUT/NAME.syn, OUT/log.tsv
A box is 2 x 2 x 2 of the scan's own packed pieces of 128^3 voxels (at 7.9 to 9.6 um: 2.0 to 2.5 mm a side): a third of the traffic of a box laid anywhere, no two boxes of a scan share ground, and the picture is packed again at volcomp's finest step (the pieces themselves would read a little otherwise: some scans are smoothed across their borders as they are read). The net's windows of 192 lie anywhere in it.
pick. Ground: at least 85 % scan by a map of 32 voxels; both files of forbidden places are asked, for `wind` and for `v3`, and the ink nets' held-out pieces are left out too; 1 mm clear of every place in --keep (held-back boxes, test places: scroll or name, scan, um, corners), on every scan of that scroll a map leads to; a scan without such a map is left out; middles 1.5 mm from those of the boxes in --old, on the same scan.
Numbers: a scroll's share goes with the root of its ground, times how the last net does there (--worst: lines `SCROLL n e12 e32 e64 e128`; twice the mean at most, half at least; 1.3 for a scroll it has not seen). Its newest reconstruction of 8 to 9.4 um gets six tenths, its other scans the rest.
Half of a scroll's boxes come from its most solid fifth (pressed packets), the rest evenly over height and radius"""
import json, os, re, shutil, subprocess, sys, time, multiprocessing as mp
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); [sys.path.insert(0, p) for p in (H + "/../atlas", H + "/..", H)]
import ct, forbid
opt = lambda k, d: type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
VB = os.environ.get("VCBOX", H + "/../../out/vcbox"); PK = os.environ.get("BOXPACK", "boxpack"); SHM = os.environ.get("SHM", "/dev/shm"); C, N = 128, 256; F = "vctomo-pag1000-masked"
SC = [l.split() for l in f"""PHerc0009B 20261223152530-8.640um-1.2m-116keV-{F} 0 8.64
PHerc0009B 20250820154339-2.401um-0.3m-77keV-masked 2 9.604
PHerc0009B 20260319104112-2.401um-0.3m-77keV-masked 2 9.604
PHerc0139 20261223220525-9.362um-1.2m-113keV-{F} 0 9.362
PHerc0139 20260102150214-2.399um-0.2m-78keV-masked 2 9.596
PHerc0139 20250820105138-2.403um-0.2m-77keV-masked 2 9.612
PHerc0139 20250822062710-2.403um-0.2m-77keV-masked 2 9.612
PHerc0139 20260319133050-2.403um-0.2m-77keV-masked 2 9.612
PHerc0139 20260319133554-2.403um-0.2m-77keV-masked 2 9.612
PHerc0172 20261206143101-7.910um-53keV-vctomo-pag80-masked 0 7.91
PHerc0175A 20250521115057-8.640um-1.2m-116keV-masked 0 8.64
PHerc0191 20261223220531-9.362um-1.2m-113keV-{F} 0 9.362
PHerc0211 20261223201402-9.362um-1.2m-113keV-{F} 0 9.362
PHerc0306B 20261202112005-8.640um-1.2m-116keV-{F} 0 8.64
PHerc0343 20261223155043-8.640um-1.2m-116keV-{F} 0 8.64
PHerc0343P 20261223151716-8.640um-1.2m-116keV-{F} 0 8.64
PHerc0343P 20260304131111-2.215um-0.4m-111keV-masked 2 8.86
PHerc0358 20261223203033-9.362um-1.2m-113keV-{F} 0 9.362
PHerc0483B 20251124083638-8.640um-1.2m-116keV-masked 0 8.64
PHerc0525 20261202220017-8.139um-1.65m-99keV-masked 0 8.139
PHerc0800 20250521135224-8.640um-1.2m-116keV-masked 0 8.64
PHerc0814 20261223201937-9.362um-1.2m-113keV-{F} 0 9.362
PHerc0814 20260309142202-2.399um-0.2m-78keV-masked 2 9.596
PHerc0826 20250821151701-9.362um-1.2m-113keV-masked 0 9.362
PHerc0841 20250821151531-9.366um-1.2m-113keV-masked 0 9.366
PHerc0841 20260319124803-2.403um-0.2m-77keV-masked 2 9.612
PHerc0846A 20250728152254-9.362um-1.2m-113keV-masked 0 9.362
PHerc0846A 20260319102732-2.403um-0.2m-77keV-masked 2 9.612
PHerc0846B 20250804142305-9.362um-1.2m-113keV-masked 0 9.362
PHerc1299 20260309130042-2.399um-0.2m-78keV-masked 2 9.596
PHerc1447 20261223155235-8.640um-1.2m-116keV-{F} 0 8.64
PHerc1447 20261223111419-8.139um-1.6m-99keV-masked 0 8.139
PHerc1482p 20261201174606-8.139um-1.65m-99keV-masked 0 8.139
PHerc1545 20250821151648-9.362um-1.2m-113keV-masked 0 9.362
PHerc1585p 20261205015902-8.139um-1.65m-99keV-masked 0 8.139
PHerc1592p 20261204170816-8.139um-1.65m-99keV-masked 0 8.139
PHerc1667 20251217075048-2.399um-0.2m-78keV-masked 2 9.596
PHerc1756p 20261205132653-8.139um-1.65m-99keV-masked 0 8.139
PHercMAN5 20260311104824-2.399um-0.2m-78keV-masked 2 9.596
PHercMANB 20260323091048-2.399um-0.2m-78keV-masked 2 9.596
PHercMANBp 20251216152116-2.399um-0.2m-78keV-masked 2 9.596
PHercParis4 20260411134726-2.400um-0.2m-78keV-masked 2 9.6
PHercParis4 20260323153942-2.400um-0.2m-137keV-masked 2 9.6
cass94snumero 20261205154307-8.139um-1.65m-99keV-masked 0 8.139""".splitlines()]   # scroll, scan, level, um there. (PHercParis3 stays out: paused by 27 December 2026)
TWO = "--judge2" in sys.argv
if TWO: SC = [f"{s} {v}-{u}um-1.2m-{k}keV-{F} 0 {float(u):g}".split() for s, v, u, k in (l.split() for l in """PHerc0125 20261223220532 9.362 113
PHerc0175B 20261223152650 8.640 116
PHerc0257 20261223202814 9.362 113
PHerc0268 20261223214137 8.640 116
PHerc0483A 20261223153213 8.640 116
PHerc0490A 20261223153121 8.640 116
PHerc0490B 20261223160523 8.640 116
PHerc0813 20261223203449 9.362 113
PHerc1203 20261223201356 9.362 113
PHerc1218 20261223210333 8.640 116""".splitlines())]
def why_not(T, s, v, lo, hi):   # both files, for a winding net and for v3's labels; and the ink nets' held-out pieces (not the scrolls they keep out whole): ink labels will lie on surfaces this net has found
    if TWO: return T.T[0].ask("judge2", s, v, lo, hi)
    return next((y for u in ("wind", "v3") for y in [T.ask(u, s, v, lo, hi)] if y), None) or (None if T.T[1].scroll("ink", s) else T.T[1].ask("ink", s, v, lo, hi))
url = lambda s, v, l: ct.ASH + f"{s}/volumes/{v}.zarr/{l}"
def boxes(f):   # a file of places: [what] [scroll] scan um lo hi, level 0 voxels of that scan
    for l in open(f, encoding="utf8"):
        if l[0] != "#" and l.strip(): w = l.split(); yield w[-9] if len(w) > 9 else w[0], w[-8], float(w[-7]), np.array(w[-6:-3], float), np.array(w[-3:], float)
def ground(a):   # a scan's mask at a 32nd of the size: for each lattice place (first corner, in pieces of 128) how much of the box is scan, and its mean grey
    s, v, l, um = a; d = f"{SHM}/fresh-map-{v.split('-')[0]}"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d); u = ct.ASH + f"{s}/volumes/{v}.zarr/"; l = int(l); sh = ct.meta(u + str(l), d + "/a")[0]; assert ct.meta(u + str(l), d + "/a")[1] == C, "pieces of another size"
    k = 5; m5 = u + str(l + 5)
    if not ct.fetch(m5 + "/zarr.json"): k = 4 if ct.fetch(u + f"{l + 4}/zarr.json") else 3; m5 = u + str(l + k)
    e = ct.meta(m5, d + "/b")[0]; K = np.stack(np.meshgrid(*[np.arange((x - 1) // C + 1) for x in e], indexing="ij"), -1).reshape(-1, 3); ct.get(m5, d + "/b", K, 8); subprocess.run([VB, d + "/b", "0", "0", "0", *map(str, e), d + "/r", "2"], check=True, stdout=subprocess.DEVNULL); m = np.fromfile(d + "/r", "u1").reshape(e); shutil.rmtree(d); w = C >> k
    n = [min(sh[i] // C, m.shape[i] // w) for i in range(3)]; m = m[:n[0] * w, :n[1] * w, :n[2] * w].reshape(n[0], w, n[1], w, n[2], w); on, g = (m > 0).mean((1, 3, 5), dtype="f4"), m.mean((1, 3, 5), dtype="f4"); t = lambda a: sum(a[i:n[0] - 1 + i, j:n[1] - 1 + j, k_:n[2] - 1 + k_] for i in (0, 1) for j in (0, 1) for k_ in (0, 1)) / 8; return sh, t(on), t(g)
def pick(out):
    T, M = forbid.both(), forbid.joined(); r = np.random.default_rng(opt("--seed", 1)); want = opt("--n", 240 if TWO else 16000); um0 = lambda x: float(x[3]) / 2 ** int(x[2]); I = lambda x: x[1].split("-")[0]
    err = {}
    if "--worst" in sys.argv: err = {w[0]: float(w[4]) for w in map(str.split, open(opt("--worst", ""))) if len(w) == 6}
    keep = [b for f in opt("--keep", "").split(",") if f for b in boxes(f)]; whose = {y: s for s, a in M.items() for y in (*a, *(z for b in a.values() for z in b))} | T.T[0].scans; K = {}; lost = set()
    for _, v, u, lo, hi in keep:
        s = whose.get(v) or sys.exit(f"whose scan is {v}?"); m1 = 1000 / u
        for x in SC:
            if x[0] != s: continue
            if I(x) == v: K.setdefault(I(x), []).append((lo - m1, hi + m1)); continue
            m = M.get(s, {}).get(v, {}).get(I(x))
            if m is None: lost.add((s, v, I(x))); continue
            m = np.array(m); c = np.array([[(lo - m1, hi + m1)[i >> q & 1][q] for q in range(3)] for i in range(8)]) @ m[:, :3].T + m[:, 3]; K.setdefault(I(x), []).append((c.min(0), c.max(0)))
    for s, v, x in sorted(lost): print(f"no map from {v} to {x} ({s}): places to stay clear of cannot be carried over")
    old = {}
    if "--old" in sys.argv:
        for d in open(opt("--old", "")).read().split():
            if not os.path.exists(d + "/box.txt"): continue
            B = {l.split()[0]: l.split()[1:] for l in open(d + "/box.txt") if l.strip()}
            if "real" in B: old.setdefault(B["real"][0].split("/")[1].split("-")[0], []).append(np.array(B["at"], float) + float(B["step"][0]) * float(B["n"][0]) / 2)
    with mp.get_context("spawn").Pool(8) as p: G = p.map(ground, SC, 1)
    A = []
    for x, (sh, on, g) in zip(SC, G):   # what is free
        q = 2 ** int(x[2]); z = np.argwhere(on >= .85); lo = z * C * q; hi = lo + N * q; ok = np.ones(len(z), bool); why = {}
        for i in range(len(z)):
            y = "no map to a test place's scan" if I(x) in {q[2] for q in lost} else why_not(T, x[0], I(x), lo[i], hi[i])
            if y: ok[i] = False; why[y] = why.get(y, 0) + 1
        for a, b in K.get(I(x), []): h = ((lo < b) & (hi > a)).all(1) & ok; why["clear of a test place"] = why.get("clear of a test place", 0) + int(h.sum()); ok &= ~h
        if I(x) in old:
            o = np.array(old[I(x)]); h = np.array([(np.linalg.norm(o - c, axis=1) < 1500 / um0(x)).any() for c in (lo + hi) / 2]) & ok if len(z) else ok; why["beside an old box"] = int(h.sum()); ok &= ~h
        A.append((z[ok], g[tuple(z[ok].T)] / np.maximum(on[tuple(z[ok].T)], .1))); print(x[0], I(x), f"{len(z)} places, {ok.sum()} free;", why, flush=True)
    S = {}; [S.setdefault(x[0], []).append(i) for i, x in enumerate(SC)]; mm3 = lambda i: len(A[i][0]) * (C * float(SC[i][3]) / 1000) ** 3; e0 = np.mean([err[s] for s in S if s in err]) if err else 1
    W = {s: np.sqrt(sum(mm3(i) for i in L)) * (np.clip(err[s] / e0, .5, 2) if s in err else 1.3) for s, L in S.items()}; o = []
    room = {i: len(A[i][0]) / 8 * .5 for i in range(len(SC))}; share = {i: (1 if len(L) == 1 else .6 if j == 0 else .4 / (len(L) - 1)) for L in S.values() for j, i in enumerate(L)}; num = dict.fromkeys(room, 0.)
    for _ in range(30):   # what a small scan cannot take goes to the others
        free = [i for i in room if num[i] < room[i] - 1]; left = want - sum(num.values())
        if left < 1 or not free: break
        t = sum(W[SC[i][0]] * share[i] for i in free)
        for i in free: num[i] = min(room[i], num[i] + left * W[SC[i][0]] * share[i] / t)
    if TWO: num = dict.fromkeys(num, want / len(SC))
    for i, x in enumerate(SC):
        z, g = A[i]; n = int(round(num[i])); used = set(); got = 0
        if not n or not len(z): continue
        solid = g >= np.quantile(g, .8); c = np.array([z[z[:, 0] == k][:, 1:].mean(0) if (z[:, 0] == k).any() else (0, 0) for k in range(z[:, 0].max() + 1)]); rad = np.hypot(*(z[:, 1:] - c[z[:, 0]]).T); hs = np.unique(z[:, 0]); by = {h: np.flatnonzero(z[:, 0] == h) for h in hs}
        for t in range(60 * n):
            if got >= n: break
            if t % 2 == 0: j = r.choice(np.flatnonzero(solid)) if t < 30 * n else r.integers(len(z))
            else: b = by[r.choice(hs)]; j = b[abs(rad[b] - r.random() * rad[b].max()).argsort()[:4]]; j = r.choice(j)
            P = [(z[j, 0] + a, z[j, 1] + b, z[j, 2] + c_) for a in (0, 1) for b in (0, 1) for c_ in (0, 1)]
            if any(p in used for p in P) or TWO and any(max(abs(z[j] - np.array(q[4:7]) // C)) < 4 for q in o if q[1] == x[1]): continue
            used.update(P); got += 1; o.append([x[0], x[1], x[2], x[3], *(z[j] * C), int(solid[j])])
        print(f"{x[0]:14s} {I(x)} wanted {n}, got {got}, of them solid {sum(q[7] for q in o[-got:]) if got else 0}", flush=True)
    o = [o[i] for i in r.permutation(len(o))]
    with open(out, "w", newline="\n") as f: f.write(("# the second judge's boxes, of 256^3 voxels: first corner in voxels of that scan's level; made by tools/wind/fresh96.py pick --judge2, not by hand; tools/forbid.py make bars them for every training list, with this file's hash\n" if TWO else "") + "scroll\tscan\tlevel\tum\tz\ty\tx\tsolid\n" + "".join("\t".join(map(str, q)) + "\n" for q in o))
    print(len(o), "places in", out, "of", len({q[0] for q in o}), "scrolls")
def otsu(c): h = np.bincount(c[c > 0].ravel(), minlength=256).astype(float); x = np.arange(256); w = h.cumsum(); s = (h * x).cumsum(); a = np.maximum(w, 1); b = np.maximum(w[-1] - w, 1); return (w * (w[-1] - w) * (s / a - (s[-1] - s) / b) ** 2).argmax()
def name(q): return f"{q[0]}-{q[1].split('-')[0]}-{int(q[4]) // C:03d}{int(q[5]) // C:03d}{int(q[6]) // C:03d}"
def cut(a):   # a box as a folder in memory: the picture, papyrus or not (over the threshold that parts its greys best), its text, the scan's pieces
    q, conns = a; nm = name(q); d = f"{SHM}/fresh/{nm}"; g0 = ct.GOT[1]
    try:
        shutil.rmtree(d, ignore_errors=True); os.makedirs(d); u = url(q[0], q[1], q[2]); o = [int(v) for v in q[4:7]]; k = 2 ** int(q[2]); lo = [v * k for v in o]
        if y := why_not(FB, q[0], q[1].split("-")[0], lo, [v + N * k for v in lo]): shutil.rmtree(d); return nm, "refused: " + y, 0   # (asked again, by this machine's file)
        ct.get(u, d + "/z", [[o[0] // C + a, o[1] // C + b, o[2] // C + c] for a in (0, 1) for b in (0, 1) for c in (0, 1)], conns); subprocess.run([VB, d + "/z", *map(str, o), *[str(N)] * 3, d + "/ct.u8", "1"], check=True, stdout=subprocess.DEVNULL); c = np.fromfile(d + "/ct.u8", "u1").reshape(N, N, N)
        if (c > 0).mean() < .7: shutil.rmtree(d); return nm, "mostly outside the scan", ct.GOT[1] - g0
        ((c > otsu(c)).reshape(N // 2, 2, N // 2, 2, N // 2, 2).mean((1, 3, 5)) >= .5).astype("u1").tofile(d + "/m.u8"); open(d + "/box.txt", "w", newline="\n").write(f"um {float(q[3]):.4f}\nn {N} {N} {N}\nreal {q[0]}/{q[1]}.zarr level {q[2]}\nat {lo[0]} {lo[1]} {lo[2]}\nstep {k}\nplace v3 {'solid' if q[7] == '1' else 'even'}\n"); return nm, "cut", ct.GOT[1] - g0
    except (Exception, SystemExit) as e: shutil.rmtree(d, ignore_errors=True); return nm, "FAILED " + repr(e)[:160], 0
def init(): global FB; FB = forbid.both(); os.nice(5)
def label(a):   # v3's nine readings -> one packed box; the folder in memory goes
    d, T, i0, out, conns = a; import dense96; nm = d.split("/")[-1]; O = f"{SHM}/fresh-out"
    try:
        r = dense96.label((d, T, i0, O))
        if r.endswith("\tok"):
            q = f"{O}/{nm}"; p = subprocess.run([PK, q, f"{out}/.{nm}", "--threads", "1", "--q", "1"], capture_output=True, text=True)
            if p.returncode: r = r[:-2] + "FAILED to pack: " + (p.stdout + p.stderr)[-160:].replace("\n", " ")
            else: os.replace(f"{out}/.{nm}", f"{out}/{nm}.syn")
            if not os.environ.get("KEEP"): shutil.rmtree(q)
    except Exception as e: r = f"{nm}\t\t\t\t\t\t\tFAILED {e!r}"[:300]
    if not os.environ.get("KEEP"): shutil.rmtree(d, ignore_errors=True)
    return r
def run(places, out):
    from collections import deque; import dense96; os.makedirs(out, exist_ok=True); os.makedirs(SHM + "/fresh", exist_ok=True); lg = out + "/log.tsv"; done = {l.split("\t")[0] for l in open(lg)} if os.path.exists(lg) else set(); L = [l.split("\t") for l in open(places).read().splitlines() if l[0] != "#" and l[:7] != "scroll\t"][:opt("--n", 1 << 30)]; L = [q for q in L if name(q) not in done]; B, S = opt("--batch", 48), dense96.S; t0 = time.time(); by = n = ok = 0; why = {}; stop = opt("--stop", 0.); W = dense96.corners(N); X = mp.get_context("spawn"); w = opt("--workers", 12); A = X.Pool(opt("--cut", 10), init); P = X.Pool(w, init); print(len(L), "places to read,", len(done), "read before", flush=True)
    log = open(lg, "a"); src = iter(L); ahead = deque(); wait = deque(); ready = []; i0 = 0
    def feed():
        while len(ahead) < 3 * B and (q := next(src, None)) is not None: ahead.append(A.apply_async(cut, ((q, opt("--conns", 4)),)))
    def drain(some):
        nonlocal n, ok
        while wait and (len(wait) > some or wait[0][1].ready()):
            T, a = wait.popleft(); R = a.get(); shutil.rmtree(T); log.write("\n".join(R) + "\n"); log.flush(); n += len(R); ok += sum(r.endswith("\tok") for r in R); print(f"{n} read, {ok} kept, {time.time() - t0:.0f} s, {by / 1e9:.2f} GB in; left out before: {why}", flush=True)
    while True:
        feed()
        while ahead and len(ready) < B:
            nm, say, b = ahead.popleft().get(); by += b
            if say == "cut": ready.append(f"{SHM}/fresh/{nm}")
            else: k = say.split(":")[0][:40]; why[k] = why.get(k, 0) + 1; log.write(f"{nm}\t\t\t\t\t\t\t{say}\n")
            feed()
        if not ready or (stop and time.time() > stop): break
        T = f"{SHM}/fresh-t{i0}"; i0 += 1; shutil.rmtree(T, ignore_errors=True); os.makedirs(T); b, ready = ready, []
        with open(T + "/s.u8", "wb") as o:
            for d in b: c = np.fromfile(d + "/ct.u8", "u1").reshape(N, N, N); [c[z:z + S, y:y + S, x:x + S].tofile(o) for z, y, x in W]
        r = subprocess.run([os.environ["WSM"], "tiles", os.environ["WSMCK"], T + "/s.u8", str(len(b) * len(W) * S), str(S), str(S), T, "--side", str(S), "--overlap", "0", "--minfg", "0"], stdin=subprocess.DEVNULL, capture_output=True, text=True); os.remove(T + "/s.u8"); assert r.returncode == 0, r.stdout[-300:] + r.stderr[-500:]
        wait.append((T, P.map_async(label, [(d, T, j * len(W), out, 0) for j, d in enumerate(b)], 1))); drain(2)
    drain(0); [shutil.rmtree(d, ignore_errors=True) for d in ready]; log.close(); A.terminate(); P.close(); print(f"DONE {n} read, {ok} kept in {time.time() - t0:.0f} s, {by / 1e9:.2f} GB in; {why}")
if __name__ == "__main__":
    if len(sys.argv) < 3: raise SystemExit(__doc__)
    dict(pick=lambda: pick(sys.argv[2]), run=lambda: run(sys.argv[2], sys.argv[3]))[sys.argv[1]]()
