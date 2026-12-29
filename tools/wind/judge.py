"""judge.py fetch DIR | read DIR CKPT --side 512 [--name N] | v3 DIR WSM CKPT [--name v2] | v3in DIR WSM CKPT --keep 128 | say FILE.. | test: the 40 real boxes of 20 scrolls, solid places, two fibre traces side by side (ways.npz: 2,244 pairs, cut from synth's judge, docs/next.md). A net is wrong where both traces say, the same way, that it slips over half a turn.
Turns are brought to v3's by the middle step across a sheet, as there. A pair is read in one window that holds both traces whole; those too long for the window are left out, and v3 is scored on the same pairs. Boxes on scrolls that a source of the training touches (0358, 0800, later 0211) are said apart. Errors: scrolls drawn anew.
WAYS=ways-vct.npz: the same traces on the scrolls' vctomo reconstructions (tovct.py), where the net will be used; in DIR the boxes' names end with -vct. There v3 has to read anew as well: v3 DIR WSM CKPT, tiles of 192 at 96 voxels' steps, each pair from the tile it lies in the middle of; DIR/v3.npy or DIR/v3-vct.npy then stands in for its column.
A net must be read in windows of the size it learnt with: one of 256^3 read at 512^3 counts half the turns."""
import json, shutil, os, subprocess, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); SY = os.environ.get("SYNTH", os.path.join(H, "../../../synth")); X_ = ".exe" if os.name == "nt" else ""; WF = os.environ.get("WAYS", "ways.npz"); VCT = "-vct" if "vct" in WF else ""; Z = dict(np.load(H + "/" + WF))
OUT = ("PHerc1218",)   # closed since 28 December 2026: read by no net here, in no figure (docs/forbidden.md)
SEEN = tuple("PHerc" + x for x in "1218 0191 0211 0358 0800 0826 1545 0175A 0483B 0846A 0846B".split())   # scrolls a source lies on, or was to (0191), and the seven released for training on 27 December 2026 (docs/forbidden.md): they judge nothing any more. Figures from before that day on the old scans took the last six for unseen
def fetch(D):
    sys.path.insert(0, H + "/../atlas"); import ct, shutil
    os.makedirs(D, exist_ok=True)
    for i, n in enumerate(Z["name"]):
        f = f"{D}/{n}.u8"
        if os.path.exists(f) and os.path.getsize(f) == 384 ** 3: continue
        a = Z["at"][i]; K = np.stack(np.meshgrid(*[np.arange(x // 128, (x + 383) // 128 + 1) for x in a], indexing="ij"), -1).reshape(-1, 3); r = ct.get(ct.ASH + str(Z["scan"][i]).replace("/", "/volumes/", 1) + "/0", f"{D}/z{i}", K, 12); subprocess.run([os.environ.get("VCBOX", H + "/../../out/vcbox" + X_), f"{D}/z{i}", *map(str, a), "384", "384", "384", f, "8"], check=True); shutil.rmtree(f"{D}/z{i}"); print(n, r, np.fromfile(f, "u1")[::97].mean().round(1), flush=True)
def windows(P, w, S, um):   # as few windows of S^3 at 2.4 um as hold all the pairs w: (middle, pairs), voxels of the box
    R = int(S * 2.4 / um + 1e-6) // 2 * 2; lo, hi = P[w].min(1), P[w].max(1); mid = (np.round((lo + hi) / 4) * 2).clip(R // 2, 384 - R // 2).astype(int); left = np.ones(len(w), bool); C = []; ins = np.array([((lo >= c - R // 2 + 1) & (hi <= c + R // 2 - 2)).all(1) for c in mid])
    while left.any():
        n = (ins & left).sum(1); k = n.argmax()
        if not n[k]: break
        C.append((mid[k], w[ins[k] & left])); left &= ~ins[k]
    return C
def axis(b):   # AXES=FILE of axis.py, for a net that is told the way outwards: the scroll's axis in the box's voxels at its first plane and the one past its last
    if "AXES" not in os.environ: return []
    A = np.array(json.load(open(os.environ["AXES"]))[str(Z["scan"][b]).replace(".zarr", "")]["axis"], float); a = Z["at"][b]; return ["--axis", ",".join(f"{np.interp(a[0] + z, A[:, 0], A[:, i]) - a[i]:.1f}" for z in (0, 384) for i in (1, 2))]
def read(D, ck, S, name):
    from scipy.ndimage import gaussian_filter, map_coordinates
    P, box, um = Z["P"].astype(float), Z["box"], Z["um"]; V = np.full((len(P), 3), np.nan); T = f"{D}/t-{name}"; os.makedirs(T, exist_ok=True)
    for b in np.unique(box):
        if str(Z["name"][b]).startswith(OUT): continue
        R = int(S * 2.4 / um[b] + 1e-6) // 2 * 2; w = np.flatnonzero(box == b); CW = windows(P, w, S, um[b]); C, W = [c for c, _ in CW], [i for _, i in CW]
        if not C: continue
        nm = str(Z["name"][b]); np.savetxt(T + "/at", np.array(C), "%d", newline="\n"); q = subprocess.run([*(os.environ.get("BIGNET") or SY + "/out/bignet" + X_).split("|"), "tiles", ck, f"{D}/{nm}.u8", "384", "384", "384", T, "--side", str(S), "--um", f"{um[b]:.4f}", "--at", T + "/at", "--tile", str(R), "--minfg", "0", *axis(b)], capture_output=True, text=True)
        if q.returncode: raise SystemExit(q.stdout[-500:] + q.stderr[-800:])
        for k, (c, i) in enumerate(zip(C, W)):
            f = f"{T}/t{k:07d}.bin"; h = R // 2; v = gaussian_filter(np.fromfile(f, "u1")[:2 * h ** 3].view("<i2").reshape(h, h, h) / 2048., .7); os.remove(f); g = map_coordinates(v, ((P[i].reshape(-1, 3) - (c - h)) / 2 - .25).T, order=1, mode="nearest").reshape(-1, 6); V[i] = g[:, [1, 3, 5]] - g[:, [0, 2, 4]]
        print(nm, len(C), "windows,", sum(map(len, W)), "of", len(w), "pairs", flush=True)
    np.save(f"{D}/{name}-{S}{VCT}.npy", V); return V
def v3(D, wsm, ck, name="v3"):   # v3's own steps at the same points, read by us: on the old scans they must come out as the column in ways.npz
    from scipy.ndimage import gaussian_filter, map_coordinates
    P, box = Z["P"].astype(float), Z["box"]; V = np.full((len(P), 3), np.nan); n = 384
    for b in np.unique(box):
        if str(Z["name"][b]).startswith(OUT): continue
        nm = str(Z["name"][b]); T = f"{D}/{name}-{nm}"; w = np.flatnonzero(box == b); q = subprocess.run([wsm, "tiles", ck, f"{D}/{nm}.u8", *[str(n)] * 3, T, "--overlap", "96", "--minfg", "0", "--pack", "0"], capture_output=True, text=True)
        if q.returncode: raise SystemExit(q.stdout[-500:] + q.stderr[-800:])
        t = np.array([l.split() for l in open(next(f"{T}/{f}" for f in os.listdir(T) if f.endswith(".tsv"))) if l.strip() and l[0].isdigit()], int); O = t[:, 4:7]; far = np.abs(P[w][:, None] - (O[None, :, None] + 95.5)).max((2, 3)); k = far.argmin(1)
        for j in np.unique(k):
            i = w[(k == j) & (far[np.arange(len(w)), k] < 94)]; h = 96; v = gaussian_filter(np.fromfile(f"{T}/t{t[j, 0]:07d}.bin", "u1")[:2 * h ** 3].view("<i2").reshape(h, h, h) / 2048., .7); g = map_coordinates(v, ((P[i].reshape(-1, 3) - O[j]) / 2 - .25).T, order=1, mode="nearest").reshape(-1, 6); V[i] = g[:, [1, 3, 5]] - g[:, [0, 2, 4]]
        shutil.rmtree(T)
    np.save(f"{D}/{name}{VCT}.npy", V); W = np.stack([Z[c][:, 0] for c in "ABR"], 1); k = np.isfinite(V[:, 0]); s = np.sign((V * W).sum(1)); print(k.sum(), "of", len(k), "pairs read by v3; against its column in", WF, ": middle difference, turns", np.nanmedian(np.abs(V * s[:, None] - W), 0).round(3), "over half a turn apart", np.mean(np.abs(V * s[:, None] - W)[k] > .5, 0).round(4))
def wins(D, wsm, ck, S, keep):   # v3 with no more round a pair than a net of ours has: each window of read(.., S ..) in the middle of a tile of 192 of its own, all beyond KEEP voxels a side empty (keep 192: the whole tile)
    from scipy.ndimage import gaussian_filter, map_coordinates
    P, box, um = Z["P"].astype(float), Z["box"], Z["um"]; V = np.full((len(P), 3), np.nan); T = f"/dev/shm/wins-{keep}"; os.makedirs(T, exist_ok=True); q = subprocess.Popen([wsm, "serve", ck], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True); h = 96
    for b in np.unique(box):
        if str(Z["name"][b]).startswith(OUT): continue
        a = np.fromfile(f"{D}/{Z['name'][b]}.u8", "u1").reshape(384, 384, 384); J = []
        for c, i in windows(P, np.flatnonzero(box == b), S, um[b]):
            t = np.zeros((192,) * 3, "u1"); k = keep // 2; lo, hi = np.maximum(c - k, 0), np.minimum(c + k, 384); o = lo - c + 96; t[tuple(slice(x, x + z - y) for x, y, z in zip(o, lo, hi))] = a[tuple(slice(y, z) for y, z in zip(lo, hi))]; f = f"{T}/{len(J)}"; t.tofile(f + ".u8"); J.append((c, i, f)); q.stdin.write(f"{f}.u8 192 192 192 {f} --minfg 0 --pack 0\n")
        q.stdin.flush(); n = 0
        while n < len(J): l = q.stdout.readline(); assert l, "wsm serve ended"; n += l.startswith("wsm tiles:")
        for c, i, f in J: v = gaussian_filter(np.fromfile(f + "/t0000000.bin", "u1")[:2 * h ** 3].view("<i2").reshape(h, h, h) / 2048., .7); g = map_coordinates(v, ((P[i].reshape(-1, 3) - (c - 96)) / 2 - .25).T, order=1, mode="nearest").reshape(-1, 6); V[i] = g[:, [1, 3, 5]] - g[:, [0, 2, 4]]; shutil.rmtree(f); os.remove(f + ".u8")
    q.stdin.close(); q.wait(); os.rmdir(T); np.save(f"{D}/v3in{keep}-{S}{VCT}.npy", V); return V
def say(Vs, names, seen=SEEN, D=""):   # seen: scrolls a source lies on, or was to (0191 since step 13,900 of the second stage)
    Vs, names = list(Vs), list(names)
    if VCT:   # beside them the same pairs as read on the old scans
        Vs += [np.stack([Z[c][:, 0].copy() for c in "ABR"], 1)]; F = [f"{D}/{n.replace(VCT, '')}.npy" for n in names]; Vs += [np.load(f)[Z["pair"]] for f in F if os.path.exists(f)]; names += ["v3, old scans"] + [n.replace(VCT, "") + ", old scans" for n, f in zip(names, F) if os.path.exists(f)]
    if D and os.path.exists(f"{D}/v3{VCT}.npy") and VCT: V = np.load(f"{D}/v3{VCT}.npy"); [Z[c].__setitem__((slice(None), 0), V[:, i]) for i, c in enumerate("ABR")]
    if VCT: Z["nets"], Z["A"], Z["B"], Z["R"] = Z["nets"][:1], Z["A"][:, :1], Z["B"][:, :1], Z["R"][:, :1]   # (the synthetic nets were never read there)
    s = np.array([str(n).split("_")[0] for n in Z["name"]])[Z["box"]]; N = [str(x) for x in Z["nets"]]; ok = np.isfinite(np.stack([Z["A"][:, 0], *[v[:, 0] for v in Vs]])).all(0); print(ok.sum(), "of", len(ok), "pairs read by all")
    A = np.column_stack([Z["A"], *[v[:, 0] for v in Vs]]); B = np.column_stack([Z["B"], *[v[:, 1] for v in Vs]]); R = np.abs(np.column_stack([Z["R"], *[v[:, 2] for v in Vs]])); t = np.median(R[ok], 0); t = t / t[0]; raw = np.sign(A * B) * np.minimum(abs(A), abs(B)); A, B = A / t, B / t; W = (abs(A) > .5) & (abs(B) > .5) & (A * B > 0); rng = np.random.default_rng(1); se = np.isin(s, seen); sm = np.quantile(Z["seam"][ok], .8)
    for g, k in (("scrolls no source touches (this decides)", ok & ~se), ("on " + ", ".join(seen), ok & se), ("all", ok), ("the most solid fifth", ok & (Z["seam"] > sm))):
        if k.sum() < 30 : continue
        u = np.unique(s[k]); by = [np.flatnonzero(k & (s == x)) for x in u]; I = [np.concatenate([by[j] for j in rng.integers(0, len(u), len(u))]) for _ in range(1000)]; print(f"{g}: {k.sum()} pairs of {len(u)} scrolls")
        for i, n in enumerate(N + names): d = W[:, i].astype(float) - W[:, 0]; print(f"  {n:18s} wrong by both {100 * W[k, i].mean():5.1f} +- {100 * np.std([W[j, i].mean() for j in I]):.1f}; more than v3 {100 * d[k].mean():+5.1f} +- {100 * np.std([d[j].mean() for j in I]):.1f}; counts {t[i]:.2f} of v3's turns" + (f"; by its own count {100 * np.mean(raw[k, i] > .5):.1f}" if i >= len(N) else ""))
def against(D, base, new):   # is NEW better than BASE by two paired errors on the scrolls no source touches? And do v3's faults come in with what NEW learnt from v3? Ends with 0 for yes, 1 for no
    V = [np.load(f"{D}/{x}{VCT}.npy") for x in (base, new)]; s = np.array([str(n).split("_")[0] for n in Z["name"]])[Z["box"]]; w = np.load(f"{D}/v3{VCT}.npy") if VCT else np.stack([Z[c][:, 0] for c in "ABR"], 1); X = [w, *V]
    ok = np.isfinite(np.stack([x[:, 0] for x in X])).all(0); t = [np.median(abs(x[ok, 2])) for x in X]; ok &= ~np.isin(s, SEEN); A, B = (np.stack([x[:, i] * np.sign(x[:, 2]) / q for x, q in zip(X, t)], 1) * t[0] for i in (0, 1)); W = (abs(A) > .5) & (abs(B) > .5) & (A * B > 0)
    u = np.unique(s[ok]); by = [np.flatnonzero(ok & (s == x)) for x in u]; r = np.random.default_rng(1); d = W[:, 2].astype(float) - W[:, 1]; e = np.std([np.concatenate([d[by[j]] for j in r.integers(0, len(u), len(u))]).mean() for _ in range(2000)]); m = d[ok].mean(); go = m < -2 * e
    print(f"{new} against {base}{', vctomo' if VCT else ', old scans'}: {ok.sum()} pairs of {len(u)} scrolls no source touches; wrong {100 * W[ok, 1].mean():.1f} -> {100 * W[ok, 2].mean():.1f} %, pair by pair {100 * m:+.1f} +- {100 * e:.1f}: {'BETTER by two errors' if go else 'NOT better by two errors'}"); print("  by scroll:", *(f"{x[5:]} {100 * W[i, 1].mean():.0f}>{100 * W[i, 2].mean():.0f}" for x, i in zip(u, by)))
    for say, k in (("v3 wrong, before right", ok & W[:, 0] & ~W[:, 1]), ("v3 right, before right", ok & ~W[:, 0] & ~W[:, 1])): n = max(k.sum(), 1); print(f"  {say}: {k.sum()} pairs, now wrong {100 * W[k, 2].sum() / n:.1f} %" + (f", the same way as v3 {100 * (W[k, 2] & (A[k, 2] * A[k, 0] > 0)).sum() / n:.1f} %" if W[k, 0].any() else ""))
    return 0 if go else 1
if __name__ == "__main__":
    a = sys.argv[1:]; o = lambda k, d: a[a.index(k) + 1] if k in a else d
    if a[0] == "fetch": fetch(a[1])
    elif a[0] == "read": S = int(o("--side", 512)); n = o("--name", "net"); say([read(a[1], a[2], S, n)], [f"{n}-{S}"], D=a[1])
    elif a[0] == "v3": v3(*a[1:4], o("--name", "v3"))
    elif a[0] == "against": sys.exit(against(*a[1:4]))
    elif a[0] == "v3in": S, k = int(o("--side", 512)), int(o("--keep", 128)); say([wins(*a[1:4], S, k)], [f"v3in{k}-{S}"], D=a[1])
    elif a[0] == "test":   # the reading itself: a stand-in for the net answers a plane, whose slips are known; and v3's own columns must come out as v3
        import tempfile
        with tempfile.TemporaryDirectory() as D:
            f = D + "/net.py"; open(f, "w").write("""import sys, numpy as np
a = sys.argv; T, S, R = a[7], int(a[a.index('--side') + 1]), int(a[a.index('--tile') + 1]); h = R // 2
for k, l in enumerate(open(a[a.index('--at') + 1])):
    c = np.array(l.split(), int); g = [2 * np.arange(h) + .5 + c[q] - R // 2 for q in range(3)]; v = .011 * g[0][:, None, None] - .007 * g[1][:, None] + .005 * g[2]
    open(f'{T}/t{k:07d}.bin', 'wb').write(np.round(v * 2048).astype('<i2').tobytes() + bytes(h ** 3))
"""); os.environ["BIGNET"] = sys.executable + "|" + f; P = Z["P"].astype(float); w = P @ [.011, -.007, .005]; w = np.stack([w[:, 1] - w[:, 0], w[:, 3] - w[:, 2], w[:, 5] - w[:, 4]], 1)
            for S in (512, 1024): V = read(D, "none", S, "t"); k = np.isfinite(V[:, 0]); e = np.abs(V - w)[k]; print(S, k.mean().round(3), "of the pairs read; error, turns: middle", np.median(e).round(4), "largest", e.max().round(3)); assert np.quantile(e, .99) < .02 and k.mean() > .8
        say([np.stack([Z["A"][:, 0], Z["B"][:, 0], Z["R"][:, 0]], 1)], ["v3 again"])
    else: F = [x for x in a[1:] if x.endswith(".npy")]; say([np.load(f) for f in F], [os.path.basename(f)[:-4] for f in F], D=os.path.dirname(F[0]))
