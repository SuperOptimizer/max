"""asktwice.py prep OUT BOXES LEVELS | v3 OUT WSM CKPT | net OUT CKPT NAME [--side 512] | say OUT NAME .. [--seen SCROLL,..]        does the winding net say the same twice, beside WSM v3 on the same pairs? No label is needed, so it speaks of pressed ground, where no fibre can be traced
Idea, boxes and figure are synth's tools/twice.py: 92 boxes of real scans at chance places (ranks 10 to 12 of its data/painter.tsv, `realbox.py painter 10-12 BOXES --best`; no painter trains on them). A place is read twice, the second window 48 voxels further on along every axis; two places 60 to 100 voxels apart differ if the two readings' steps in turns between them differ by over half a turn.
v3 reads cubes of 192 voxels; a window of ours (512^3 at 2.4 um) holds some 130, so both are asked in the two corners of the common 144^3 that a pair of our windows shares (some 85 voxels a side), about the same pairs of places. LEVELS: STYLE AIR PAPYRUS, the greys of each scan.
By kind of ground (papyrus over 8 voxels): solid over .95, rich .80 to .95, loose. `turns`: how large the steps are against v3's, the middle of both; a net that says little agrees with itself, so far under 1 its row is worth nothing. A disagreement is a sign of error, not a count: on drawn boxes the second reading caught 45 to 70 % of the wrong steps and doubted 4 to 24 % of the right ones.
It decides nothing alone. PHerc1451 and what else forbidden.tsv keeps from every net (`run`), or whole from this one, is left out. Errors: scrolls drawn anew"""
import glob, json, os, subprocess, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); SY = os.environ.get("SYNTH", H + "/../../../synth"); sys.path[:0] = [H + "/..", SY + "/tools"]
import forbid, twice as two 
OFF, N, S3 = 48, 384, 192; O = (N - S3 - OFF) // 4 * 2; X = ".exe" if os.name == "nt" else ""
def boxes(D): return json.load(open(D + "/boxes.json"))
def side(um, S): return int(S * 2.4 / um + 1e-6) // 2 * 2
def corners(R): q = R - OFF; return [O + OFF, O + S3 - q], q   # first voxels of the two regions, the same on each axis; their side
def prep(D, src, lev):
    F = forbid.load(); L = {l.split()[0]: tuple(map(float, l.split()[1:3])) for l in open(lev) if len(l.split()) > 2 and l[0] != "#"}; B = []; os.makedirs(D, exist_ok=True); out = []
    for d in sorted(glob.glob(src + "/*/box.txt")):
        d = os.path.dirname(d); T = {l.split()[0]: l.split()[1:] for l in open(d + "/box.txt") if l.strip()}; s, v = T["real"][0].split("/"); nm = os.path.basename(d); g = L.get(nm.rsplit("_r", 1)[0])
        why = "no greys" if not g else "not 384 a side" if T["n"] != ["384"] * 3 else F.scroll("run", s) or F.scroll("wind", s)
        if why: out.append((nm, why)); continue
        B.append(dict(name=nm, scroll=s, dir=os.path.abspath(d), um=float(T["um"][0]), air=g[0], pap=g[1]))
    B.sort(key=lambda b: (b["um"], b["name"])); json.dump(B, open(D + "/boxes.json", "w"), indent=0); print(len(B), "boxes of", len({b["scroll"] for b in B}), "scrolls; left out", out)
def v3(D, wsm, ck):
    B = boxes(D)
    for k in (0, 1):
        o = O + k * OFF
        with open(f"{D}/stack.u8", "wb") as f: [two.cut(b["dir"], "ct.u8", "u1", [N] * 3, [o] * 3, S3).tofile(f) for b in B]
        subprocess.run([wsm, "tiles", ck, D + "/stack.u8", str(S3 * len(B)), str(S3), str(S3), f"{D}/v3-{k}", "--side", str(S3), "--overlap", "0", "--minfg", "0", "--pack", "0"], check=True, stdout=subprocess.DEVNULL)
    os.remove(D + "/stack.u8")
def net(D, ck, name, S):
    B = boxes(D)
    for um in sorted({b["um"] for b in B}):
        I = [i for i, b in enumerate(B) if b["um"] == um]; R = side(um, S); at = []; T = f"{D}/{name}-t"; os.makedirs(T, exist_ok=True)
        with open(D + "/stack.u8", "wb") as f: [np.fromfile(B[i]["dir"] + "/ct.u8", "u1").tofile(f) for i in I]
        for j in range(len(I)):
            for s in corners(R)[0]: at += [(s - OFF + R // 2 + j * N, *[s - OFF + R // 2] * 2), (s + R // 2 + j * N, *[s + R // 2] * 2)]
        np.savetxt(T + "/at", np.array(at), "%d", newline="\n"); q = subprocess.run([*(os.environ.get("BIGNET") or SY + "/out/bignet" + X).split("|"), "tiles", ck, D + "/stack.u8", str(N * len(I)), str(N), str(N), T, "--side", str(S), "--um", f"{um:.4f}", "--at", T + "/at", "--tile", str(R), "--minfg", "0"], capture_output=True, text=True)
        if q.returncode: raise SystemExit(q.stdout[-500:] + q.stderr[-800:])
        for j, i in enumerate(I):
            h = R // 2; np.save(f"{D}/{name}-{i:03d}.npy", np.stack([np.fromfile(f"{T}/t{4 * j + k:07d}.bin", "u1")[:2 * h ** 3].view("<i2").reshape(h, h, h) for k in range(4)])); [os.remove(f"{T}/t{4 * j + k:07d}.bin") for k in range(4)]
        print(f"{name}: {um} um, {len(I)} boxes, windows of {R}", flush=True)
    os.remove(D + "/stack.u8"); json.dump(dict(side=S), open(f"{D}/{name}.json", "w"))
def one(a):   # a box -> net or v3 -> kind of ground -> pairs, differ, sum of its steps' sizes, of v3's
    from scipy.ndimage import gaussian_filter as G
    D, i, b, names, S = a; R = side(b["um"], S); st, q = corners(R); h, c = q // 2, OFF // 2; out = np.zeros((len(names) + 1, 3, 4)); m3 = S3 // 2; V = [two.turns(f"{D}/v3-{k}/t{i:07d}.bin") for k in (0, 1)]; W = {n: np.load(f"{D}/{n}-{i:03d}.npy") / np.float32(2048) for n in names}
    u = two.cut(b["dir"], "ct.u8", "u1", [N] * 3, [O + OFF] * 3, S3 - OFF).astype("f4"); f = np.clip((u - b["air"]) / (b["pap"] - b["air"]) * 2 - .5, 0, 1); full = G(f, 8.)[::2, ::2, ::2]; m = (S3 - OFF) // 2; pap = f.reshape(m, 2, m, 2, m, 2).mean((1, 3, 5)) > .5
    for r, s in enumerate(st):
        z = (s - O - OFF) // 2; k = (slice(z, z + h),) * 3; fu, pa = full[k], pap[k]
        if pa.sum() < 2000: continue
        A = [(V[0][(slice(z + c, z + c + h),) * 3], V[1][(slice(z, z + h),) * 3])] + [(W[n][2 * r][c:, c:, c:], W[n][2 * r + 1][:h, :h, :h]) for n in names]; g = [two.onto(x, y, pa)[0] for x, y in A]; rng = np.random.default_rng([i, r])
        for j, t in enumerate((fu > .95, (fu > .8) & (fu <= .95), fu <= .8)):
            P = np.argwhere(t & pa)
            if len(P) < 1000: continue
            p, w = P[rng.integers(0, len(P), 6000)], P[rng.integers(0, len(P), 6000)]; e = 2 * np.sqrt(((p - w) ** 2).sum(1)); e = (e > 60) & (e < 100); p, w = tuple(p[e].T), tuple(w[e].T); d = [((x[p] - x[w]), q_ * (y[p] - y[w])) for (x, y), q_ in zip(A, g)]
            for l, (x, y) in enumerate(d): out[l, j] += [e.sum(), (np.abs(x - y) > .5).sum(), np.abs(x).sum(), np.abs(d[0][0]).sum()]
    return out
def say(D, names, seen):
    from multiprocessing import Pool
    B = boxes(D); S = {json.load(open(f"{D}/{n}.json"))["side"] for n in names}; assert len(S) == 1, "nets read in windows of different sizes: other places"; rng = np.random.default_rng(1)
    with Pool(int(os.environ.get("NP", 8))) as p: Y = np.array(p.map(one, [(D, i, b, names, *S) for i, b in enumerate(B)]))
    sc = np.array([b["scroll"] for b in B]); J = forbid.load(); np.savez(f"{D}/say-{'-'.join(names)}.npz", Y=Y, scroll=sc, names=names)
    for who, ok in (("scrolls no source touches", ~np.isin(sc, seen)), ("of these the judge's", ~np.isin(sc, seen) & np.array([J.scroll("v3", s) == "a scroll of the winding net's judge" for s in sc])), ("scrolls it has seen", np.isin(sc, seen))):
        u = np.unique(sc[ok])
        if not len(u): continue
        C = np.stack([Y[ok & (sc == s)].sum(0) for s in u]); b = C[rng.integers(0, len(u), (4000, len(u)))].sum(1); T = C.sum(0); print(f"{who}: {ok.sum()} boxes, {len(u)} scrolls")
        for l, n in enumerate(["v3", *names]):
            o = []
            for j, k in enumerate(("solid", "rich", "loose")):
                f = lambda Z, l: Z[..., l, j, 1] / np.maximum(Z[..., l, j, 0], 1); o.append(f"{k} {100 * f(T, l):4.1f} +- {100 * f(b, l).std():.1f}" + (f" (less v3 {100 * (f(T, l) - f(T, 0)):+.1f} +- {100 * (f(b, l) - f(b, 0)).std():.1f}, turns {T[l, j, 2] / max(T[l, j, 3], 1):.2f})" if l else ""))
            print(f"  {n:8s} differs from itself, % of steps: " + "; ".join(o), flush=True)
if __name__ == "__main__":
    a = sys.argv[1:]; opt = lambda k, d: a[a.index(k) + 1] if k in a else d; pos = [x for i, x in enumerate(a) if not x.startswith("--") and not (i and a[i - 1].startswith("--"))]
    if pos[:1] == ["prep"] and len(pos) == 4: prep(*pos[1:])
    elif pos[:1] == ["v3"] and len(pos) == 4: v3(*pos[1:])
    elif pos[:1] == ["net"] and len(pos) == 4: net(*pos[1:], int(opt("--side", 512)))
    elif pos[:1] == ["say"] and len(pos) > 2: say(pos[1], pos[2:], opt("--seen", "").split(","))
    else: sys.exit(__doc__)
