"""stream.py DATA OUT --n 1024 [--um 2.4] [--workers 24] [--cap 40] [--hard .25] [--only NAME,..] [--count N] [--seed S] [--conns 12] [--fixed 1]: boxes for `bignet train OUT ..` drawn without end from the unwraps that tools/wind/prep.py has made ready in DATA.
A process draws a source by its share, a place on its surfaces by area (a share --hard of them where the sheets are bent or pressed, on purpose), refuses it if it touches forbidden ground (before anything is fetched), fetches only the pieces of the scan it needs,
has src/meshbox.c of synth make the labels, puts the box whole into OUT and forgets the rest. OUT holds at most --cap boxes: one that the net has used up (`done` in it) goes when another comes. While the line is down nothing comes and nothing goes, and the net goes on with
what is there. DATA/drawn.tsv: every place drawn, refused ones too, with why. --pack s3: the fine scans from the bucket's lossless copy instead of the volcomp one; the same seed gives the same places. At most ASH (24) connections to dl.ash2txt.org for all processes together. --fixed 1: every box is kept, and its place written to DATA/held.tsv, where no later draw goes (a small set to score on). Private: tools/wind/sources.py names prize scrolls."""
import contextlib, json, os, re, shutil, subprocess, sys, time, traceback
import multiprocessing as mp, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); SY = os.environ.get("SYNTH", os.path.join(H, "../../../synth")); sys.path[:0] = [H, H + "/../atlas", SY + "/tools"]
import surfs, ct; from sources import SRC, Full, line, allowed; sys.path.insert(0, H + "/.."); import forbid
from prep import axisf, T
EXE = ".exe" if os.name == "nt" else ""; MB = os.environ.get("MESHBOX", SY + "/out/meshbox" + EXE); VB = os.environ.get("VCBOX", H + "/../../out/vcbox" + EXE); SHM = os.environ.get("SHM", "/dev/shm/wind")
def opt(k, d): return type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
# ---- forbidden ground: docs/forbidden.md
def kept(f):   # boxes a run scores itself on (held.tsv): scroll -> [(scan id, lo, hi)] in level 0 voxels, um
    K = {}
    for l in open(f) if os.path.exists(f) else ():
        if l[0] == "#": continue
        f = l.split(); K.setdefault(f[0], []).append((f[1], float(f[2]), np.array(f[3:6], float), np.array(f[6:9], float)))
    return K
def joinmaps(M, E):   # the published transforms and those of shift.py, each both ways; two steps where there is no direct one
    q = lambda x: np.vstack([x, [0, 0, 0, 1]])
    for s, a in E.items():
        G = M.setdefault(s, {})
        for i, b in a.items():
            for j, m in b.items(): G.setdefault(i, {})[j] = m; G.setdefault(j, {}).setdefault(i, np.linalg.inv(q(m))[:3].tolist())
        for i in [i for i, b in a.items() for i in (i, *b)]:   # k -> i -> j, i or j being a scan that was measured
            for k in list(G):
                for j, m in list(G.get(i, {}).items()):
                    if i in G[k] and j not in G[k] and j != k: G[k][j] = (q(m) @ q(G[k][i]))[:3].tolist()
    return M
F, MAPS = forbid.load(), json.load(open(H + "/maps.json"))
def barred(S, v, lo, hi, maps, held={}, use="wind"):
    """why the box lo .. hi (level 0 voxels of the scan v) may not be used, or None: data/forbidden.tsv (tools/forbid.py), and 100 um round the boxes the run scores itself on"""
    s, scan = S["scroll"], v["scan"].split("-")[0]
    if y := F.ask(use, s, scan, lo, hi, 132 * 2 ** v["level"]): return y   # (whole pieces of 128 voxels are fetched)
    m = 100 / (v["um"] / 2 ** v["level"])
    for k, _, a, b in held.get(s, []):
        if k != scan:
            if scan not in maps.get(k, {}): return "a box the run scores itself on lies on another scan and no map to it is known"
            M = np.array(maps[k][scan]); c = np.array([[(a if i >> q & 1 else b)[q] for q in range(3)] for i in range(8)]); c = c @ M[:, :3].T + M[:, 3]; a, b = c.min(0), c.max(0)
        if (lo < b + m).all() and (hi > a - m).all(): return "a box the run scores itself on"
# ---- a source as it lies on the disk
class Src:
    def __init__(s, D, name):
        s.name = name; o = json.load(open(D + "/off.json")) if os.path.exists(D + "/off.json") else {}; s.S = SRC[name] | o.get(name, {}); s.M = json.load(open(f"{D}/{name}/meta.json")); s.d = f"{D}/{name}"; s.t = np.load(s.d + "/tiles.npy"); s.U = s.M["surfaces"]; s.P = [np.load(f"{s.d}/p{u['n']}.npy", mmap_mode="r") for u in s.U]; s.G = [np.load(f"{s.d}/g{u['n']}.npy", mmap_mode="r") for u in s.U]; s.W = [np.load(q, mmap_mode="r") if os.path.exists(q := f"{s.d}/w{u['n']}.npy") else None for u in s.U]
        s.ax = axisf(s.M["axis"]); s.r = s.S.get("turns"); n_ = s.t[:, 3] * (s.inside(s.turn()) if s.r else 1.); s.w = np.cumsum(n_); h = (s.t[:, 10] < s.M["bent"]) | (s.t[:, 11] < s.M["tight"]); s.wh = np.cumsum(n_ * h); s.maps = MAPS.get(s.S["scroll"], {})
        s.bad = np.load(s.d + "/bad.npy") if os.path.exists(s.d + "/bad.npy") else None   # places where checked data disagree: z y x radius
    def inside(s, q): return np.where((q >= s.r[0]) & (q < s.r[1]), 1., np.where(q < 1e8, s.S.get("beyond", 0.), 0.))   # turns inside the range that was checked count in full, others so much
    def turn(s):   # each tile's turn, at its middle; made once
        f = s.d + "/turns.npy"
        if os.path.exists(f): return np.load(f)
        q = np.full(len(s.t), np.nan); g = s.M["sense"]
        for i in np.unique(s.t[:, 0]).astype(int):
            w = np.flatnonzero(s.t[:, 0] == i); G = s.G[i]
            for j in w: y, x = s.t[j, 1:3].astype(int); v = G[y:y + T:8, x:x + T:8]; q[j] = g * np.nanmedian(v) + s.U[i]["c"] if np.isfinite(v).any() else np.nan
        np.save(f"{f}.{os.getpid()}.npy", q); os.replace(f"{f}.{os.getpid()}.npy", f); return q
    def place(s, r, hard): w = s.wh if hard and s.wh[-1] > 0 else s.w; return int(np.searchsorted(w, r.random() * w[-1], "right"))
    def box(s, r, hard, v, n, um):
        """a place: the box's first voxel in level 0 voxels of the scan, a multiple of the scan's pieces where it is read as it is"""
        i = s.place(r, hard); t = s.t[i]; P = s.P[int(t[0])][int(t[1]):int(t[1]) + T, int(t[2]):int(t[2]) + T].reshape(-1, 3); P = P[np.isfinite(P[:, 0])]; A = s.map(v); k = um / (v["um"] / 2 ** v["level"]) if v["um"] > 1.2 * um else 1.
        c = A[:, :3] @ P[r.integers(len(P))] + A[:, 3]; e = n * k; lo = c - e / 2 + (r.random(3) - .5) * .6 * e; g = 128 if k == 1 else 1; return np.round(lo / g) * g, k, A, i
    def map(s, v):   # the surfaces' voxels -> level 0 of the scan that is read
        if "via" in v: return np.array(s.maps[v["via"]][v["scan"].split("-")[0]])
        return np.eye(3, 4) / (v["um"] / 2 ** v["level"] / s.S["um0"])
    def surfaces(s, lo, k, A, n, m=60):
        """what lies in the box, in its voxels, with whole-numbered turns"""
        e = n * k; I = np.linalg.inv(A[:, :3]); c = np.array([[(lo - m * k, lo + e + m * k)[i >> q & 1][q] for q in range(3)] for i in range(8)]); c = (c - A[:, 3]) @ I.T; a, b = c.min(0), c.max(0); t = s.t; at = lambda P: (P @ A[:, :3].T + A[:, 3] - lo) / k; q = np.flatnonzero((t[:, 4:7] < b).all(1) & (t[:, 7:10] > a).all(1)); out = []; g = s.M["sense"]
        zs = np.linspace(a[0], b[0], 9); ln = at(np.column_stack([zs, s.ax(zs)])); ax = lambda z: np.stack([np.interp(z, ln[:, 0], ln[:, 1]), np.interp(z, ln[:, 0], ln[:, 2])], 1)   # the scroll's axis as it runs through the box
        for i in np.unique(t[q, 0]).astype(int):
            u = s.U[i]
            if u["group"]: continue   # its turns are not tied to the others'
            r = t[q[t[q, 0] == i], :4].astype(np.int64)
            for y in np.unique(r[:, 1]):
                x = np.sort(r[r[:, 1] == y, 2]); st = np.flatnonzero(np.r_[True, np.diff(x) > T]); en = np.r_[st[1:], len(x)]
                for p, w in zip(x[st], x[en - 1]):
                    c = slice(y, y + T + 1), slice(p, w + T + 1); P0 = np.asarray(s.P[i][c], "f8"); P = at(P0); F = np.asarray(s.G[i][c], "f8") * 2 * np.pi; W = np.full(P.shape[:2], s.S["trust"]) if s.W[i] is None else s.W[i][c] / 255 * s.S["trust"]; W = W if s.r is None else W * s.inside(g * np.nan_to_num(np.asarray(s.G[i][c], "f8"), nan=1e9) + u["c"]); K = surfs.whole(F, P, ax, n, g) + u["c"]
                    if s.bad is not None: [W.__setitem__(np.linalg.norm(P0 - z[:3], axis=-1) < z[3], 0) for z in s.bad if (z[:3] > a - z[3]).all() and (z[:3] < b + z[3]).all()]
                    out.append((np.concatenate([P, K[..., None], W[..., None]], -1).astype("<f4"), u["sg"]))
        # its axis must not lie in the box
        z = np.linspace(0, n, 9); A = ax(z); return out, bool(((A > -80) & (A < n + 80)).all(1).any())
def fetch(v, lo, k, n, d, conns):
    """the scan's pieces under the box -> d/ct.raw; how meshbox is to read it. Level 0 places in, the level's own voxels out"""
    line()
    q = 2 ** v["level"]; l = (lo + .5) / q - .5; ks = k / q; u = (ct.S3 + f"{SRC_OF[v['scan']]}/volumes/{v['scan']}" + ct.PACK if v["pack"] == "s3" else ct.ASH + f"{SRC_OF[v['scan']]}/volumes/{v['scan']}.zarr") + f"/{v['level']}"; p = v["piece"]
    if k == 1 and q == 1: a = lo.astype(int); e = np.array([n] * 3); fr = None
    else: a = np.floor(l - 3 * max(ks, 1)).astype(int); e = np.ceil(l + n * ks + 3 * max(ks, 1)).astype(int) - a; at = l + ks / 2 - .5 * ks - a; fr = e, at, ks
    if (a < 0).any(): return None, "outside the scan"
    K = np.stack(np.meshgrid(*[np.arange(x // p, (x + w - 1) // p + 1) for x, w in zip(a, e)], indexing="ij"), -1).reshape(-1, 3); g0 = ct.GOT[1]; al, got = ct.get(u, d + "/z", K, conns)
    if got < .3 * len(K): return None, "mostly outside the scan"
    subprocess.run([VB, d + "/z", *map(str, a), *map(str, e), d + "/ct.raw", "4"], check=True, stderr=subprocess.DEVNULL if 0 else None); shutil.rmtree(d + "/z"); line(ct.GOT[1] - g0); return fr, ct.GOT[1] - g0
SRC_OF = {v["scan"]: S["scroll"] for S in SRC.values() for v in S["scans"]}
def contra(say):   # the share of rays on which two surfaces really contradict each other: the same turn again, two turns at one's distance, or neither one more nor a fold. Not: a sheet too thick to be one, a turn left out at the distance for it
    q = re.search(r"the same turn again ([\d.]+), two turns at one's distance ([\d.]+), else ([\d.]+)", say); return sum(map(float, q.groups())) if q else 0.
def shares(names, half=()):   # a source's share of the places; one that passed the gate narrowly has half; no scroll over a third, as far as there are three of them
    sh = np.array([SRC[k]["share"] * (.5 if k in half else 1) for k in names], float); sh /= sh.sum(); sc = np.array([SRC[k].get("scroll", k) for k in names]); top = max(1 / 3, 1 / len(set(sc))) + 1e-9
    for _ in range(50):
        w = {s: sh[sc == s].sum() for s in set(sc)}; o = np.array([w[s] > top for s in sc])
        if not o.any(): break
        sh = np.where(o, sh * np.array([top / w[s] for s in sc]), sh); f = ~np.array([w[s] >= top - 1e-6 for s in sc]); sh[f] *= (1 - sh[~f].sum()) / sh[f].sum()
    return sh
def worker(w, D, out, names, a, lock, stop, ASH):
    r = np.random.default_rng([a.seed, w, int(time.time()) if not a.fixed else 0]); joinmaps(MAPS, json.load(open(D + "/maps.json")) if os.path.exists(D + "/maps.json") else {}); L = {k: Src(D, k) for k in names}; held = kept(D + "/held.tsv"); sh = shares(names, json.load(open(D + "/gate.json")).get("half", []) if os.path.exists(D + "/gate.json") else []); os.nice(5) if hasattr(os, "nice") else None; k_ = 0
    while not stop.value:
        k_ += 1; d = f"{SHM}/{w}"; t0 = time.time(); name = names[r.choice(len(names), p=sh)]; s = L[name]; V = s.S["scans"]; v = dict(V[r.choice(len(V), p=np.array([x["w"] for x in V]) / sum(x["w"] for x in V))]); v["pack"] = a.pack if a.pack and v["level"] == 0 and v["um"] < 3 else v["pack"]; v["piece"] = 64 if v["pack"] == "s3" else 128; hard = r.random() < a.hard; why = None; sz = tf = tm = 0; say = ""
        try:
            lo, k, A, tile = s.box(r, hard, v, a.n, a.um); hi = lo + a.n * k; why = barred(s.S, v, lo, hi, s.maps, {} if a.fixed else held)
            if not why and a.part and s.r and (s.inside(s.turn()[tile]) < 1) != (a.part == "outer"): why = "the other part"
            if not why:
                S, on = s.surfaces(lo, k, A, a.n); why = "on the axis" if on else None if len(S) else "no surfaces"
            if not why:
                shutil.rmtree(d, ignore_errors=True); os.makedirs(d); surfs.write(d + "/s", S); 
                with ASH if v["pack"] == "ash" else contextlib.nullcontext(): fr, sz = fetch(v, lo, k, a.n, d, a.conns if v["pack"] == "s3" else 8)
                tf = time.time() - t0
                if isinstance(sz, str): why, sz = sz, 0
            if not why:
                um = a.um if k != 1 or v["level"] else v["um"]; nm = f"{w:02d}-{k_:05d}-{name}"; x = [MB, d + "/s", d + "/ct.raw", d + "/box", "--n", str(a.n), "--um", str(um), "--off", str(s.S.get("off", 0)), "--thick", str(s.S.get("thick", 40)), "--clear", str(a.clear), "--text", f"real {s.S['scroll']}/{v['scan']} {v['pack']} level {v['level']}\nat {lo[0]:.1f} {lo[1]:.1f} {lo[2]:.1f}\nstep {k:.5f}\nplace {name}{' hard' if hard else ''}{' outer' if s.r and s.inside(s.turn()[tile]) < 1 else ''}\nseed 0"]
                if a.measure: x += ["--measure", "1"]
                if fr: x += ["--from", ",".join(map(str, [*fr[0], *fr[1], fr[2]]))]
                q = subprocess.run(x, capture_output=True, text=True); say = q.stdout.replace(d + "/box ", "").strip().replace("\n", " | ") + q.stderr[-300:].strip(); g = re.search(r"known ([\d.]+) of the papyrus, turns ([\d.]+)", say)
                if q.returncode or not g: why = "no labels"
                elif float(g[1]) < a.known or float(g[2]) < 1.5: why = f"too little known ({g[1]}, {g[2]} turns)"
                elif (z := contra(say)) > a.contra: why = f"surfaces contradict each other ({z:.3f})"
            tm = time.time() - t0
            while not why and not stop.value:   # room for it: one that is used up goes, else wait
                with lock:
                    B = [b for b in os.listdir(out) if b[0] != "."]; old = sorted((os.path.getmtime(f"{out}/{b}/done"), b) for b in B if os.path.exists(f"{out}/{b}/done"))
                    if len(B) >= a.cap and old and not a.fixed: os.rename(f"{out}/{old[0][1]}", f"{out}/.{old[0][1]}"); shutil.rmtree(f"{out}/.{old[0][1]}"); B.pop()
                    if len(B) < a.cap or a.fixed: shutil.move(d + "/box", f"{out}/.t{nm}"); os.rename(f"{out}/.t{nm}", f"{out}/{nm}"); a.fixed and open(D + "/held.tsv", "a").write(" ".join(map(str, [s.S["scroll"], v["scan"].split("-")[0], v["um"] / 2 ** v["level"], *lo, *hi])) + "\n"); break
                time.sleep(1)
        except Full as e: why = str(e); print(why, flush=True); stop.value = 1
        except (Exception, SystemExit) as e: why = "failed: " + repr(e)[:200]; traceback.print_exc() if a.count else time.sleep(5)
        with lock:
            open(D + "/drawn.tsv", "a").write("\t".join(map(str, [int(time.time()), w, k_, name, v["scan"], v["pack"], v["level"], *(np.round(lo, 1) if "lo" in locals() else ()), round(float(a.n * k), 1), "hard" if hard else "chance", why or "used", sz, round(tf, 1), round(tm, 1), say])) + "\n")
        if a.count and why is None:
            with lock: c = json.load(open(SHM + "/count")) if os.path.exists(SHM + "/count") else 0; json.dump(c + 1, open(SHM + "/count", "w")); stop.value = stop.value or c + 1 >= a.count
def main():
    class a: n = opt("--n", 1024); um = opt("--um", 2.4); hard = opt("--hard", .25); cap = opt("--cap", 40); count = opt("--count", 0); seed = opt("--seed", 1); conns = opt("--conns", 12); fixed = opt("--fixed", 0); pack = opt("--pack", ""); known = opt("--known", .15); contra = opt("--contra", .15); clear = opt("--clear", .2); part = opt("--part", ""); measure = opt("--measure", 0)   # --part outer | inner: only turns outside or inside the range that was checked (for boxes to score on)
    D, out = sys.argv[1:3]; names = [x for x in (opt("--only", "") or ",".join(SRC)).split(",") if os.path.exists(f"{D}/{x}/tiles.npy")]; allowed(names if opt("--only", "") else []); names = [x for x in names if not SRC[x].get("retired")]; os.makedirs(out, exist_ok=True); os.makedirs(SHM, exist_ok=True); [os.remove(SHM + "/count") for _ in (1,) if os.path.exists(SHM + "/count")]; print("sources", names, flush=True)
    lock, stop, ASH = mp.Lock(), mp.Value("b", 0), mp.BoundedSemaphore(max(1, int(os.environ.get("ASH", 24)) // 8)); P = [mp.Process(target=worker, args=(w, D, out, names, Args(**{k: v for k, v in vars(a).items() if k[0] != "_"}), lock, stop, ASH)) for w in range(1 if os.name == "nt" else opt("--workers", 24))]; [p.start() for p in P]; [p.join() for p in P]
class Args:
    def __init__(s, **k): s.__dict__.update(k)
if __name__ == "__main__": main()
