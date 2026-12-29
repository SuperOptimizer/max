"""fibbox.py pick OUT.json N SHARD.parquet .. | check OUT.json | ct OUT.json DIR [--threads 6] | cut OUT.json DIR | pack OUT.json DIR LIST: boxes of 192^3 round ATLAS-30K's traces for `fibre train` (docs/fibre.md, section 10)
pick  N patches in all, at most --most (200) a scroll, one of a group of joined patches; not of the scrolls that judge something or are kept as a judge, nor where data/forbidden.tsv or data/heldout-ink.tsv bar the winding or the ink nets, nor within 2.5 mm of a label set's hold-out. One in --val (20) is kept to judge on
check OUT.json: every box against both files once more, read here and not by forbid.py; exit 1 if one lies wrong
ct    the scans' pieces; one fetch at a time on a machine
cut   DIR/NNNNN.ct.u8: 224^3, 16 voxels round the box (VCBOX), and DIR/run.txt for `fibre many CKPT DIR/run.txt 192 192 192` -> NNNNN.t.u8, the net's own answer on the clean ground
pack  DIR/NNNNN.fib: CT, V, H, crossing and how near a voxel lies to the patch's sheet (1 within 4 voxels, 0 from 6: a third of a spacing); the raw files go. LIST: for the trainer"""
import json, os, subprocess, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); T = H + "/../.."; sys.path[:0] = [T, T + "/atlas", T + "/wind"]; N, M = 192, 16
OUT = "PHerc0332 PHerc1451 PHerc0306B PHerc0343 PHerc0500P2 PHercParis3 PHerc0826 PHerc0358 PHerc0211 PHerc1218 PHerc1447 PHerc0191".split()   # the first five judge; Paris 3 is paused; the last six are kept as a judge of unrolls
VCT = [tuple(x.split()) for x in """PHerc0125 20261223220532 9.362um-1.2m-113keV-vctomo-pag1000-masked
PHerc0139 20261223220525 9.362um-1.2m-113keV-vctomo-pag1000-masked
PHerc0175B 20261223152650 8.640um-1.2m-116keV-vctomo-pag1000-masked
PHerc0257 20261223202814 9.362um-1.2m-113keV-vctomo-pag1000-masked
PHerc0268 20261223214137 8.640um-1.2m-116keV-vctomo-pag1000-masked
PHerc0483A 20261223153213 8.640um-1.2m-116keV-vctomo-pag1000-masked
PHerc0490A 20261223153121 8.640um-1.2m-116keV-vctomo-pag1000-masked
PHerc0490B 20261223160523 8.640um-1.2m-116keV-vctomo-pag1000-masked
PHerc0813 20261223203449 9.362um-1.2m-113keV-vctomo-pag1000-masked
PHerc0814 20261223201937 9.362um-1.2m-113keV-vctomo-pag1000-masked
PHerc1203 20261223201356 9.362um-1.2m-113keV-vctomo-pag1000-masked""".splitlines()]   # scrolls that judge nothing and have a vctomo reconstruction with a map to it: --vct (.5) of their boxes lie there, for the gaps the net is judged on are read there
HOLD = {"PHerc0139": ["pherc0139-w"], "PHerc0172": ["pherc0172-s17", "pherc0172-s45"]}   # hold-outs of single label sets, in the frame of the scan the patches lie in (as tools/atlas/windows.py); those of the ink nets' evaluation stand in data/heldout-ink.tsv, which forbid.both() asks
FRAME = {"PHerc0139": ("20250728140407", 0), "PHerc0172": ("20241024131839", 0)}
a = sys.argv; o = lambda k, d: type(d)(a[a.index(k) + 1]) if k in a else d
def pick(out, n, F):
    import atlas, forbid, pyarrow.parquet as pq
    from scipy.spatial import cKDTree
    hold = {s: np.array([[float(v) for v in l.split()[:6]] for f in F for l in open(f"{T}/../data/holdout-{f}.tsv") if l.strip() and l[0] != "#"]).reshape(-1, 6) for s, F in HOLD.items()}   # (only here: the lists stay at home)
    MAPS = forbid.joined(); B = forbid.both(); r = np.random.default_rng(30); by = {}; why = {}; J = []; val = o("--val", 20); most = o("--most", 200)
    for f in F:
        t = pq.read_table(f, columns=["scroll", "group_uuid"]).to_pydict()
        for i, (s, g) in enumerate(zip(t["scroll"], t["group_uuid"])):
            if s not in OUT: by.setdefault(s, {}).setdefault(g or (f, i), []).append((f, i))
    S = {s: [v[int(r.integers(len(v)))] for v in (by[s][k] for k in sorted(by[s], key=str))] for s in sorted(by)}; S = {s: [v[i] for i in r.permutation(len(v))] for s, v in S.items()}; take = {}; q = most
    while sum(min(len(v), q) for v in S.values()) > n and q > 1: q -= 1
    for s, v in S.items():
        for f, i in v[:q]: take.setdefault(f, set()).add(i)
    for f in take:
        for p in atlas.read(f, take[f]):
            L = [x for sc, x in atlas.trace3(p) if sc >= .7 and len(x) > 12]
            if not L: why["no trace of score .7"] = why.get("no trace of score .7", 0) + 1; continue
            x = L[int(r.integers(len(L)))]; c = np.round(x[int(r.integers(len(x) // 4, 3 * len(x) // 4 + 1))]).astype(int); lo = c - N // 2; lv = int(p["scan"].rsplit("/", 1)[1]); s = p["scroll"].replace("1756p", "1756P"); scan = p["scan"].split("/volumes/")[1].split("-")[0]
            y = (lo < 0).any() and "at the scan's edge" or next((w for u in ("fibre", "ink") for w in [B.ask(u, s, scan, (lo - M) * 2 ** lv, (lo + N + M) * 2 ** lv, 3000 / p["um"] * 2 ** lv)] if w), None)
            if not y and s in hold:
                assert (scan, lv) == FRAME[s], (s, scan, lv); h_ = hold[s]; e_ = 2500 / p["um"] + M
                if ((lo - e_ < h_[:, 3:]) & (lo + N + e_ > h_[:, :3])).all(1).any(): y = "an ink net's hold-out or 2.5 mm round it"
            if y: why[y] = why.get(y, 0) + 1; continue
            P = np.concatenate(L); g = np.isfinite(p["X"][..., 0]); X = p["X"][g]; nn = p["N"][g][cKDTree(X).query(c)[1]].astype(float); nn /= np.linalg.norm(nn); d = np.diff(x, axis=0); d = d[max(abs(np.linalg.norm(x[:-1] - c, axis=1)).argmin() - 4, 0):][:9].mean(0); d -= nn * (d @ nn); d /= np.linalg.norm(d)
            P = np.concatenate(L) - 0.; to = None; new = next((k for k in VCT if k[0] == s and scan in MAPS.get(s, {}) and k[1] in MAPS[s][scan]), None)
            if new and r.random() < o("--vct", .5):   # the same place in the newer reconstruction, by the published map (level 0 to level 0)
                A = np.array(MAPS[s][scan][new[1]]); f_ = 2 ** lv; mv = lambda x: (np.asarray(x, float) * f_ + (f_ - 1) / 2) @ A[:, :3].T + A[:, 3]; c1 = np.round(mv(c)).astype(int); lo1 = c1 - N // 2; g_ = abs(np.linalg.det(A[:, :3])) ** (1 / 3) * f_
                y = (lo1 < 0).any() and "at the scan's edge" or next((w for u in ("fibre", "ink") for w in [B.ask(u, s, new[1], lo1 - M, lo1 + N + M, 3000 / p["um"] * f_)] if w), None)
                if not y and abs(g_ - 1) < .1: to = [f"{s}/volumes/{new[1]}-{new[2]}.zarr/0", A.tolist(), f_]; P = mv(P); lo = lo1; nn = nn @ np.linalg.inv(A[:, :3]); nn /= np.linalg.norm(nn); d = A[:, :3] @ d; d -= nn * (d @ nn); d /= np.linalg.norm(d)
                elif y: why["new scan: " + y] = why.get("new scan: " + y, 0) + 1
            J.append(dict(scroll=p["scroll"], scan=p["scan"], to=to, um=p["um"], at=lo.tolist(), n=nn.tolist(), along=d.tolist(), points=[x for x in (P - lo).round(1).tolist() if 24 < min(x) and max(x) < N - 24], patch=[os.path.basename(f), int(p["row"])], id=p["id"], val=False))   # (the sheet itself is read again in pack)
    for i in r.permutation(len(J))[:len(J) // val]: J[i]["val"] = True
    json.dump(J, open(out, "w")); print(len(J), "boxes of", len({j["scroll"] for j in J}), "scrolls,", sum(j["val"] for j in J), "to judge on; at most", q, "a scroll; left out:", why); print({s: f'{sum(j["scroll"] == s for j in J)}, {sum(j["scroll"] == s and bool(j["to"]) for j in J)} vctomo' for s in sorted({j["scroll"] for j in J})})
def check(J):
    R = [l.rstrip("\n").split("\t") for f in ("forbidden", "heldout-ink") for l in open(f"{T}/../data/{f}.tsv", encoding="utf8") if l[0] != "#" and not l.startswith("not_for")]; seen = {r[2] for r in R if r[0] == "-"}; bad = []; n = 0; least = 9e9
    for i, j in enumerate(J):
        v = (j["to"][0] if j["to"] else j["scan"]).split("/volumes/")[1]; scan = v.split("-")[0]; q = 1 if j["to"] else 2 ** int(v.rsplit("/", 1)[1]); a_, b_ = np.array(j["at"], float) * q, (np.array(j["at"], float) + N) * q; s = j["scroll"].replace("1756p", "1756P")
        if scan not in seen: bad.append((i, "a scan nobody has looked at")); continue
        for u, sc, sn, um, *c, rd, why in R:
            if sc != s or not {"ink", "fibre"} & set(u.split(",")): continue
            if sn == "*": bad.append((i, why)); continue
            if sn != scan: continue
            lo = np.array([-9e9 if x == "-" else float(x) for x in c[:3]]); hi = np.array([9e9 if x == "-" else float(x) for x in c[3:]]); d = np.maximum(np.maximum(lo - b_, a_ - hi), 0).max() * float(um) / 1000; n += 1; least = min(least, d - float(rd) / 1000)
            if d < float(rd) / 1000 or d == 0: bad.append((i, why))
    print(len(J), "boxes,", n, "places on their scans asked; wrong:", len({i for i, _ in bad}), "; the nearest is", round(least, 2), "mm clear of what it must keep", *list(dict.fromkeys(bad))[:12]); return bool(bad)
def where(j): return "z-" + j["scroll"] + "-" + (j["to"][0] if j.get("to") else j["scan"]).split("/volumes/")[1].split("-")[0]
def url(j):
    import ct
    if j.get("to"): return ct.ASH + j["to"][0]
    return ct.ASH + j["scan"].split("amazonaws.com/")[1] if j["scroll"] != "PHerc1756p" else ct.url(j["scan"])
def pieces(J, D):
    import ct, socket, time
    s = socket.socket()
    while True:
        try: s.bind(("127.0.0.1", 47653)); break
        except OSError: print("another fetch is running, this one waits", flush=True); time.sleep(20)
    for w in sorted({where(j) for j in J}):
        Q = [j for j in J if where(j) == w]; u = url(Q[0]); os.makedirs(f"{D}/{w}", exist_ok=True); n = ct.meta(u, f"{D}/{w}")[1]; K = [np.stack(np.meshgrid(*[np.arange(max(x - M, 0) // n, (x + N + M - 1) // n + 1) for x in j["at"]], indexing="ij"), -1).reshape(-1, 3) for j in Q]; print(w, len(Q), "boxes", ct.get(u, f"{D}/{w}", np.concatenate(K), o("--threads", 6)), flush=True)
def cut(J, D):
    V = os.environ.get("VCBOX", T + "/../out/vcbox"); L = []
    for i, j in enumerate(J):
        f = f"{D}/{i:05d}"; L.append(f"{f}.ct.u8 {f}.t.u8\n")
        if not os.path.exists(f + ".fib"): subprocess.run([V, f"{D}/{where(j)}", *[str(x - M) for x in j["at"]], *[str(N + 2 * M)] * 3, f + ".ct.u8", "8"], check=True, stdout=subprocess.DEVNULL)
    open(D + "/run.txt", "w").writelines(l for i, l in enumerate(L) if not os.path.exists(f"{D}/{i:05d}.fib"))
def pack(J, D, lst):
    import atlas, zstandard
    from scipy.ndimage import distance_transform_edt, zoom
    F = o("--shards", D); by = {}; L = []
    for i, j in enumerate(J): by.setdefault(j["patch"][0], {})[j["patch"][1]] = i
    for f, R in by.items():
        for p in atlas.read(f"{F}/{f}", set(R)):
            i = R[p["row"]]; j = J[i]; b = f"{D}/{i:05d}"; L.append(("val " if j["val"] else "") + b + ".fib\n")
            if os.path.exists(b + ".fib"): continue
            X = p["X"].astype("f8")
            if j.get("to"): A, q = np.array(j["to"][1]), j["to"][2]; X = (X * q + (q - 1) / 2) @ A[:, :3].T + A[:, 3]
            X -= np.array(j["at"]); m = np.zeros((N,) * 3, bool); g = np.isfinite(X[..., 0]); st = np.nanmax(np.linalg.norm(np.diff(X, axis=1), axis=2)); k = max(int(np.ceil(st * 1.5)), 1)   # the patch's grid drawn close enough that no voxel is missed
            for a_ in range(k):
                for b_ in range(k):
                    u, v = a_ / k, b_ / k; q = (1 - u) * ((1 - v) * X[:-1, :-1] + v * X[:-1, 1:]) + u * ((1 - v) * X[1:, :-1] + v * X[1:, 1:]); q = np.rint(q[np.isfinite(q[..., 0])]).astype(int); q = q[((q >= 0) & (q < N)).all(1)]; m[tuple(q.T)] = True
            if not m.any(): L.pop(); print("no sheet in the box of", j["id"]); continue
            w = (np.clip((6 - distance_transform_edt(~m)) / 2, 0, 1) * 255).astype("u1"); c = np.fromfile(b + ".ct.u8", "u1").reshape((N + 2 * M,) * 3)[M:-M, M:-M, M:-M]; t = np.fromfile(b + ".t.u8", "u1").reshape(7, N, N, N)[:3]; P = np.array(j["points"], "f4"); z = zstandard.ZstdCompressor(level=3).compress(c.tobytes() + t.tobytes() + w.tobytes())
            if not len(P): L.pop(); print("NO TRACE in the box of", j["id"], flush=True); continue
            with open(b + ".tmp", "wb") as h: h.write(b"fibbox1\0" + np.array([N, len(P)], "<i4").tobytes() + np.array([j["um"], *j["n"], *j["along"]], "<f4").tobytes() + P.tobytes() + np.array([len(z)], "<i8").tobytes() + z)
            os.replace(b + ".tmp", b + ".fib"); os.remove(b + ".ct.u8"); os.remove(b + ".t.u8"); s = np.rint(P).astype(int).clip(0, N - 1); print(f"{i} {j['scroll']}{' vctomo' if j['to'] else ''}: CT {c.mean():.0f}, the net's H along the traces {t[1][tuple(s.T)].mean() / 255:.2f}, over .5 at {(t[1][tuple(s.T)] > 127).mean():.2f}; near the sheet {(w > 0).mean():.3f}", flush=True)
    open(lst, "w").writelines(L); print(len(L), "boxes in", lst)
if __name__ == "__main__":
    if a[1] == "pick": pick(a[2], int(a[3]), [f for f in a[4:] if f.endswith(".parquet")])
    elif a[1] == "check": sys.exit(check(json.load(open(a[2]))))
    else: J = json.load(open(a[2])); {"ct": pieces, "cut": cut}[a[1]](J, a[3]) if a[1] != "pack" else pack(J, a[3], a[4])
