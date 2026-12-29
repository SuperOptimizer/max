"""bench.py: small flat nets, the readers and their mean on the same pixels of hand-drawn ink (docs/flat-ink.md). FLATBENCH: a folder with units.json and UNIT-va.json (cells of docs/ink-gen.md's slab bench; and 0306b, 0343, 1451: pick).
  pick UNIT LABELS.zarr SCAN UM N         (where the labels lie) up to N cells of 128^3 with ink and blank, by lot, into UNIT-va.json and units.json; the label chunks round them into $FLATBENCH/lab/set/
  need ROOT UNIT..                         the label files that lie not below ROOT/lab/set, one a line (tools/rent/tars.py get)
  cut ROOT OUT UNIT..                      the slabs, by tools/gen/slabs.py's cell() with nothing changed: the labels first, then only the scan's chunks its slabs touch are fetched, then the cut; OUT/UNIT.{vc,mz,idx} for src/flat2d.c (hand = the labels), UNIT.u8 (n x 17 x 256 x 256, papyrus at the higher layers: the readers' very layers), UNIT.lab, UNIT.cells
  readers OUT NET UNIT..                   NET v3, v4 or st through INKSDK with the weights in WEIGHTS: OUT/UNIT.NET.map, u8 n x 256 x 256, 1 + 254 p
  score OUT ARMS.. [--units A,B]           ARMS: v3, v4, st, mean, or a folder of `flat2d read` (UNIT.map, heads averaged). The middle 128 x 128 of every slab, ink against the written face's blank, a unit's pixels pooled: AUC, and the blank marked at the cut where half of the ink is found
As in teach.py a slab is turned by its own labels so that the papyrus lies right; the net's window is moved by a layer so that all see the same 17 layers."""
import json, os, subprocess, sys, tempfile
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); R = H + "/../.."; sys.path[:0] = [R + "/tools/atlas", R + "/tools"]
B = os.environ["FLATBENCH"]; X = ".exe" if os.name == "nt" else ""; A = sys.argv[1:]; JOBS = int(os.environ.get("JOBS", "11"))
def units(): return json.load(open(B + "/units.json"))
def cells(n): return [list(c) for c in dict.fromkeys(tuple(c) for c in json.load(open(f"{B}/{n}-va.json")))]
def pick(n, lab, scan, um, N):
    import shutil; from numcodecs import Zstd
    z = json.load(open(lab + "/.zarray")); K = sorted(tuple(map(int, f.split("."))) for f in os.listdir(lab) if f[0] != "."); G = []
    for k in K:
        b = open(f"{lab}/%d.%d.%d" % k, "rb").read(); a = np.frombuffer(Zstd().decode(b) if z["compressor"] else b, "u1")
        if (a > 127).sum() > 1500 and (a == 1).sum() > 1500: G.append(k)
    G = [G[i] for i in np.sort(np.random.default_rng(20261229).permutation(len(G))[:N])]; d = f"{B}/lab/set/{os.path.basename(lab)}"; os.makedirs(d, exist_ok=True); shutil.copy(lab + "/.zarray", d); S = set(K); W = {tuple(v + o for v, o in zip(k, q)) for k in G for q in np.ndindex(3, 3, 3)}; W = {tuple(v - 1 for v in w) for w in W} & S
    for w in W: shutil.copy(f"{lab}/%d.%d.%d" % w, d)
    json.dump([list(k) for k in G], open(f"{B}/{n}-va.json", "w")); U = units(); U[n] = dict(lab=os.path.basename(lab)[:-5], scan=scan, um=um, fold=-1, shape=z["shape"]); json.dump(U, open(B + "/units.json", "w"), indent=1); print(n, len(K), "label chunks,", len(G), "cells;", len(W), "chunks go with them")
def need(root, N):
    U = units()
    for n in N:
        d = f"lab/set/{os.path.basename(U[n]['lab'])}.zarr"; L = {d + "/.zarray"} | {d + "/%d.%d.%d" % tuple(v + o - 1 for v, o in zip(c, q)) for c in cells(n) for q in np.ndindex(3, 3, 3) if min(v + o for v, o in zip(c, q)) > 0}
        print("\n".join(sorted(l[4:] for l in L if not os.path.exists(f"{root}/{l}"))))
class Ask:   # the scan asked for a box that is only noted
    def __init__(s, o): s.o = o
def load(root):
    global SL, ALONG, RD, ROOT
    ROOT = root; P = tempfile.mkdtemp(); U = units(); [w.update(lab="set/" + os.path.basename(w["lab"])) for w in U.values()]; json.dump(U, open(P + "/units.json", "w")); v, sys.argv = sys.argv, ["slabs.py", P, root, P + "/o"]; sys.path.insert(0, R + "/tools/gen"); import slabs as SL; sys.argv = v; ALONG, RD = SL.along, SL.rd; import zr; SL.rd = lambda z, lo, m: zr.read(z, *map(int, lo), *map(int, m))
def first(j):
    C = set(); rd = SL.rd
    def r(z, lo, m): return Ask(np.array(lo)) if "/ct/" in z else rd(z, lo, m)
    def al(V, E, N, ds, o, at=(0, 0, 0)):
        if not isinstance(V, Ask): return ALONG(V, E, N, ds, o, at)
        d = np.r_[ds[::3], ds[-1]]; p = np.stack([(V.o[x] - at[x] + E[x][::2, ::2] + (d[:, None, None] * N[x])).ravel() for x in range(3)], -1)
        for e in (-1.5, 1.5): C.update(map(tuple, np.unique(np.floor((p + e) / CH).astype(int), axis=0).tolist()))
        return np.zeros((len(ds), 1, 1), "u1")
    SL.rd, SL.along = r, al
    try: SL.cell(j)
    finally: SL.rd, SL.along = rd, ALONG
    return sorted(C)
def second(j): return SL.cell(j)
def up(c, l): m = l > 0; w = c[:, m].astype("f4"); w = np.where(w > 0, w, np.nan); return np.nanmean(w[17:23]) >= np.nanmean(w[9:15])
def spread(f, J):   # (forked: the workers hold what load() laid out; JOBS=0: here, one by one)
    if not JOBS: return [f(j) for j in J]
    import multiprocessing as mp
    with mp.get_context("fork").Pool(JOBS) as e: return e.map(f, J, chunksize=1)
def cut(root, out, N):
    global CH
    import ct; load(root); U = units(); os.makedirs(out, exist_ok=True)
    for n in N:
        if os.path.exists(f"{out}/{n}.idx"): continue
        J = [(n, "tr", c) for c in cells(n)]; u = ct.S3 + U[n]["scan"]; d = f"{root}/ct/{'/'.join(U[n]['scan'].split('/')[2:])}"; os.makedirs(d, exist_ok=True); ct.meta(ct.url(u), d); CH = json.load(open(d + "/zarr.json"))["chunk_grid"]["configuration"]["chunk_shape"][0]; g = ct.GOT[1]
        K = sorted({k for q in spread(first, J) for k in q})
        a, b = ct.get(ct.url(u), d, K, threads=24)
        S = [(c, q[0], q[-1]) for _, _, c, o in spread(second, J) for q in o]
        p = subprocess.Popen([R + "/out/flat2d" + X, "pack", f"{out}/{n}", "256", "256"], stdin=subprocess.PIPE); T = []; M = []
        for c, v, l in S:
            v = v if up(v, l) else v[::-1]; T.append(v[8:25]); M.append(l); w = np.concatenate([v[-1:], v[:0:-1]]).transpose(1, 2, 0); m = np.zeros((5, 256, 256), "u1"); m[:3] = 1; m[3] = np.where(l > 0, 2, 0); m[4] = l; p.stdin.write(np.ascontiguousarray(w).tobytes()); p.stdin.write(m.tobytes())   # (layer i of the bank is layer 32 - i here: 16 on 16)
        p.stdin.close(); assert not p.wait(); np.stack(T).tofile(f"{out}/{n}.u8"); np.stack(M).tofile(f"{out}/{n}.lab"); json.dump([c for c, *_ in S], open(f"{out}/{n}.cells", "w")); l = np.stack(M)[:, 64:192, 64:192]; print(f"{n}: {len(J)} cells, {len(S)} slabs, {a} chunks asked, {b} new, {(ct.GOT[1] - g) / 1e6:.0f} MB; middle parts {(l == 2).mean() * 100:.1f} % ink, {(l == 1).mean() * 100:.1f} % blank", flush=True)
NET = dict(v3=("ink_9um@reader-v3", "v3.pth", []), v4=("ink_9um@reader-v4", "v4.pth", ["--prec", "16bit"]), st=("studio@softloss-20261023", "studio.safetensors", ["--prec", "mixed"]))
def readers(out, net, N):
    p = 320 if net == "st" else 448; e = (p - 256) // 2; pr, w, x = NET[net]
    for n in N:
        o = f"{out}/{n}.{net}.map"; T = np.fromfile(f"{out}/{n}.u8", "u1").reshape(-1, 17, 256, 256); O = []
        if os.path.exists(o): continue
        for i in range(0, len(T), 64):
            S = T[i:i + 64]; G = int(np.ceil(len(S) ** .5)); V = np.zeros((17, G * p, G * p), "u1"); at = [(k // G * p + e, k % G * p + e) for k in range(len(S))]
            for (y, z), s in zip(at, S): V[:, y:y + 256, z:z + 256] = s
            with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as t:
                V.tofile(t + "/v.u8"); r = subprocess.run([os.environ["INKSDK"], "run", pr, "--ckpt", os.environ["WEIGHTS"] + "/" + w, "--vol", t + "/v.u8", *map(str, V.shape), "--out", t, "--dir", "r", *x], capture_output=True, text=True)
                if r.returncode: raise SystemExit(r.stdout[-1500:] + r.stderr[-1500:])
                ok = np.fromfile(t + "/valid.u8", "u1").reshape(V.shape[1:]) > 0; m = np.where(ok, np.clip(np.rint(1 + 254 * np.fromfile(t + "/reverse.f32", "f4").reshape(V.shape[1:])), 1, 255), 0).astype("u1")
            O.append(np.stack([m[y:y + 256, z:z + 256] for y, z in at]))
        np.concatenate(O).tofile(o); print(n, net, len(T), flush=True)
def score(out, arms):
    U = units(); N = [n for n in U if os.path.exists(f"{out}/{n}.lab")]
    if "--units" in arms: i = arms.index("--units"); N = arms[i + 1].split(","); del arms[i:i + 2]
    q = np.s_[:, 64:192, 64:192]; f = lambda a: a.reshape(-1, 256, 256)[q]; T = {}; V = {}
    def load_(a, n, k):
        if a in NET: return f(np.fromfile(f"{out}/{n}.{a}.map", "u1")).astype("f4")
        if a == "mean": return np.mean([load_(b, n, k) for b in NET], 0)
        m = np.fromfile(f"{a}/{n}.map", "u1"); h = m.size // (k * 65536); return np.mean([f(v) for v in m.reshape(k, h, 256, 256).transpose(1, 0, 2, 3)], 0, dtype="f4")
    for n in N:
        l = f(np.fromfile(f"{out}/{n}.lab", "u1")); k = len(l); M = {a: load_(a, n, k) for a in arms}; ok = np.all([m > 0 for m in M.values()], 0)
        ce = np.unique([json.dumps(x) for x in json.load(open(f"{out}/{n}.cells"))], return_inverse=True)[1]; g = np.random.default_rng(1).multinomial(ce.max() + 1, np.full(ce.max() + 1, 1 / (ce.max() + 1)), 400).astype(float)   # cells drawn again, 400 times
        for a, m in M.items():
            H = np.stack([[np.histogram(m[i][ok[i] & (l[i] == v)], 1020, (0, 255))[0] for v in (2, 1)] for i in range(k)]).astype(float); C = np.zeros((ce.max() + 1, 2, 1020)); np.add.at(C, ce, H); Q = np.einsum("tc,cvx->tvx", g, C); V[a, n] = (Q[:, 0] * (np.cumsum(Q[:, 1], 1) - Q[:, 1] / 2)).sum(1) / np.maximum(Q[:, 0].sum(1) * Q[:, 1].sum(1), 1)
            p, b = [np.histogram(m[ok & (l == v)], 1020, (0, 255))[0].astype(float) for v in (2, 1)]; c = np.cumsum(p[::-1]); i = np.searchsorted(c, c[-1] / 2); T[a, n] = ((p * (np.cumsum(b) - b / 2)).sum() / max(p.sum() * b.sum(), 1), np.cumsum(b[::-1])[i] / max(b.sum(), 1))
    S = [n for n in N if U[n]["fold"] >= 0 and n not in SEEN]; L = [("unseen of the bench", S), ("seen scroll, other places", [n for n in N if n in SEEN]), *[(n, [n]) for n in N if U[n]["fold"] < 0]]
    for t, j in (("AUC", 0), ("blank marked where half of the ink is found, %", 1)):
        print(f"\n{t}\n" + "net".ljust(14) + " ".join(n.rjust(6) for n in N) + "  | " + " | ".join(l for l, g in L if len(g) > 1))
        for a in arms: v = lambda n: T[a, n][j] * (100 if j else 1); print(os.path.basename(a.rstrip("/")).ljust(14) + " ".join((f"{v(n):.1f}" if j else f"{v(n):.3f}").rjust(6) for n in N) + "  | " + " | ".join((f"{np.mean([v(n) for n in g]):.2f}" if j else f"{np.mean([v(n) for n in g]):.4f}") for l, g in L if len(g) > 1))
    B = os.environ.get("BASE", "v3,v4,mean").split(","); nm = lambda a: os.path.basename(a.rstrip("/"))
    for b in [b for a in B for b in arms if nm(b) == a]:   # differences, paired; the error over the units (one scroll, one unit), and in a unit over its cells
        print(f"\nAUC less that of {nm(b)}, +- one error\n" + "net".ljust(14) + " ".join(n.rjust(12) for n in N) + "  | the unseen units | every unit of the bench")
        for a in arms:
            if a != b: print(nm(a).ljust(14) + " ".join(f"{T[a, n][0] - T[b, n][0]:+.3f} {np.std(V[a, n] - V[b, n]):.3f}".rjust(12) for n in N) + "  | " + " | ".join(f"{np.mean(d):+.4f} +- {np.std(d, ddof=1) / len(d) ** .5:.4f}, {sum(x > 0 for x in d)} of {len(d)} up" for g in (S, [n for n in N if U[n]["fold"] >= 0]) if len(g) > 1 for d in [[T[a, n][0] - T[b, n][0] for n in g]]))
SEEN = ("0139", "0814", "1447")
if __name__ == "__main__":
    if A[0] == "pick": pick(A[1], A[2].rstrip("/"), A[3], float(A[4]), int(A[5]))
    elif A[0] == "need": need(A[1], A[2:])
    elif A[0] == "cut": cut(A[1], A[2], A[3:])
    elif A[0] == "readers": readers(A[1], A[2], A[3:])
    elif A[0] == "score": score(A[1], A[2:])
