"""place.py PLACE.json (on a rented machine made ready by setup.sh): one place: the scan's box, the old one and vctomo's (moved onto it by whole voxels), our net on each, the tracer as published and loosened; lines as npz (z y x in the old scan's voxels, 6 apart), figures as json"""
import sys, os, json, sqlite3, subprocess, time, numpy as np
from concurrent.futures import ThreadPoolExecutor
J = json.load(open(sys.argv[1])); N = J["name"]; o = np.array(J["origin"]); n = np.array(J["size"]); W = f"/root/w/{N}"; os.makedirs(W, exist_ok=True); os.makedirs("/root/out", exist_ok=True); env = dict(os.environ, NWC_MCC=open("/root/env.sh").read().split("=")[1].strip(), NWC_CACHE="/root/cache", NWC_TUNE="0", NWC_SEARCH="0", NWC_PREC="f32"); V = "/root/v/bin/python"; T0 = time.time()
def run(*a, **k): t = time.time(); r = subprocess.run([str(x) for x in a], capture_output=True, text=True, env={**env, **k}); (r.returncode and sys.exit(f"{a[:3]}: {r.returncode}\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")); return time.time() - t
rep = dict(place=J, s={}); m = o - 16, n + 32; ct = {}
rep["s"]["old ct"] = run(V, "/root/tree/tools/bench/fib/ctbox.py", J["old"], *m[0], *m[1], W + "/old.ct"); A = np.fromfile(W + "/old.ct", "u1").reshape(m[1]); scans = ["old"]
if J.get("new"):
    g = np.array([44, 10, 10]); q = m[0] - g, m[1] + 2 * g; b = [int(v) for v in (*q[0], *(q[0] + q[1]))]; lv = J["new"].split("/")[-1]
    t = time.time(); subprocess.run([V, "/root/tree/tools/ctget.py", "/root/vct", J["new"], "0", ",".join(map(str, b))], check=True, env=env, stdout=subprocess.DEVNULL); run("/root/tree/out/box", f"/root/vct/{lv}/0", *q[0], *q[1], W + "/new.wide"); rep["s"]["new ct"] = time.time() - t
    B = np.fromfile(W + "/new.wide", "u1").reshape(q[1]); c = m[1] // 2 - 112; a = A[tuple(slice(i, i + 224) for i in c)].astype("f4"); bb = B[tuple(slice(i, i + 224 + 2 * h) for i, h in zip(c, g))].astype("f4"); a -= a.mean(); s = [k + 224 for k in bb.shape]; F = np.fft.irfftn(np.fft.rfftn(bb - bb.mean(), s, (0, 1, 2)) * np.conj(np.fft.rfftn(a, s, (0, 1, 2))), s, (0, 1, 2))[:2 * g[0] + 1, :2 * g[1] + 1, :2 * g[2] + 1]; k = np.array(np.unravel_index(F.argmax(), F.shape)); bc = bb[tuple(slice(i, i + 224) for i in k)]
    rep["shift"] = (k - g).tolist(); rep["r"] = float(np.corrcoef(a.ravel(), bc.ravel())[0, 1]); B[tuple(slice(i, i + l) for i, l in zip(k, m[1]))].tofile(W + "/new.ct"); rep["zeros in new"] = float((B == 0).mean()); rep["zeros in old"] = float((A == 0).mean()); scans.append("new"); del B, bb
P = {}
for s in scans:
    if not (os.path.exists(f"{W}/{s}.p") and os.path.getsize(f"{W}/{s}.p") == 7 * int(np.prod(n))): rep["s"][s + " net"] = run("/root/tree/out/fibre", "run", "/root/afv2/checkpoint_final.pth", f"{W}/{s}.ct", *n, f"{W}/{s}.p.t"); os.replace(f"{W}/{s}.p.t", f"{W}/{s}.p")
    P[s] = np.memmap(f"{W}/{s}.p", "u1", "r", shape=(7, *n)); np.save(f"{W}/{s}.npy", np.asarray(P[s][:2]))
    if not J.get("new"): P.pop(s); os.remove(f"{W}/{s}.p")   # (only the two families are traced)
if len(scans) == 2:   # voxel by voxel
    x, y = P["old"], P["new"]; rep["called V, H, %"] = {s: [round(100 * float((P[s][i] > 127).mean()), 3) for i in (0, 1)] for s in scans}; h = {}
    for i, f in ((0, "V"), (1, "H")): u, v = x[i] > 127, y[i] > 127; e = lambda w: np.maximum.reduce([np.roll(w, d, a) for a in range(3) for d in (-2, -1, 0, 1, 2)]); h[f] = dict(both=float((u & v).sum() / max((u | v).sum(), 1)), old_near_new=float(u[e(v)].sum() / max(u.sum(), 1)), new_near_old=float(v[e(u)].sum() / max(v.sum(), 1)), r=float(np.corrcoef(x[i][::3, ::3, ::3].ravel(), y[i][::3, ::3, ::3].ravel())[0, 1]))
    rep["agree"] = h
def lines(f):
    d = sqlite3.connect(f); pts, off, fam = [], [0], []
    for i, fa in d.execute("select id, family from fibers").fetchall():
        b = [np.frombuffer(x, "<f8").reshape(-1, 3)[:, ::-1] for x, in d.execute("select points from blocks where fiber_id=? order by first_segment", (i,))]; p = np.concatenate([b[0]] + [r[1:] if np.allclose(r[0], a[-1]) else r for a, r in zip(b, b[1:])]); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        if l[-1] < 100: continue
        t = np.arange(0, l[-1], 6.); pts.append(np.stack([np.interp(t, l, p[:, k]) for k in range(3)], 1).astype("f4")); off.append(off[-1] + len(t)); fam.append(fa[0])
    return np.concatenate(pts) + o.astype("f4"), np.array(off), np.array(fam)
rep["lines"] = {}
def trace(a):   # one tracing by itself: they run side by side, each keeps one or two cores busy
    s, v = a; k = f"{s}-{v}"; f = f"{W}/{k}.afv"; subprocess.run(["rm", "-rf", f, f"/dev/shm/{N}-{k}.work"]); t = run("/root/t/bin/python", "-m", "avf_spline_generator", "--predictions", f"{W}/{s}.npy", "--voxel-size-um", J["um"], "--output", f, "--work-dir", f"/dev/shm/{N}-{k}.work", "--threads", 4, PYTHONPATH="" if v == "t" else f"/root/{v}"); p, off, fam = lines(f); np.savez_compressed(f"/root/out/{N}-{k}.npz", pts=p, off=off, fam=fam); L = np.diff(off) * 6 * J["um"] / 1000; subprocess.run(["rm", "-rf", f"/dev/shm/{N}-{k}.work"])
    return k, t, {a: dict(n=int((fam == a).sum()), total_mm=float(L[fam == a].sum()), weighted_middle_mm=float(np.sort(L[fam == a])[np.searchsorted(np.cumsum(np.sort(L[fam == a])), L[fam == a].sum() / 2)]) if (fam == a).any() else 0) for a in "HV"}
with ThreadPoolExecutor(6) as ex:
    for k, t, r in ex.map(trace, [(s, v) for s in scans for v in ("t", "loose40")]): rep["s"][k] = t; rep["lines"][k] = r
json.dump(rep, open(f"/root/out/{N}.json", "w"), indent=1)
P.clear(); os.makedirs("/root/j", exist_ok=True)
def join(a): s, v = a; r = subprocess.run([V, "/root/tree/tools/bench/fib/join.py", f"/root/out/{N}-{s}-{v}.npz", f"{W}/{s}.ct", ",".join(map(str, m[0])), ",".join(map(str, m[1])), f"/root/j/{N}-{s}-{v}.npz"], capture_output=True, text=True); return f"{s}-{v}", r.stdout + r.stderr[-300:]
with ThreadPoolExecutor(6) as ex: rep["joins"] = dict(ex.map(join, [(s, v) for s in scans for v in ("t", "loose40")]))
rep["minutes"] = (time.time() - T0) / 60; json.dump(rep, open(f"/root/out/{N}.json", "w"), indent=1)
if N not in ("p332", "g358-000", "g358-001", "g358-002"): subprocess.run(["rm", "-r", W])   # the raw output does not fit the disk; it is made again in minutes
print(N, "done", round(rep["minutes"], 1), "min", flush=True)
