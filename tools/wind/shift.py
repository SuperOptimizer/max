"""shift.py NAME DATA [PLACES 16]: a source's surfaces lie on an old reconstruction (via), and the net reads the new one (scan): where does each place lie there? Pieces of 128^3 of both, from our volcomp copies, at places on the surfaces from one end to the other, laid over each other by their spectra;
then one linear map for all. The shift is not one number: on PHerc0139 it grows from 5 to 18 voxels along z. Writes DATA/maps.json, which the stream reads, only if ten places or more are alike (over .4) and nine of ten lie within 10 um of the map (12 um off its sheet cost a drawn box no turn, docs/unroll.md); else it fails"""
import json, os, shutil, subprocess, sys, tempfile
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H + "/../atlas"]; import ct
from sources import line
VB = os.environ.get("VCBOX", H + "/../../out/vcbox" + (".exe" if os.name == "nt" else ""))
def piece(s, k, d):
    line(); g0 = ct.GOT[1]; c, v = s.split("/"); ct.get(ct.ASH + f"{c}/volumes/{v}.zarr/0", d + "/z", [k], 2); subprocess.run([VB, d + "/z", *[str(x * 128) for x in k], "128", "128", "128", d + "/r", "2"], check=True); r = np.fromfile(d + "/r", "u1").reshape(128, 128, 128).astype("f4"); shutil.rmtree(d + "/z"); line(ct.GOT[1] - g0); return r
def lay(a, b):
    w = np.hanning(130)[1:-1]; w = w[:, None, None] * w[:, None] * w; q = [np.fft.rfftn((x - x.mean()) * w) for x in (a, b)]; f = np.fft.fftfreq(128); r = np.sqrt(f[:, None, None] ** 2 + f[:, None] ** 2 + np.fft.rfftfreq(128) ** 2); c = np.fft.irfftn(np.conj(q[0]) * q[1] * np.exp(-(r / .15) ** 2) * (r > .012), s=a.shape, axes=(0, 1, 2)); i = np.array(np.unravel_index(c.argmax(), c.shape)); o = []
    for x in range(3): t = [c[tuple((i + np.eye(3, dtype=int)[x] * s) % 128)] for s in (-1, 0, 1)]; o.append(i[x] + .5 * (t[0] - t[2]) / (t[0] - 2 * t[1] + t[2]))
    o = np.array(o); return np.where(o > 64, o - 128, o), float(c.max() / np.sqrt((np.abs(np.fft.irfftn(q[0] * np.exp(-(r / .15) ** 2 / 2) * (r > .012), s=a.shape, axes=(0, 1, 2))) ** 2).sum() * (np.abs(np.fft.irfftn(q[1] * np.exp(-(r / .15) ** 2 / 2) * (r > .012), s=a.shape, axes=(0, 1, 2))) ** 2).sum()))
def fit(P, S):   # new = old + S, S linear in the place; the worst places are dropped once
    X = np.column_stack([P, np.ones(len(P))]); k = np.ones(len(P), bool)
    for _ in range(3): C = np.linalg.lstsq(X[k], S[k], rcond=None)[0]; e = np.linalg.norm(X @ C - S, axis=1); k = e < max(3 * np.median(e), .5)
    M = C.T.copy(); M[:, :3] += np.eye(3); return M, e
if __name__ == "__main__":
    from sources import SRC
    name, D = sys.argv[1:3]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 16; S_ = SRC[name]; t = np.load(f"{D}/{name}/tiles.npy"); r = np.random.default_rng(2); f = f"{D}/maps.json"; A = json.load(open(f)) if os.path.exists(f) else {}
    for v in S_["scans"]:
        if "via" not in v: continue
        Z = np.quantile(t[:, 4], np.linspace(0, 1, n + 1)); P, S = [], []; old = next(x["scan"] for x in S_["old"] if x["scan"].startswith(v["via"]))
        with tempfile.TemporaryDirectory() as d:
            for a, b in zip(Z[:-1], Z[1:]):
                q = t[(t[:, 4] >= a) & (t[:, 4] <= b)]; q = q[r.integers(len(q))]; k = tuple(int(x) // 128 for x in (q[4:7] + q[7:10]) / 2); a, b = (piece(f"{S_['scroll']}/{s}", k, d) for s in (old, v["scan"]))
                if a.mean() < 5 or b.mean() < 5: continue
                o, c = lay(a, b); print([x * 128 for x in k], "shift", o.round(2), "likeness", round(c, 3), flush=True)
                if c > .4: P.append([x * 128 + 63.5 for x in k]); S.append(o)
        P, S = np.array(P), np.array(S)
        if len(P) < 10: raise SystemExit(f"{name}: only {len(P)} places alike")
        M, e = fit(P, S); print(name, v["scan"], len(P), "places; off the map by", np.percentile(e, [50, 90, 100]).round(2), "voxels of", v["um"], "um;", M.round(5).tolist(), round(ct.GOT[1] / 1e6, 1), "MB")
        if np.percentile(e, 90) * v["um"] > 10: raise SystemExit(f"{name}: the places do not fit one map")
        A.setdefault(S_["scroll"], {}).setdefault(v["via"], {})[v["scan"].split("-")[0]] = M.tolist()
    json.dump(A, open(f, "w"))
