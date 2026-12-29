"""patchtilt.py DIR NAME ..: longway.py's answers on ATLAS' patches (WAYSLONG=..atl.npz): is the drift one tilt of the whole patch? For each of a patch's six lines the tilt (a turn per mm, three numbers) is fitted on the OTHER five and taken off; then the share of pairs over half a turn off, before and after. Errors: patches drawn anew. Then the tilt itself, along the scroll's axis (z) and round it, scroll by scroll"""
import os, sys, numpy as np
Z = dict(np.load(os.environ["WAYSLONG"])); D = sys.argv[1]; V = {n: np.load(f"{D}/{n}-long.npy") for n in sys.argv[2:]}; ok = np.isfinite(np.stack(list(V.values()))).all(0); um = Z["um"][Z["sc"][Z["gap"]]]
def steps(v, i, mm):   # the pairs mm apart on line i: turns between them, and the way in mm
    a, e = Z["off"][i], Z["off"][i + 1]; j = int(round(mm * 1000 / 6 / um[i])); k = ok[a + j:e] & ok[a:max(e - j, a)] if e - a > j else np.zeros(0, bool)
    return (v[a + j:e] - v[a:e - j])[k], ((Z["P"][a + j:e] - Z["P"][a:e - j]) * um[i] / 1000)[k].astype(float)
def fit(S): A = sum(p.T @ p / len(d) for d, p in S); return np.linalg.solve(A + 1e-2 * np.trace(A) * np.eye(3), sum(p.T @ d / len(d) for d, p in S))
for mm in (1, 2.5):
    for n, v in V.items():
        R = []
        for g in np.unique(Z["gap"]):
            I = np.flatnonzero(Z["gap"] == g); S = [s for s in (steps(v, i, mm) for i in I if Z["off"][i + 1] - Z["off"][i] > mm * 1000 / 6 / um[i] + 1) if len(s[0])]
            if len(S) < 4: continue
            N = np.concatenate([Z["N"][Z["off"][i]:Z["off"][i + 1]] for i in I]).mean(0); t = np.cross([1., 0, 0], N); t /= np.linalg.norm(t); b = fit(S); R.append((Z["sc"][g], np.mean(np.concatenate([abs(d) > .5 for d, _ in S])), np.mean(np.concatenate([abs(d - p @ fit(S[:k] + S[k + 1:])) > .5 for k, (d, p) in enumerate(S)])), b[0], b @ t))
        R = np.array(R); q = np.random.default_rng(1).integers(0, len(R), (1000, len(R))); f = lambda x: f"{100 * x.mean():5.1f} +- {100 * x[q].mean(1).std():.1f}"
        print(f"{n:9s} {mm} mm, {len(R)} patches: wrong {f(R[:, 1])} %, with the other lines' tilt off {f(R[:, 2])} ({f(R[:, 2] - R[:, 1])}); tilt, turns a mm, middle of its size {np.median(np.hypot(R[:, 3], R[:, 4])):.2f}")
        for s in np.unique(R[:, 0]).astype(int): r = R[R[:, 0] == s]; print(f"    {str(Z['scan'][s])[:11]:11s} {len(r)}: {100 * r[:, 1].mean():3.0f} -> {100 * r[:, 2].mean():3.0f} %; along z", *[f"{x:+.2f}" for x in r[:, 3]], "; round", *[f"{x:+.2f}" for x in r[:, 4]]) if n not in ("v3", "v2") else None
