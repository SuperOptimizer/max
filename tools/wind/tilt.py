"""tilt.py JUDGE [NAME-512]: is a net's drift one tilt of the whole box? In each of the judge's boxes (vctomo) one direction in the sheet and one slope are fitted to all pairs' drifts; beside it the share over half a turn with that tilt taken off"""
import sys
import numpy as np
D = sys.argv[1]; Z = dict(np.load("ways-vct.npz")); nm = Z["name"][Z["box"]].astype(str); P = Z["P"].astype(float) * Z["um"][Z["box"]][:, None, None] / 1000; W = np.load(f"{D}/{(sys.argv + ['w62-512'])[2]}-vct.npy"); R3 = np.load(f"{D}/v3-vct.npy")[:, 2]; g = np.sign(W[:, 2] * R3); s = np.where(abs(W[:, 0] - W[:, 1]) < .7, (W[:, 0] + W[:, 1]) / 2, np.nan) * g
r = (P[:, 5] - P[:, 4]) * np.sign(R3)[:, None]; e = P[:, 1] - P[:, 0]; L = np.linalg.norm(e, axis=1); r /= np.linalg.norm(r, axis=1)[:, None]; e /= L[:, None]; tot = []
for b in sorted(set(nm)):
    k = (nm == b) & np.isfinite(s) & np.isfinite(r).all(1)
    if k.sum() < 20: continue
    A = e[k] * L[k][:, None]; n = r[k].mean(0); n /= np.linalg.norm(n); t, *_ = np.linalg.lstsq(np.vstack([A, 1e3 * n]), np.r_[s[k], 0], rcond=None); q = 1 - np.mean((s[k] - A @ t) ** 2) / np.mean(s[k] ** 2); left = np.mean(abs(s[k] - A @ t) > .5)
    print(f"{b[4:22]:18s} n {k.sum():4d} drift over half a turn {100 * np.mean(abs(s[k]) > .5):3.0f} %, one tilt taken off {100 * left:3.0f} % | tilt {np.linalg.norm(t):.2f} turns a mm, explains {100 * q:.0f} % | normal (z y x) {n.round(2)} towards {(t / np.linalg.norm(t)).round(2)}")
