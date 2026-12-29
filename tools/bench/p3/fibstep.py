"""fibstep.py OUT LAY.npz: how often does a step of 3.6 mm along the unwrapped strip land on another sheet, by the fibres alone (docs/wsm.md, "Steps judged by the fibres")? OUT: the strip with its fibres along it, bridged, scanned, fibreslant.py run. Places on a square lattice of 3.6 mm. Along the strip the horizontal fibres are compared (tiles 4.8 mm across them, 3 mm along), up the strip the upright ones: likeness (fibrun.py's: scan over its mean and spread, averaged along the fibres, best shift up to .15 mm and 3 degrees) of a place to the next place as the strip has it (0), and to the sheets one and two turns up and down there.
z = likeness to 0 less likeness to +1 (or to -1). If the step is right z is noise and something >= 0 on top, if the next sheet is the true one the same with the other sign, if the one on the other side is, noise alone; noise is what two wrong sheets differ by. The share of wrong steps and the spread of the something are fitted together (EM). A step without fibres to tell by (something under .05) can hide a wrong one: that share stands beside, and what the figure would be if all of them were wrong. Checked by moving 5, 10, 20, 50 % of the steps by a turn on purpose, and on made-up steps that are all right.
Prints the share by grade and by angle about the centre line; OUT-steps.npz: every step. Then walls: chains of 8 and more neighbouring steps (3 cm) across which the fibres together ask for one turn more or less, against the same search on steps shuffled among places of one grade: OUT-walls.txt, worst first. Changes no number.
AT=0,6,12,18,24,30,36,42: the steps of eight lattices, each so many pixels on, fitted together: a short strip has too few steps on one"""
import sys, os, numpy as np
AV = sys.argv; sys.argv = AV[:3] + ["1"]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
from scipy.ndimage import uniform_filter, gaussian_filter1d as g1
from scipy.spatial import cKDTree
O, L = AV[1:3]; h, w, u0, v0, Q = [f(v) for f, v in zip((int, int, float, float, float), open(O + ".txt").read().split())]; px = Q * 2 * 9.362e-3; H, W, ST, PI = 64, 40, 8, 48; AT = [int(q) for q in os.environ.get("AT", "0").split(",")]; M_ = int((.15 + PI * px * np.tan(np.radians(3))) / px)
I = np.memmap(O + ".ct.u8", "u1", "r", shape=(h, w)); G = np.memmap(O + ".g.u8", "u1", "r", shape=(h, w)); X = np.memmap(O + ".xyz.f4", "f4", "r", shape=(h, w, 3))
def prof(ax, v, u, s, m):   # middle v, u; ax 0: along the strip (rows are the profile), 1: up
    if ax == 0: a0, a1, b0, b1 = v - H // 2 - m, v + H // 2 + m, u - W // 2, u + W // 2
    else: a0, a1, b0, b1 = u - H // 2 - m, u + H // 2 + m, v - W // 2, v + W // 2; s = -s
    hh, ww = (h, w) if ax == 0 else (w, h); c = np.arange(b1 - b0); r = np.arange(a0, a1)[:, None] + np.rint((c - W / 2) * np.tan(np.radians(s))).astype(int)[None]
    if r.min() < 7 or r.max() >= hh - 7 or b0 < 7 or b1 + 7 > ww: return None
    a, b = r.min() - 7, r.max() + 8; t = (slice(a, b), slice(b0 - 7, b1 + 7)); get = (lambda A: np.array(A[t])) if ax == 0 else (lambda A: np.array(A[t[::-1]]).T); i = get(I).astype("f4"); k = (get(G) >= 1) & (i > 0)
    if k[7:-7, 7:-7].mean() < .8: return None
    q = np.maximum(uniform_filter(k.astype("f4"), 13), .05); mu = uniform_filter(i * k, 13) / q; sd = np.sqrt(np.maximum(uniform_filter((i - mu) ** 2 * k, 13) / q, 16)); n = np.clip((i - mu) / sd, -2, 2) * k; p = n[r - a, c + 7].mean(1); return p - g1(p, 8)
def like(p, q):
    p = (p - p.mean()) / max(p.std(), 1e-6); V = np.lib.stride_tricks.sliding_window_view(q, H); V = (V - V.mean(1, keepdims=True)) / np.maximum(V.std(1, keepdims=True), 1e-6); return (V @ p).max() / H
def grade(ax, v, u): a, b = (H // 2, W // 2) if ax == 0 else (W // 2, H // 2); q = np.asarray(G[max(v - a, 0):v + a, max(u - b, 0):u + b]); return 1 if (q == 1).mean() > .4 else 3 if (q == 3).mean() > .8 else 2
def row(c):   # the steps from column j of the lattice that begins `at` pixels on
    at, j = c; o = []; u = PI // 2 + at + j * PI
    for i in range((h - PI) // PI + 1):
        v = PI // 2 + at + i * PI
        for ax, (v2, u2) in enumerate(((v, u + PI), (v + PI, u))):
            if v2 + ST >= h or u2 + ST >= w: continue
            a, b = IX[v // ST, u // ST], IX[v2 // ST, u2 // ST]
            if a < 0 or b < 0: continue
            p = prof(ax, v, u, A[v // 32, u // 32], 0)
            if p is None: continue
            r = []
            for d in (0, 1, -1, 2, -2):
                if d == 0: vv, uu = v2, u2
                else:
                    dd, t = TR.query(np.r_[P[b], (T[b] + d) * 200.])
                    if dd > 40 * abs(d) or abs(T[t] - T[b] - d) > .1: r.append(np.nan); continue
                    vv, uu = py[t] * ST + ST // 2, px_[t] * ST + ST // 2
                q = prof(ax, vv, uu, A[vv // 32, uu // 32], M_); r.append(np.nan if q is None else like(p, q))
                if d == 0 and q is None: break
            if len(r) == 5 and np.isfinite(r[1:3]).any(): o.append([ax, i, j, min(grade(ax, v, u), grade(ax, v2, u2)), T[b], ang[b]] + r + [at] * (len(AT) > 1))
    return o
GR = np.arange(0, .85, .05); BI = np.arange(-1.6, 1.6001, .01)
def dens(n): c = g1(np.histogram(np.r_[n, -n], np.r_[BI - .005, BI[-1] + .005])[0].astype("f8"), 3); c = c / c.sum() + 1e-6; return lambda x: np.interp(x, BI, c)   # the noise as it is (a bell curve of its width read .031 wrong on made-up steps that were all right)
def fit(z, tau, it=400):   # z of many steps; tau: the noise itself -> share wrong, the something's spread. Counted in bins of .0025: the time no longer grows with the steps
    f = dens(tau); X_ = np.arange(-2.2, 2.2001, .0025); H_ = np.bincount(np.clip(np.rint((z + 2.2) / .0025).astype(int), 0, len(X_) - 1), minlength=len(X_)); g = H_ > 0; X_, H_ = X_[g], H_[g]; U = f(X_[:, None] - GR[None]); D = f(X_[:, None] + GR[None]); N = f(X_)[:, None]; P_ = np.ones(len(GR)) / len(GR); e = .1
    for _ in range(it): a = (1 - e) * U * P_; b = e / 2 * D * P_; c = e / 2 * N[:, 0]; s = a.sum(1) + b.sum(1) + c; e = float((H_ * (b.sum(1) + c) / s).sum() / len(z)); P_ = ((a + b) * (H_ / s)[:, None]).sum(0); P_ /= P_.sum()
    return e, P_
def both(R): return np.concatenate([(R[:, 6] - R[:, 7])[np.isfinite(R[:, 7])], (R[:, 6] - R[:, 8])[np.isfinite(R[:, 8])]])
def share(R, B=20):   # with its error: lots of one turn and 7 cm
    e, P_ = fit(both(R), TAU); k = np.unique(np.floor(R[:, 4]) * 1e4 + R[:, 2] // 20, return_inverse=True)[1]; rng = np.random.default_rng(0); o = np.argsort(k, kind="stable"); at = np.searchsorted(k[o], np.arange(k.max() + 2)); v = []
    for _ in range(B): q = np.concatenate([o[at[c]:at[c + 1]] for c in rng.integers(0, k.max() + 1, k.max() + 1)]); v.append(fit(both(R[q]), TAU, 150)[0])
    return e, float(np.std(v)), P_
def moved(R, f, seed=1):   # a share f of the steps moved by one turn, up or down
    rng = np.random.default_rng(seed); R = R.copy(); up = rng.random(len(R)) < .5; ok = np.where(up, np.isfinite(R[:, 7]), np.isfinite(R[:, 8])); m = ok & (rng.random(len(R)) < f); q = R[m]; u = up[m]; R[m, 6] = np.where(u, q[:, 7], q[:, 8]); R[m, 7] = np.where(u, q[:, 9], q[:, 6]); R[m, 8] = np.where(u, q[:, 6], q[:, 10]); return R, m.mean()
def chains(E, L_=8):   # E: rows x columns, what each step across the wall says for it; the best chain of L_ steps downwards, sideways by at most one
    S = np.where(np.isfinite(E), E, -9.); D = [S]; back = []
    for _ in range(L_ - 1): p = np.pad(D[-1], ((1, 0), (1, 1)), constant_values=-99.)[:-1]; c = np.stack([p[:, :-2], p[:, 1:-1], p[:, 2:]]); k = c.argmax(0); back.append(k - 1); D.append(S + np.take_along_axis(c, k[None], 0)[0])
    return D[-1], back
def pick(E, n, L_=8):   # the n best chains that share no step
    B, back = chains(E, L_); out = []; used = np.zeros(E.shape, bool)
    for q in np.argsort(-B, axis=None)[:n * 60]:
        i, j = np.unravel_index(q, B.shape); s = B[i, j]; w_ = [(i, j)]
        for b in back[::-1]:
            j = j + b[i, j]; i = i - 1
            if i < 0 or not 0 <= j < E.shape[1]: break   # a chain that leaves the map is none: on a small map these come up too
            w_.append((i, j))
        if len(w_) < L_: continue
        a = tuple(np.array(w_).T)
        if used[a].any(): continue
        used[a] = True; out.append((float(s), w_))
        if len(out) >= n: break
    return out
if __name__ == "__main__":
    Z = np.load(L); S = np.load(O + "-slant.npz"); A = np.zeros((h // 32 + 3, w // 32 + 3), "f4"); A[S["at"][:, 0] // 32, S["at"][:, 1] // 32] = np.where(S["sure"] > 6, S["slant"], 0); P = np.asarray(X[ST // 2::ST, ST // 2::ST]); g = np.isfinite(P[..., 0]) & (np.asarray(G[ST // 2::ST, ST // 2::ST]) >= 1); py, px_ = np.nonzero(g); P = P[g]; lf = Z["leaf"] == 0 if "leaf" in Z else np.ones(len(Z["U"]), bool); _, i = cKDTree((Z["U"][lf] - [u0, v0]) / Q).query(np.stack([px_, py], 1) * ST + ST // 2, workers=16); T = Z["T"][lf][i]; IX = np.full(g.shape, -1); IX[py, px_] = np.arange(len(P)); TR = cKDTree(np.c_[P, T * 200.]); ang = (T + .5) % 1   # the count's fraction: the angle about the centre line
    if "REUSE" in os.environ: R = np.load(O + "-steps0.npz")["R"].astype("f8")
    else:
      with Pool(int(os.environ.get("NP", 24))) as p: R = np.array([q for r in p.imap(row, [(at, j) for at in AT for j in range((w - PI) // PI)], 20) for q in r])
    n2 = np.concatenate([R[:, 7] - R[:, 9], R[:, 8] - R[:, 10]]); n2 = n2[np.isfinite(n2)]; n2 = np.r_[n2, -n2]; TAU = n2; np.savez(O + "-steps0.npz", R=R.astype("f4")); print(f"{len(R)} steps of {PI * px:.1f} mm; likeness own {np.nanmean(R[:, 6]):.3f}, one turn off {np.nanmean(R[:, 7:9]):.3f}, two {np.nanmean(R[:, 9:]):.3f}; noise {np.percentile(abs(n2), 68.3):.3f}; own beats one neighbour {np.mean(both(R) > 0):.3f}", flush=True)
    e, s, Pa = share(R); per = PI * px / 10; print(f"all: {e:.3f} +- {s:.3f} of the steps on another sheet: {e / per:.2f} a cm"); rng = np.random.default_rng(4); a = rng.choice(GR, len(both(R)), p=Pa); print(f"  made up, all right: read {fit(a + rng.choice(n2, len(a)), TAU)[0]:.3f}")
    for f in (.05, .1, .2, .5): R_, m = moved(R, f); print(f"  {m:.3f} moved on purpose: read {fit(both(R_), TAU)[0]:.3f}, expected {e * (1 - m) + (1 - e) * m + e * m / 2:.3f}", flush=True)
    for nm, k in (("trusted", R[:, 3] == 3), ("most likely", R[:, 3] == 2), ("bridged", R[:, 3] == 1), ("along the strip", R[:, 0] == 0), ("up the strip", R[:, 0] == 1), ("trusted, along", (R[:, 3] == 3) & (R[:, 0] == 0)), ("trusted, up", (R[:, 3] == 3) & (R[:, 0] == 1))):
        if k.sum() > 300: e_, s_, p_ = share(R[k]); q = p_[GR < .049].sum(); print(f"{nm}: {k.sum()} steps, own beats one neighbour {np.mean(both(R[k]) > 0):.3f}; wrong {e_:.3f} +- {s_:.3f}, {e_ / per:.2f} +- {s_ / per:.2f} a cm; no fibres to tell by on {q:.2f}, were all these wrong {(e_ + (1 - e_) * q) / per:.2f} a cm", flush=True)
    print("by angle about the centre line, twelfths of a turn: " + "; ".join(f"{(share(R[k], 8)[0] if k.sum() > 300 else np.nan):.3f} ({k.sum()})" for q in range(12) for k in [(R[:, 5] * 12).astype(int) % 12 == q])); np.savez(O + "-steps.npz", R=R.astype("f4"), P=Pa, noise=n2.astype("f4"), e=e)
    f = dens(TAU); lr = lambda z: np.log((f(z[:, None] + GR) @ Pa) / (f(z[:, None] - GR) @ Pa)); out = []; nr, nc = h // PI + 1, w // PI + 1
    if len(AT) > 1: R = R[R[:, 11] == AT[0]]   # walls are looked for on the first lattice
    for ax in (0, 1):
        r = R[R[:, 0] == ax]; i, j, gr = r[:, 1].astype(int), r[:, 2].astype(int), r[:, 3]
        for d, c in ((1, 7), (-1, 8)):
            v = np.where(np.isfinite(r[:, c]), lr(np.nan_to_num(r[:, 6] - r[:, c])), np.nan); E = np.full((nr, nc), np.nan); E[i, j] = v; E = E if ax == 0 else E.T; best = pick(E, 200); nul = []
            for t in range(5):
                y = v.copy()
                for k in (1, 2, 3): m = np.nonzero(gr == k)[0]; y[m] = y[rng.permutation(m)]
                E0 = np.full((nr, nc), np.nan); E0[i, j] = y; nul += [q[0] for q in pick(E0 if ax == 0 else E0.T, 200)]
            nul = np.sort(nul)[::-1]
            for k, (s, wl) in enumerate(best): out.append((s, np.searchsorted(-nul, -s) / 5 / (k + 1), ax, d, wl))
    out.sort(key=lambda q: -q[0]); fo = open(O + "-walls.txt", "w"); fo.write("rank\tevidence (log odds)\tshare by chance at this rank\twall\tturn asked for\tcm from the outer end\theight mm\tz y x (scan's finest voxels)\tgrades\n"); n = 0
    G_ = {(int(q[0]), int(q[1]), int(q[2])): int(q[3]) for q in R}
    for s, fa, ax, d, wl in out:
        if fa > .5: continue
        n += 1; c = wl[len(wl) // 2]; i, j = c if ax == 0 else c[::-1]; b = IX[min((PI // 2 + i * PI) // ST, IX.shape[0] - 1), min((PI // 2 + j * PI) // ST, IX.shape[1] - 1)]; q = P[b] * 8; gs = [G_.get((ax, *(k if ax == 0 else k[::-1])), 0) for k in wl]; fo.write(f"{n}\t{s:.1f}\t{fa:.2f}\t{'upright' if ax == 0 else 'level'}\t{d:+d}\t{(w - PI // 2 - j * PI) * px / 10:.1f}\t{(i * PI + PI // 2) * px:.0f}\t{q[0]:.0f} {q[1]:.0f} {q[2]:.0f}\t{''.join(map(str, gs))}\n")
    print(f"walls of 8 steps where the fibres ask for another count: {sum(q[1] < .1 for q in out)} with under .1 of their kind by chance, {n} under .5; best evidence {out[0][0]:.1f}, best by chance {nul[0]:.1f}")
