"""flatjump.py prep|steps|made DIR DEPTH .. : does a flat line that breaks tell where the strip steps to another sheet (docs/fibre.md, 13)? Beside it our present fibre test (p3/fibstep.py, its own code) on the same steps of 3.6 mm in tiles 4.8 mm high
prep DIR DEPTH: the drawn picture as fibstep.py wants it (DIR/s.*: .075 mm a pixel, the mean of 8 x 8), then: python p3/fibreslant.py DIR/s 4
steps DIR DEPTH LINES.npz PUB UMB MAP.json C0: real steps, a jump where the published windings' number changes
made DIR DEPTH REPO WEIGHTS C0 [N 400]: made-up ones: from the middle on the sheet one turn up or down; as many left as they are"""
import sys, os, json, numpy as np
H_ = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H_, H_ + "/../contest", H_ + "/../p3"]; PI = 48
def load(D): Z = np.load(D + "/ground.npz"); return Z["X"], Z["g"]
def turns(X, G):   # our strip's own count: the angle unwound over the piece, outwards rising
    a = G.ang(X); a = np.unwrap(a * 2 * np.pi, axis=1) / (2 * np.pi); m = np.median(a, 1); u = np.unwrap(m * 2 * np.pi) / (2 * np.pi); a = a + np.rint(u - m)[:, None]; return a * np.sign(np.median(a[:, -1] - a[:, 0]))
def fibstep(D, G):   # its own functions over DIR/s, its globals set as its main does; the steps along the strip
    keep = sys.argv; sys.argv = ["fibstep.py", D + "/s", "none"]; import fibstep as F; sys.argv = keep; from scipy.spatial import cKDTree
    S = np.load(D + "/s-slant.npz"); A = np.zeros((F.h // 32 + 3, F.w // 32 + 3), "f4"); A[S["at"][:, 0] // 32, S["at"][:, 1] // 32] = np.where(S["sure"] > 6, S["slant"], 0); X = np.asarray(F.X); T = turns(X * 2 - .5, G)[4::8, 4::8]; P = X[4::8, 4::8]; g = np.isfinite(P[..., 0]) & (np.asarray(F.G)[4::8, 4::8] >= 1); py, px = np.nonzero(g); IX = np.full(g.shape, -1); IX[py, px] = np.arange(len(py)); P, T = P[g], T[g]; F.A, F.IX, F.P, F.T, F.py, F.px_, F.TR, F.ang = A, IX, P, T, py, px, cKDTree(np.c_[P, T * 200.]), T % 1; return F
def word(L, x0, x1, y0, y1, least=3):   # of the lines at either end of a step the share that does not run through; L: [(x, y)] in pixels; nan: too few
    n = t = 0
    for x, y in L:
        a = x[0] <= x0 <= x[-1]; b = x[0] <= x1 <= x[-1]
        if not (a or b): continue
        v = np.interp([x0, x1], x, y); a &= y0 <= v[0] <= y1; b &= y0 <= v[1] <= y1; n += a or b; t += (a and x[-1] >= x1) or (b and x[0] <= x0)
    return 1 - t / n if n >= least else np.nan
def compare(t, J, B, f):   # J: a jump; B: lines' word (high: broken); f: fibstep's likeness less the best neighbour's (low: jump)
    k = np.isfinite(B) & np.isfinite(f); print(f"{t}: {len(J)} steps, both tests speak on {k.sum()}, {J[k].sum()} jumps"); j, b, f = J[k], B[k] + 1e-6 * np.random.default_rng(0).random(k.sum()), -f[k]; auc = lambda s: np.mean([(s[j] > v).mean() for v in s[~j]]); a, c = np.quantile(b[~j], .95), np.quantile(f[~j], .95); n = j.sum(); e = lambda p, n: np.sqrt(max(p * (1 - p), .001) / max(n, 1)); x, y = b[j] > a, f[j] > c; q = x[~y].mean() if (~y).any() else np.nan
    print(f"   right order of a jump and a true step: broken lines {auc(b):.3f}, our test {auc(f):.3f}\n   at .05 false alarms: broken lines find {x.mean():.3f} +- {e(x.mean(), n):.3f}, our test {y.mean():.3f} +- {e(y.mean(), n):.3f}; of the {(~y).sum()} jumps our test lets pass broken lines find {q:.3f} +- {e(q, (~y).sum()):.3f}\n   how often a step is called a jump by broken lines {(b > a).mean():.3f}, right in {j[b > a].mean():.3f}; by our test right in {j[f > c].mean():.3f}"); return k
if __name__ == "__main__":
    A = sys.argv; D, E = A[2:4]; X, g = load(D); h, w = X.shape[:2]
    if A[1] == "prep":
        I = np.memmap(f"{D}/pic{E}.u8", "u1", "r", shape=(h * 8, w * 8)); np.concatenate([np.rint(np.asarray(I[:, c * 8:(c + 512) * 8], "f4").reshape(h, 8, -1, 8).mean((1, 3))).astype("u1") for c in range(0, w, 512)], 1).tofile(D + "/s.ct.u8"); g.astype("u1").tofile(D + "/s.g.u8"); ((X + .5) / 2).astype("f4").tofile(D + "/s.xyz.f4"); open(D + "/s.txt", "w").write(f"{h} {w} 0 0 4.0\n"); raise SystemExit
    from flatjudge import *
    if A[1] == "steps":
        LN, PUB, UMB, MP, C0 = A[4], A[5], A[6], A[7], int(A[8]); G = Ground(D, UMB); F = fibstep(D, G); M = json.load(open(MP)); M = np.array(M["PHerc0139"]["20250728140407"]["20261223220525"]); P = Pub(PUB, G, M); Z = dict(np.load(LN)); L = [Z["P"][a:b] for a, b, k in zip(Z["off"], Z["off"][1:], Z["good"]) if k]; L = [p[np.argsort(p[:, 0]), :2].T for p in L]; T = turns(X, G); r, c = np.mgrid[0:h:4, 0:w:4]; N = P.say(X[r, c].reshape(-1, 3).astype("f8"), G, -1).reshape(r.shape); q = np.rint(N + T[r, c]); O = []; X0 = np.array([l[0][0] for l in L]); X1 = np.array([l[0][-1] for l in L])
        for at in (0, 24):
            for j in range((C0 - PI // 2 - at) // PI + 1, (w - PI) // PI):
                for s in F.row((at, j)):
                    if s[0]: continue
                    v, u = PI // 2 + at + int(s[1]) * PI, PI // 2 + at + int(s[2]) * PI
                    if u < C0 or u + PI >= w: continue
                    a, b = q[max(v - 32, 0) // 4:(v + 32) // 4, u // 4], q[max(v - 32, 0) // 4:(v + 32) // 4, (u + PI) // 4]; k = np.isfinite(a) & np.isfinite(b); ch = (a != b)[k].mean() if k.sum() > 9 else np.nan; i = np.flatnonzero((X0 <= (u + PI) * 8) & (X1 >= u * 8)); O.append([ch, word([L[n] for n in i], u * 8, (u + PI) * 8, (v - 32) * 8, (v + 32) * 8), s[6] - np.nanmax(s[7:9]), s[3], v, u])
        O = np.array(O); np.save(D + "/steps.npy", O); k = np.isfinite(O[:, 0]) & ((O[:, 0] < .1) | (O[:, 0] > .7)); print(f"{len(O)} steps, the published windings tell on {np.isfinite(O[:, 0]).sum()}, clearly on {k.sum()}"); compare("real steps", O[k, 0] > .7, O[k, 1], O[k, 2]); m = k & (O[:, 3] >= 2); compare("on followed ground", O[m, 0] > .7, O[m, 1], O[m, 2])
    else:
        R, WT, UMB, C0 = A[4], A[5], A[6], int(A[7]); n = int(A[8]) if len(A) > 8 else 400; G = Ground(D, UMB); F = fibstep(D, G); import torch; torch.set_num_threads(4); sys.path.insert(0, R); from atlas_fiber import model as MO; import flatlines as FL; net = MO.load(WT, "cpu"); I = np.memmap(f"{D}/pic{E}.u8", "u1", "r", shape=(h * 8, w * 8)); rr = np.random.default_rng(3); O = []; todo = rr.permutation([(at, j) for at in (0, 12, 24, 36) for j in range((C0 - 24 - at) // PI + 2, (w - 3 * PI) // PI)]); kind = 0
        def lines(p):
            x = MO.normalize(p); q = MO.unpack(MO.tensor_fields(net, torch.from_numpy(x)[None, None], 1)[0].numpy(), p > 0); N = np.stack([q[k] for k in ("center", "ribbon", "width", "angle", "gap")]); V = FL.ridge(N, 0, p.shape[1]); V = V[np.lexsort((V[:, 1], V[:, 0]))]; return [a[:, :2].T for a, st in FL.lines(V, len(p)) if len(a) >= FL.LEN and st.mean() >= FL.Q and st.max() >= FL.PK and np.median(a[:, 2]) >= FL.WID]
        for at, j in todo:
            S = [s for s in F.row((int(at), int(j))) if s[0] == 0 and s[3] >= 2 and np.isfinite(s[6:11]).all()]
            for i in rr.permutation(len(S))[:2]:
                s = S[i]; v, u = PI // 2 + int(at) + int(s[1]) * PI, PI // 2 + int(at) + int(s[2]) * PI; d = (0, 1, 0, -1)[kind % 4]; b = F.IX[v // 8, (u + PI) // 8]; vv, uu = v, u + PI
                if d: t = F.TR.query(np.r_[F.P[b], (F.T[b] + d) * 200.])[1]; vv, uu = F.py[t] * 8 + 4, F.px_[t] * 8 + 4
                if min(v, vv) < 48 or max(v, vv) > h - 48 or uu + 48 > w or uu < 24 or u < 48: continue
                p = np.concatenate([I[(v - 48) * 8:(v + 48) * 8, (u - 48) * 8:(u + 24) * 8], I[(vv - 48) * 8:(vv + 48) * 8, (uu - 24) * 8:(uu + 48) * 8]], 1); a = 6 + {0: 0, 1: 1, -1: 2}[d]; o = {0: (7, 8), 1: (9, 6), -1: (6, 10)}[d]; O.append([d != 0, word(lines(np.array(p)), 48 * 8, 96 * 8, 16 * 8, 80 * 8), s[a] - max(s[k] for k in o), s[3], v, u]); kind += 1
            if len(O) >= 2 * n: break
            if len(O) % 100 < 2: print(len(O), flush=True)
        O = np.array(O, "f8"); np.save(D + "/made.npy", O); compare("made-up jumps", O[:, 0] > 0, O[:, 1], O[:, 2])
