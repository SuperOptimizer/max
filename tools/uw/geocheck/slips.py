"""slips.py: where the turn count slips. Neighbouring blocks of three slabs (tools/bench/p3/rollpieces.py) both number the two slabs they share; where the numbers' difference is not the pair's commonest one, the count differs, by whole regions of sheet. A region's border falls into pieces: on some the one solve breaks the links between the patches, on the others the other one. So a slip that both solves need somewhere lies for the one along these pieces, for the other along those, and the region is what lies between. Counting the sheets in the scan across a piece says whether the solve that broke the links there was right.
  borders J OUT       J: a folder of kept solves (K.tar.zst, or unpacked K.g, K.npz, K.geo.npz, K.num.npz, below J or J/x). OUT.npy, OUT.json
  place OUT DIR       DIR: that scroll's strip as geocheck.py prep and geo leave it: turn, column and row. OUT.tsv, the longest effect first
  points J OUT N      up to 16 places spread over each line of over 100 mm of the N largest regions: OUT.npy (then place)"""
import sys, os, json, glob, subprocess, shutil, numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree, breadth_first_order
LK = [("a", "i4"), ("b", "i4"), ("k", "i4"), ("w", "f4")]; CM = 2 * 9.362e-4
COL = "z y x solve_a solve_b turns_off mm_along_the_sheet mm2_between_turns area_cm2 behind_cm2 votes_broken third_says_a third_says_b region broken_by".split()   # third_says: the share of the piece on which a third solve steps as a, as b; votes: the weight of the links broken
def slab(J, k):   # one slab: what is needed of it, small
    d = f"{J}/x{k}"; t = f"{J}/{k}.tar.zst"; own = os.path.exists(t)
    if own: os.makedirs(d, exist_ok=True); subprocess.run(["tar", "-I", "zstd", "-xf", os.path.abspath(t), "-C", d, "--wildcards"] + [f"Jw*/{k}.{e}" for e in ("g", "npz", "geo.npz", "num.npz")], check=True)
    p = next(iter(glob.glob(f"{d}/*/{k}.g") + glob.glob(f"{J}/{k}.g")))[:-2]; f = open(p + ".g", "rb"); n, m = map(int, f.readline().split()[1:]); f.seek(4 * n, 1); e = np.fromfile(f, LK, m); f.close(); z = np.load(p + ".geo.npz"); r = np.load(p + ".npz"); u = np.load(p + ".num.npz"); c = np.zeros((n, 3), "f4"); q = min(n, len(z["c"])); ok = np.zeros(n, bool); ok[:q] = z["faces"][:q] > 0; c[:q] = z["c"][:q]
    g = ok[e["a"]] & ok[e["b"]]; g[g] = (abs(c[e["a"][g]] - c[e["b"][g]]) < 40).all(1); S = dict(n=n, c=c, ok=ok, area=r["area"].sum(0).astype("f4")[:n], e=e[g], sh=[r[x] for x in ("oa", "ob", "ok", "oc")] if "oa" in r.files else None, num={int(s): u["num"][u["at"][i]:u["at"][i + 1]] for i, s in enumerate(u["slabs"])})
    if own: shutil.rmtree(d)
    return S
KEEP = [0]
def spread(m, n):   # n places of a line as far from one another as can be, the middle one first
    m = m[np.unique(np.floor(m / 5).astype(int), axis=0, return_index=True)[1]]; i = [int(np.linalg.norm(m - np.median(m, 0), axis=1).argmin())]; d = np.linalg.norm(m - m[i[0]], axis=1)
    while len(i) < n and d.max() > 25: i.append(int(d.argmax())); d = np.minimum(d, np.linalg.norm(m - m[i[-1]], axis=1))
    return m[i]
def pair(s, A, B, more):   # slabs s (A) and s + 1 (B), numbered by blocks s and s + 1; more: blocks s - 1 (for slab s) and s + 2 (for slab s + 1)
    n = A["n"]; cat = lambda x, y: np.concatenate([x, y]); e, f = A["e"], B["e"]; a, b, k, w = cat(e["a"], f["a"] + n), cat(e["b"], f["b"] + n), cat(e["k"], f["k"]), cat(e["w"], f["w"])
    if A["sh"] is not None: oa, ob, ok, oc = A["sh"]; g = (oc >= 8) & A["ok"][np.minimum(oa, n - 1)] & B["ok"][np.minimum(ob, B["n"] - 1)]; a, b, k, w = cat(a, oa[g]), cat(b, ob[g] + n), cat(k, ok[g]), cat(w, oc[g])
    N1 = cat(A["num"][s], more["n1"]); N2 = cat(more["n2"], B["num"][s + 1]); T = cat(more["t1"], more["t2"]) if more["t1"] is not None or more["t2"] is not None else None; c, ar, ok = cat(A["c"], B["c"]), cat(A["area"], B["area"]).astype("f8"), cat(A["ok"], B["ok"]); d = N2 - N1; v, i = np.unique(d[ok], return_inverse=True); m = v[np.bincount(i, ar[ok]).argmax()]; d = d - m; M = len(d)
    same = d[a] == d[b]; nr, R = connected_components(csr_matrix((np.ones(same.sum(), "u1"), (a[same], b[same])), (M, M)), False); area = np.bincount(R, ar * ok, nr); dr = np.zeros(nr, "i8"); dr[R] = d; tot = float((ar * ok).sum()); off = float((ar * ok)[d != 0].sum())
    x = ~same; a, b, k, w = a[x], b[x], k[x], w[x].astype("f8"); p, q = R[a], R[b]; lo, hi = np.minimum(p, q), np.maximum(p, q); u, i = np.unique(lo.astype("i8") * nr + hi, return_inverse=True); W = np.bincount(i, w); ua, ub = (u // nr).astype(int), (u % nr).astype(int); root = int(np.where(dr == 0, area, 0).argmax())
    tr = minimum_spanning_tree(csr_matrix((1 / (W + 1e-9), (ua, ub)), (nr, nr))); tr = tr + tr.T; order, par = breadth_first_order(tr, root, False); beh = area.copy()
    for r in order[::-1]:
        if r != root: beh[par[r]] += beh[r]
    key = {int(x): j for j, x in enumerate(u)}; by = np.argsort(i, kind="stable"); st = np.searchsorted(i[by], np.arange(len(u) + 1)); st1, st2 = N1[b] - N1[a], N2[b] - N2[a]; out = []
    for r in np.argsort(-area):
        if area[r] < .05: break
        if dr[r] == 0 or par[r] < 0: continue
        j = key[int(min(r, par[r])) * nr + int(max(r, par[r]))]; g = by[st[j]:st[j + 1]]; mid = (c[a[g]] + c[b[g]]) / 2; mm, im = np.unique(np.floor(mid * (CM * 10)).astype(int), axis=0, return_inverse=True); im = im.ravel(); q = cKDTree(mm).query_pairs(2.5, output_type="ndarray"); who = np.where(st1[g] != k[g], np.where(st2[g] != k[g], 2, 0), 1)
        for x in (0, 1, 2):   # the pieces, 2.5 mm apart and more, on which solve a, solve b, or both break the links
            on = np.unique(im[who == x])
            if not len(on): continue
            z = np.full(len(mm), -1); z[on] = np.arange(len(on)); e = z[q]; e = e[(e >= 0).all(1)]; np_, l = connected_components(csr_matrix((np.ones(len(e), "u1"), (e[:, 0], e[:, 1])), (len(on), len(on))), False)
            for y in range(np_):
                h = np.flatnonzero((who == x) & (np.where(z[im] >= 0, l[z[im]], -1) == y)); f = g[h]; along = len(np.unique(im[h][k[f] == 0])); btw = len(np.unique(im[h][k[f] != 0]))
                if along + btw < 3 and np_ > 1: continue
                ww = w[f]; t3 = [np.nan, np.nan]; m_ = mid[h]; at = m_[np.linalg.norm(m_ - np.median(m_, 0), axis=1).argmin()]
                if T is not None:
                    u3 = (T[a[f]] > -10 ** 8) & (T[b[f]] > -10 ** 8); s3 = T[b[f]] - T[a[f]]
                    if u3.any(): t3 = [float(ww[u3 & (s3 == S_[f])].sum() / max(ww[u3].sum(), 1e-9)) for S_ in (st1, st2)]
                for at in ([at] if not KEEP[0] else spread(m_, KEEP[0]) if along >= 100 else []): out.append([*(at * 2 + .5), s, s + 1, dr[r] - dr[par[r]], along, btw, area[r], beh[r], ww.sum(), *t3, r, x])
    print(f"blocks {s} and {s + 1}: {off:.0f} of {tot:.0f} cm2 off, {int(((dr != 0) & (area >= .05)).sum())} regions of .05 cm2 and more", flush=True); return out, tot, off
def borders(J, O):
    ks = sorted({int(os.path.basename(f).split(".")[0]) for f in glob.glob(f"{J}/*.tar.zst") + glob.glob(f"{J}/*.num.npz")}); S = {}; out = []; tot = off = 0.; get = lambda k: S.setdefault(k, slab(J, k)) if k in ks else None; none = lambda n: np.full(n, -10 ** 9, "i4")
    for s in ks[:-1]:
        if s + 1 not in ks: continue
        P, A, B, Q = get(s - 1), get(s), get(s + 1), get(s + 2)
        if s not in A["num"] or s + 1 not in A["num"] or s not in B["num"]: continue
        o, t, f = pair(s, A, B, dict(n1=A["num"][s + 1], n2=B["num"][s], t1=P["num"][s] if P and s in P["num"] else none(A["n"]), t2=Q["num"][s + 1] if Q and s + 1 in Q["num"] else none(B["n"]))); out += o; tot += t; off += f; [S.pop(k) for k in list(S) if k < s]
    a = np.array(out, "f8").reshape(-1, len(COL)); a = a[np.lexsort((-a[:, 6] - a[:, 7], a[:, 13], a[:, 3], -a[:, 9]))]; _, i = np.unique(a[:, [3, 13]], axis=0, return_index=True); own = np.sort(a[i, 8])[::-1]; c = np.cumsum(own); r = dict(compared_cm2=tot, off_cm2=off, regions=len(own), pieces=len(a), in_regions_cm2=float(own.sum()), half_of_off_in=int(np.searchsorted(c, off / 2) + 1) if len(c) and c[-1] >= off / 2 else None, tenth_in=int(np.searchsorted(c, off / 10) + 1)); np.save(O + ".npy", a); json.dump(r, open(O + ".json", "w"), indent=1); print("SLIPS", r, flush=True)
def points(J, O, n):
    KEEP[0] = 16; borders(J, O); a = np.load(O + ".npy"); _, i, q = np.unique(a[:, [3, 13]], axis=0, return_index=True, return_inverse=True); top = np.argsort(-a[i, 8])[:int(n)]; a = a[np.isin(q.ravel(), top)]; np.save(O + ".npy", a); os.remove(O + ".json"); print(len(a), "places on the lines of", len(top), "regions")
def place(O, D):   # the strip's node nearest to each border's middle, 60 voxels off at most
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import geocheck as Q; from scipy.spatial import cKDTree; from concurrent.futures import ThreadPoolExecutor; a = np.load(O + ".npy"); h, w = Q.dims(D); X, G, T = Q.layer(D, "xyz.i4", "<i4", (3,)), Q.layer(D, "g.u8"), Q.layer(D, "turn.f4", "<f4"); B = np.full(len(a), 60.); at = np.full((len(a), 2), -1); p = a[:, :3]; near = []; cell = np.unique(np.concatenate([np.floor((p + o) / 64).astype(int) for o in np.ndindex(3, 3, 3)] + [np.floor((p + 60 * (np.array(o) - 1)) / 64).astype(int) for o in np.ndindex(3, 3, 3)]), axis=0); top = cell.max(0) + 2; has = np.zeros(top, bool); cell = cell[(cell >= 0).all(1)]; has[tuple(cell.T)] = True; tr = cKDTree(p)
    def part(c):
        x = np.asarray(X[:, c:c + 4096]); q = np.clip(x >> 10, 0, top - 1); k = has[q[..., 0], q[..., 1], q[..., 2]] & (np.asarray(G[:, c:c + 4096]) > 0); y, u = np.nonzero(k); v = x[y, u] / 16.; tt = np.asarray(T[:, c:c + 4096])[y, u]; keep = []; b = np.full(len(a), 60.); i = np.full((len(a), 2), -1)
        for n, l in enumerate(cKDTree(v).query_ball_point(p, 60)) if len(v) else ():
            if l: r = np.linalg.norm(v[l] - p[n], axis=1); j = l[int(r.argmin())]; b[n] = r.min(); i[n] = y[j], u[j] + c; keep.append((n, v[l], tt[l]))
        near.extend(keep); return b, i
    with ThreadPoolExecutor(min(Q.NT, 6)) as e:
        for b, i in e.map(part, range(0, w, 4096)): m = b < B; B[m], at[m] = b[m], i[m]
    by = {}; [by.setdefault(n, []).append((v, t)) for n, v, t in near]; gap = np.full((len(a), 2), np.nan)   # how far the next turns lie along the sheet's normal, on its two sides: the nearer one, the farther one
    for n, l in by.items():
        v, t = np.concatenate([x[0] for x in l]), np.concatenate([x[1] for x in l]); y, u = at[n]; o = np.asarray(X[y, u]) / 16.; own = v[(abs(t - T[y, u]) < .3) & (np.linalg.norm(v - o, axis=1) < 30)]
        if len(own) < 5: continue
        m = np.linalg.svd(own - own.mean(0), full_matrices=False)[2][2]; d = v - o; e = d @ m; q = (np.linalg.norm(d - e[:, None] * m, axis=1) < 7) & (abs(t - T[y, u]) > .5); gap[n] = np.sort([abs(e[q & (e * z > 0)]).min() if (q & (e * z > 0)).any() else np.nan for z in (1, -1)])
    f = open(O + ".tsv", "w"); f.write("turn\\tcolumn\\trow\\toff_the_strip_voxels\\tnext_turn_voxels\\tfarther_next_turn_voxels\\t".replace("\\t", "\t") + "\t".join(COL) + "\n")
    for n, r in enumerate(a): ok = at[n, 0] >= 0; f.write("\t".join([f"{float(T[at[n, 0], at[n, 1]]):.2f}" if ok else "", str(at[n, 1]) if ok else "", str(at[n, 0]) if ok else "", f"{B[n]:.0f}" if ok else ""] + ["" if np.isnan(z) else f"{z:.0f}" for z in gap[n]] + [f"{x:.0f}" for x in r[:8]] + [f"{x:.2f}" for x in r[8:13]] + [f"{r[13]:.0f}", ("solve_a", "solve_b", "both")[int(r[14])]]) + "\n")
    f.close(); print(f"PLACED {int((at[:, 0] >= 0).sum())} of {len(a)} borders on the strip", flush=True)
if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
