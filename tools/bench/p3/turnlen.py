"""turnlen.py NUM.n K0 K1 LAY.npz NUM_i.n ..: is every turn as long at every height (docs/wsm.md, "Is every turn as long at every height?")? NUM.n: the numbers over slabs K0 .. K1 (units.py); then layouts (laysheet.py, leaves.py) each with the numbers it was made with: set to NUM.n's by the commonest difference. Where along each strip the count passes n on four rays a turn, summed from a turn in the middle; the parts against the middle of all; jumps (docs: they do not come from a lost count). Then each layout with the joint numbers as labels: there a count lost or won shows as a jump by a whole turn, and it is told where and by how much of the patches the numbers differ. A layout of more than three slabs is also read slab by slab, and its links' own lengths at the seams and elsewhere. OUT: NUM-turns.tsv
Env J: directory of K.npz (default J)"""
import sys, os, numpy as np
D = os.environ.get("J", "J"); f, k0, k1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); A = sys.argv[4:]; C = 18.724e-4; base = np.fromfile(f, "i4"); nk = {k: os.path.getsize(f"{D}/{k}.n") // 4 for k in range(k0, k1 + 1)}; at = dict(zip(range(k0, k1 + 2), np.cumsum([0] + [nk[k] for k in range(k0, k1 + 1)]))); assert at[k1 + 1] == len(base), (at, len(base))
def rays(T, u):   # u where the count passes q/4: middle, spread, how many
    q = np.rint(T * 4).astype(int); g = abs(T * 4 - q) < .12; q, u = q[g], u[g]; o = np.lexsort((u, q)); q, u = q[o], u[o]; v, i, n = np.unique(q, return_index=True, return_counts=True); m = u[i + n // 2]; s = u[i + (n * 3) // 4] - u[i + n // 4]; k = n >= 40; return dict(zip(v[k], zip(m[k], s[k], n[k])))
S = {}; J_ = {}
for a, nf in zip(A[::2], A[1::2]):
    Z = np.load(a); sl = [int(k) for k in Z["slabs"]]; lf = Z["leaf"] == 0; nd = Z["node"][lf]; own = np.fromfile(nf, "i4"); la = Z["at"]; w = np.searchsorted(la, nd, side="right") - 1; b = base[nd - la[w] + np.array([at[k] for k in sl])[w]]; d = b - own[nd]; v, n = np.unique(d, return_counts=True); off = v[n.argmax()]; T = Z["T"][lf] + off; u = Z["U"][lf, 0] * C; nm = f"{sl[0]}..{sl[-1]}"; print(f"{nm}: {len(nd)} patches, numbers as the joint ones but for a constant on {n.max() / n.sum():.3f}, next {np.sort(n / n.sum())[::-1][1:4].round(3)}"); S[nm] = rays(T, u); J_[nm] = (T - own[nd] - off + b, u, d - off, w, sl)
    if len(sl) > 3:
        for i, k in enumerate(sl): S[f"slab {k}"] = rays(T[w == i], u[w == i])
        la_, lb, x, E, U = Z["a"], Z["b"], Z["x"], Z["E"], Z["U"]; g = lf[la_] & lf[lb]; la_, lb = la_[g], lb[g]; e = U[lb] - U[la_] - .5 * np.einsum("ijk,ik->ij", E[la_] + E[lb], x[lb] - x[la_]); e = np.linalg.norm(e, axis=1) / np.maximum(np.linalg.norm(x[lb] - x[la_], axis=1), 1); z = x[la_, 0]; hs = np.array([(11944 + 616 * k) / 2 for k in sl]); sm = np.min([abs(z - h - 32) for h in hs[1:]], 0) < 64
        for n, k in (("within 1.2 mm of a seam between slabs", sm), ("elsewhere", ~sm)): print(f"  links off their own length, {n}: {k.sum()}, middle {np.median(e[k]):.3f}, 90 % {np.quantile(e[k], .9):.3f}")
        print("  by slab, middle and 90 %: " + "; ".join(f"{k} {np.median(e[q]):.3f} {np.quantile(e[q], .9):.3f}" for k, h in zip(sl, hs) for q in [(z >= h) & (z < h + 308)] if q.any()))
def compare(nms, title):
    al = sorted(set.intersection(*[set(S[n]) for n in nms])) if len(nms) < 4 else sorted(q for q in set.union(*[set(S[n]) for n in nms]) if sum(q in S[n] for n in nms) >= 3); full = [q for q in al if all(q in S[n] for n in nms)]
    if not full: print(title, "no common turn"); return
    q0 = max(full, key=lambda q: min(S[n][q][2] for n in nms)); M = np.array([[S[n][q][0] - S[n][q0][0] if q in S[n] else np.nan for q in al] for n in nms]); mid = np.nanmedian(M, 0); d = M - mid; al = np.array(al); ln = np.array([abs(np.interp(q + 2, al, mid) - np.interp(q - 2, al, mid)) for q in al]); ln = np.maximum(ln, 2.); r = d / ln; print(f"{title}: from turn {q0 / 4}, {len(al) / 4:.0f} turns in common; whole length there, cm: " + ", ".join(f"{n} {np.nanmax(m) - np.nanmin(m):.1f}" for n, m in zip(nms, M)))
    out = open(f + "-turns.tsv", "a"); out.write(f"# {title}: running sum from turn {q0 / 4}, cm; then each part less the middle, in lengths of that turn\nturn\tmiddle\t" + "\t".join(nms) + "\n"); [out.write(f"{q / 4}\t{m:.2f}\t" + "\t".join(f"{v:+.2f}" for v in r[:, i]) + "\n") for i, (q, m) in enumerate(zip(al, mid))]
    for lo in range(int(al.min() // 40 * 40), int(al.max()) + 1, 40):
        g = (al >= lo) & (al < lo + 40)
        if g.any(): print(f"  turns {lo // 4:4d} to {lo // 4 + 9:4d}, one is {np.median(ln[g]):5.1f} cm: off the middle, cm: " + " ".join(f"{np.nanmedian(v):+7.2f}" for v in d[:, g]))
    for i, n in enumerate(nms):
        w = [t for t in range(4, len(al) - 12) if al[t + 8] - al[t] == 8]; j = [(al[t] / 4, np.nanmedian(r[i, t + 8:t + 12]) - np.nanmedian(r[i, t - 4:t])) for t in w if np.nansum(np.sign(r[i, t + 8:t + 12] - r[i, t - 4:t]) * (abs(r[i, t + 8:t + 12] - r[i, t - 4:t]) > .5)) in (3, 4, -3, -4)]; last = -99
        for t, s in j:
            if t - last > 3: print(f"  JUMP in {n}: near turn {t}, by {s:+.2f} of a turn"); 
            last = t
open(f + "-turns.tsv", "w").close(); P = [n for n in S if ".." in n and int(n.split("..")[1]) - int(n.split("..")[0]) == 2]; Q_ = [n for n in S if n.startswith("slab ")]
if len(P) > 1: compare(P, "three slabs each by itself")
if len(Q_) > 1: compare(Q_, "the joint strip, slab by slab")
for n, (T, u, d, w, sl) in J_.items():   # own numbers less the joint ones, by turns and slab
    if not (d != 0).any(): continue
    print(f"{n}: joint numbers less its own, by turns: share of the patches")
    for lo in range(int(T.min() // 20 * 20), int(T.max()) + 1, 20):
        g = (T >= lo) & (T < lo + 20)
        if g.sum() > 5000: print(f"  {lo} to {lo + 19}: " + "; ".join(f"slab {k} " + " ".join(f"{x:+d} {c / m.sum():.2f}" for x, c in sorted(zip(*np.unique(d[m], return_counts=True)), key=lambda q: -q[1])[:3] if c > .02 * m.sum()) for i, k in enumerate(sl) for m in [g & (w == i)] if m.sum() > 500))
