"""blind.py OUT N SEED NAME=DIRA,DIRB [NAME=..]: the same places of a strip on two sets of ink maps (ink.py's parquet files of the same names), side by side in an order by lot, without a word on the picture: OUT/NAME-K-{mean,st}.png, and the key in OUT/key.tsv, to be opened after the judgement.
Places: N a strip, blocks of up to 2 x 3 neighbouring pieces; the ones with most writing by the mean of A and B alike (the area over .5 in pieces where it is 3 to 25 %), at least two blocks apart. Both halves in one grey: p .1 and less white, .9 and more black; 9.4 um a pixel. mean: Reader V3, Reader V4 and Studio; st: Studio alone.
OUT/numbers.txt: how the two differ on everything both have read: r, the area over .5, and the step from pixel to pixel at the lines every 192 pixels where windows of 256 meet, against the lines between"""
import glob, os, sys
import numpy as np, pyarrow.parquet as pq
from PIL import Image
P = 640
def load(d, F):
    o = {}
    for f in F:
        for r in pq.read_table(f"{d}/{f}", columns=["id", "top", "left", "height", "width", "v3_core", "v4_core", "st_core"]).to_pylist(): o[r["top"], r["left"]] = {k: np.frombuffer(r[k + "_core"], "u1").reshape(r["height"], r["width"]) for k in ("v3", "v4", "st")}
    return o
mean = lambda q: np.where(np.min(list(q.values()), 0) > 0, np.mean(list(q.values()), 0), 0)
def grey(a): p = (a.astype("f4") - 1) / 254; return np.where(a > 0, 255 * (1 - np.clip((p - .1) / .8, 0, 1)), 190).astype("u1")
def main(out, n, seed, *S):
    os.makedirs(out, exist_ok=True); g = np.random.default_rng(int(seed)); key = open(out + "/key.tsv", "w"); num = open(out + "/numbers.txt", "w")
    for s in S:
        name, d = s.split("=", 1); a, b = d.split(","); F = sorted({os.path.basename(f) for f in glob.glob(a + "/*.parquet")} & {os.path.basename(f) for f in glob.glob(b + "/*.parquet")}); A, B = load(a, F), load(b, F); K = sorted(set(A) & set(B)); W = {}
        for k in K: m = (mean(A[k]) + mean(B[k])) / 2; q = (m > 127).sum() / max((m > 0).sum(), 1); W[k] = (m > 127).sum() if .03 < q < .25 and (m > 0).mean() > .5 else 0
        C = []
        for y, x in K: L = [(y + i * P, x + j * P) for i in (0, 1) for j in (0, 1, 2)]; L = [k for k in L if k in W]; C.append((sum(W[k] for k in L) * (len(L) >= 2), (y, x), L))
        T = []
        for w, k, L in sorted(C, reverse=True):
            if w > 0 and len(T) < int(n) and all(abs(k[0] - t[0][0]) > 2 * P or abs(k[1] - t[0][1]) > 4 * P for t in T): T.append((k, L))
        for i, (k, L) in enumerate(T):
            side = int(g.integers(2)); key.write(f"{name}-{i}\t{'AB'[side]} left\t{k}\n")
            for w in ("mean", "st"):
                H = []
                for M in ((A, B), (B, A))[side]:
                    V = np.zeros((max(t[0] for t in L) - k[0] + P, max(t[1] for t in L) - k[1] + P), "f4")
                    for t in L: v = mean(M[t]) if w == "mean" else M[t]["st"]; V[t[0] - k[0]:, t[1] - k[1]:][:v.shape[0], :v.shape[1]] = v[:V.shape[0] - t[0] + k[0], :V.shape[1] - t[1] + k[1]]
                    H.append(grey(V)[:, ::-1])
                Image.fromarray(np.concatenate([H[0], np.zeros((H[0].shape[0], 24), "u1"), H[1]], 1)).save(f"{out}/{name}-{i}-{w}.png")
        for w in ("v3", "v4", "st", "mean"):
            x = np.concatenate([(mean(A[k]) if w == "mean" else A[k][w]).ravel() for k in K]).astype("f4"); y = np.concatenate([(mean(B[k]) if w == "mean" else B[k][w]).ravel() for k in K]).astype("f4"); j = (x > 0) & (y > 0); print(name, w, f"{len(K)} pieces, {j.sum() * 9.362e-4 ** 2:.0f} cm2: r {np.corrcoef(x[j], y[j])[0, 1]:.4f}; over .5: A {(x[j] > 127.5).mean() * 100:.2f} %, B {(y[j] > 127.5).mean() * 100:.2f} %; bytes equal {(x[j] == y[j]).mean():.4f}", file=num)
        for t, M in (("A", A), ("B", B)):
            D = np.zeros(P); N = np.zeros(P)
            for k in K: v = M[k]["st"].astype("f4"); d = np.abs(np.diff(v, axis=1)); o = (v[:, 1:] > 0) & (v[:, :-1] > 0); D[:d.shape[1]] += (d * o).sum(0)[:P]; N[:d.shape[1]] += o.sum(0)[:P]
            e = D / np.maximum(N, 1); i = np.argsort(-e)[:6]; print(name, t, "Studio, step from pixel to pixel, grey of 254: median", round(float(np.median(e[N > 0])), 2), "; largest at columns", [(int(c), round(float(e[c]), 2)) for c in sorted(i)], file=num)
if __name__ == "__main__": main(*sys.argv[1:])
