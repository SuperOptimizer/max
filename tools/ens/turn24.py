"""turn24.py OUT.bin SCROLLS.txt: what src/turn24.c wrote, by scroll: how like the first answer is each view's (r over papyrus, mean difference, cells over .5), and how well each tells the label's ink from its blank (AUC; its gain over the first view with an error from drawing windows afresh)"""
import sys, numpy as np
b = open(sys.argv[1], "rb").read(); NA, NB = np.frombuffer(b, "<i4", 2); R = np.frombuffer(b, np.dtype([("m", "<f4", 9), ("h", "<u4", (2, NB))]), offset=8); R = R[:len(R) // NA * NA].reshape(-1, NA); S = [l.strip() for l in open(sys.argv[2])][:len(R)]
PM = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]; G = NA - 8 - 57
N = ["as it is"] + ["moved %.3f mm" % (v * .0024) for v in (2, 4, 8, 16, 32, 64)] + ["moved by lot"] * 3 + ["axis %s%s" % ("zyx"[[p[0], p[1], p[2]].index(0)], " turned %d" % i) for i in range(1, 48) for p in [PM[i // 8]]] + ["grey x 1.5", "grey / 1.5", "grey + .3", "grey - .3", "curve +.15", "curve -.15", "blur 3 um", "blur 6.5 um", "blur 10 um", "blur 3, noise .2", "blur 3, noise .4"][:G] + ["all by lot"] * 4 + ["MEAN of the moves", "MEAN of 16 (axis kept)", "MEAN of 48", "MEAN of the greys"]
def auc(h): h = h.astype(float); i, o = h[1], h[0]; return ((i * (np.cumsum(o) - o / 2)).sum() / max(i.sum() * o.sum(), 1))
rng = np.random.default_rng(0)
for s in dict.fromkeys(S):
    Q = R[[i for i, x in enumerate(S) if x == s]]; n = len(Q); H = Q["h"].astype(float); M = Q["m"].astype(float); a0 = auc(H[:, 0].sum(0)); I = [rng.integers(0, n, n) for _ in range(200)]
    def line(name, V):
        m = M[:, V].sum((0, 1)); r = (m[5] - m[1] * m[2] / m[0]) / np.sqrt(max((m[3] - m[1] ** 2 / m[0]) * (m[4] - m[2] ** 2 / m[0]), 1e-9)); g = lambda i: np.mean([auc(H[i, v].sum(0)) - auc(H[i, 0].sum(0)) for v in V]); e = np.std([g(i) for i in I]) if len(V) < 9 else np.std([g(i) for i in I[:40]])
        print(f"  {name:28s} r {r:.4f}  |diff| {m[6] / m[0]:.4f}  mean {m[2] / m[0]:.4f}  over .5 {100 * m[8] / m[0]:.2f} %  AUC {np.mean([auc(H[:, v].sum(0)) for v in V]):.4f} ({g(np.arange(n)):+.4f} +- {e:.4f})")
    print(f"{s}: {n} windows, ink cells {H[:, 0, 1].sum():.0f}, blank {H[:, 0, 0].sum():.0f}, AUC as it is {a0:.4f}"); line("as it is", [0])
    for v in range(1, 7): line(N[v], [v])
    line("moved by lot (3)", [7, 8, 9]); line("15 turns, axis kept", list(range(10, 25))); line("16 turns, axis to y", [9 + i for i in range(1, 48) if N[9 + i][5] == "y"]); line("16 turns, axis to x", [9 + i for i in range(1, 48) if N[9 + i][5] == "x"])
    for v in range(57, 57 + G): line(N[v], [v])
    line("all by lot (4)", list(range(57 + G, 61 + G)))
    for v in range(61 + G, NA): line(N[v], [v])
