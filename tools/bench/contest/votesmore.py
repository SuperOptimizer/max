"""votesmore.py J U.n K ..: of the net's own links to the next sheet, the share by weight that asks for a turn more, and for a turn less, than the count U.n gives (quirks.py's first line, without a laid strip): J the solves' files of the slabs K, slab by slab too. Much more "more" than "less": the count leaves sheets out"""
import sys, numpy as np
AV, sys.argv = sys.argv, sys.argv[:1]; sys.path.insert(0, "/root/max/tools/bench/p3")
import joinslabs as J
D, UN = AV[1:3]; ks = sorted(int(k) for k in AV[3:]); E, S, at, ne = J.joined(D, ks); c = np.fromfile(UN, "i4"); assert len(c) == at[len(ks)], (len(c), at[len(ks)]); b = c[E["b"]] - c[E["a"]] - E["k"]; w = E["w"].astype("f8"); net = J.net(E, S); al = net == 0; s = np.sign(net) * b; o = np.searchsorted(at, E["a"], "right") - 1
f = lambda m, q: w[m & q].sum() / max(w[q].sum(), 1); n = ~al
print(f"{D}: along a sheet missed {f(b != 0, al):.4f}, to the next {f(b != 0, n):.4f}; a turn more than the count {f(s < 0, n):.4f}, a turn less {f(s > 0, n):.4f}; more, by slab", " ".join(f"{k}:{f(s < 0, n & (o == i)):.2f}" for i, k in enumerate(ks)), flush=True)
