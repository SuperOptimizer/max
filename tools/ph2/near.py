"""near.py LIST BOXES [SPARES]: the windows of a list for src/first24.c that lie within 2.5 mm of a held-out box, by the trainer's own rule (clear_of there: the window's cube in the scan's voxels, and in its labels'). Prints them by scan; with SPARES (a list of the same form)
LIST is written anew, each such window's place taken by the next clear one of SPARES that LIST does not hold. Exit 1 if LIST still holds one. The trainer refuses such a list as a whole; this finds all of them before a start (clear.py leaves such windows out of a mix; arm2.sh asks this before every start)."""
import collections, sys, numpy as np
def rd(f): return [l.rstrip("\n") for l in open(f) if l.strip()]
def boxes(f):
    B = []
    for l in open(f):
        t = l.split()
        if not t or t[0][0] == "#": continue
        if len(t) == 8: B.append((np.array(t[:6], float), float(t[6]), t[7]))
        elif len(t) != 6: raise SystemExit("a box wants 6 numbers, or 6, um and a name: " + l)
    return B
def near(l, B):
    t = l.split(); o = np.array(t[:3], float); d = float(t[3]); r = []
    r.append((t[4], o, o + d))
    if len(t) == 20:
        A = np.array(t[8:], float).reshape(3, 4); p = A[:, :3] * o; q = p + A[:, :3] * d; r.append((t[7], A[:, 3] + np.minimum(p, q).sum(1), A[:, 3] + np.maximum(p, q).sum(1)))
    return next((n for b, um, n in B for h, lo, hi in r if n in h and (lo < b[3:] + 2500 / um).all() and (hi > b[:3] - 2500 / um).all()), None)
if __name__ == "__main__":
    L, B = rd(sys.argv[1]), boxes(sys.argv[2]); bad = {i: n for i, l in enumerate(L) if (n := near(l, B))}; print(len(L), "windows,", len(bad), "within 2.5 mm of a held-out box", dict(collections.Counter(bad.values())))
    if len(sys.argv) > 3 and bad:
        have = set(L); S = iter(l for l in rd(sys.argv[3]) if l not in have and not near(l, B)); n = 0
        for i in bad:
            s = next(S, None)
            if s is None: break
            L[i] = s; n += 1
        L = [l for i, l in enumerate(L) if not near(l, B)]; open(sys.argv[1], "w", newline="\n").write("\n".join(L) + "\n"); print(n, "taken from the spares;", len(L), "windows now"); bad = {}
    sys.exit(bool(bad))
