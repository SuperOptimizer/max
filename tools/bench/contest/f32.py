"""f32.py DIR_REF DIR...: each arm's tiles against the f32 ones by the rule (wsmtilecmp.py's measure), with the three worst tiles named"""
import sys, os, numpy as np
R = sys.argv[1]; N = 96 ** 3
def rd(p): r = np.fromfile(p, np.uint8); return r[:2 * N].view(np.int16) / 2048., r[2 * N:3 * N] / 255., r[3 * N:4 * N] > 0
for B in sys.argv[2:]:
    o = []
    for f in sorted(q for q in os.listdir(R) if q.endswith(".bin")):
        p, b, g = rd(f"{R}/{f}"); q, _, _ = rd(f"{B}/{f}"); m = g & (b > .35)
        if m.sum() < 1000: continue
        p1, q1 = p[m], q[m]; o.append((min((lambda d: ((abs(d - np.median(d)) > .5).mean(), np.median(abs(d - np.median(d)))))(p1 - s * q1) for s in (1, -1)), f))
    a = np.array([v[0] for v in o]); w = np.argsort(-a[:, 0])[:3]; print(f"{os.path.basename(B)} against {os.path.basename(R)}: {len(a)} tiles, over half a turn off {100 * a[:, 0].mean():.3f} %, without the worst tile {100 * np.delete(a[:, 0], w[0]).mean():.3f} %, tiles over 5 %: {(a[:, 0] > .05).sum()}, median {a[:, 1].mean():.4f}; worst: " + ", ".join(f"{o[i][1][1:-4]} {100 * a[i, 0]:.1f} %" for i in w), flush=True)
