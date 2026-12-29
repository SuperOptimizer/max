"""taught.py BOXES RUN=LIST[,LIST ..] ..: has a box been taught? For every box (a line: name, scan's 14 digits, um, z0 y0 x0 z1 y1 x1 in the scan's own voxels) the crops of every RUN whose cube comes within 2.5 mm of it (tools/ph2/near.py's rule), by label set.
A label set that lies on the scan's own grid (a list holds it with the identity) counts for crops of the scroll's other scans too, through their matrices. Unlabelled and blank crops count like any other. A crop on another scan whose labels lie on another grid is not found: the last line names such scans of the same scroll"""
import sys, os, collections, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ph2")); import near
H = os.path.dirname(os.path.abspath(__file__)) + "/../../data/"
B = [l.split() for l in open(sys.argv[1]) if l.strip() and l[0] != "#"]; R = [a.split("=", 1) for a in sys.argv[2:]]; W = []
for r, fs in R:
    for f in fs.split(","): W += [(r, l) for l in open(f) if len(l.split()) > 6 and l[0] != "#"]
for b in B:
    s, um, x = b[1], float(b[2]), np.array(b[3:9], float); own = set(); I = np.eye(3, 4).ravel()
    for r, l in W:
        t = l.split()
        if s in t[4] and len(t) == 20 and np.allclose(np.array(t[8:], float), I, atol=1e-6): own.add(t[7])
    X = [(x, um, s)] + [(x, um, o) for o in own]; C = collections.Counter()
    for r, l in W:
        if near.near(l, X): t = l.split(); C[r, (t[7] if t[7] != "-" else t[5] if len(t) > 5 else "-").replace("/0", "").split("/")[-1][:60] if len(t) > 7 else "map"] += 1
    print(b[0], s, "own grids:", len(own), "| CLEAN" if not C else "| TAUGHT " + "; ".join("%s %s %d" % (*k, v) for k, v in sorted(C.items(), key=lambda q: -q[1])[:14]), "| crops by run", {r: sum(v for k, v in C.items() if k[0] == r) for r, _ in R})
