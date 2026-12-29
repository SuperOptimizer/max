"""views.py OUT ALL [--shifts 0,1,-1,2,-2] [--save FOLDER [VIEWS]]      what turned, mirrored and depth-shifted readings of one small net are worth on the slab bench: OUT its slabs (tools/flat/bench.py), ALL the folder of `flat2d read --sheet 3 --views 8 --shift ..`. Logits summed. --save: the mean of the first 8 views (or VIEWS: 4 are the flips) of the unmoved surface as FOLDER/UNIT.map for tools/flat/blend.py (the middle half; 1 round it). The errors over the scrolls no small net has seen; 0306B, 0343 (hand labels) and 1451 (a net's strokes) apart."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import blend
def main():
    a = sys.argv[1:]; out, d = a[:2]
    if "--save" in a:
        o = a[a.index("--save") + 1]; os.makedirs(o, exist_ok=True); v = int(a[a.index("--save") + 2]) if len(a) > a.index("--save") + 2 and a[a.index("--save") + 2].isdigit() else 8; s = len((a[a.index("--shifts") + 1] if "--shifts" in a else "0,1,-1,2,-2").split(","))
        for f in os.listdir(d):
            k = os.path.getsize(f"{out}/{f[:-4]}.lab") // 65536; x = blend.lo(np.fromfile(f"{d}/{f}", "u1").reshape(s, -1, k, 128, 128)[0][:v]).mean(0); m = np.ones((k, 256, 256), "u1"); m[:, 64:192, 64:192] = np.rint(1 + 254 / (1 + np.exp(-x))); m.tofile(f"{o}/{f}")
        return
    S = [float(v) for v in (a[a.index("--shifts") + 1] if "--shifts" in a else "0,1,-1,2,-2").split(",")]; q = np.s_[:, 64:192, 64:192]; U = [n for n in json.load(open(blend.B + "/units.json")) if os.path.exists(f"{d}/{n}.map") and n not in blend.SEEN]; R = {}; i = S.index
    W = {"as it is": [(0, 0)], "4 views (flips)": [(0, v) for v in range(4)], "8 views (and turns)": [(0, v) for v in range(8)]} | {f"moved by {s:+.0f}": [(i(s), 0)] for s in S if s} | {"0 and 1 either way": [(i(s), 0) for s in S if abs(s) < 1.5], "0, 1 and 2 either way": [(k, 0) for k in range(len(S))], "4 views, 1 either way": [(i(s), v) for s in S if abs(s) < 1.5 for v in range(4)], "8 views, 1 either way": [(i(s), v) for s in S if abs(s) < 1.5 for v in range(8)], "8 views, 2 either way": [(k, v) for k in range(len(S)) for v in range(8)], "best shift a slab, 8 views": None}
    for n in U:
        L = np.fromfile(f"{out}/{n}.lab", "u1").reshape(-1, 256, 256)[q]; ok = L > 0
        for x in ("v3", "v4", "st"): ok &= np.fromfile(f"{out}/{n}.{x}.map", "u1").reshape(-1, 256, 256)[q] > 0
        X = blend.lo(np.fromfile(f"{d}/{n}.map", "u1").reshape(len(S), -1, len(L), 128, 128)); l = L[ok] == 2
        for k, w in W.items():
            if w is None:   # the shift whose answers are the surest (the widest spread of its logits) in each slab
                Z = X.mean(1); b = Z.std((2, 3)).argmax(0); x = np.take_along_axis(Z, b[None, :, None, None], 0)[0]
            else: x = np.mean([X[s, v] for s, v in w], 0)
            R[k, n] = blend.auc(x[ok], l)
    F = [n for n in U if n not in blend.APART]; print("way".ljust(28) + " passes  AUC    blank | AUC less as it is | blank less as it is | " + " ".join(n.rjust(6) for n in U))
    e = lambda v: f"{np.mean(v):+.4f} +- {np.std(v, ddof=1) / len(v) ** .5:.4f}, {sum(x > 0 for x in v)} of {len(v)}"
    for k, w in W.items(): print(k.ljust(28) + f" {len(w) if w else 40:5d} {np.mean([R[k, n][0] for n in F]):.4f} {100 * np.mean([R[k, n][1] for n in F]):5.1f} | {e([R[k, n][0] - R['as it is', n][0] for n in F])} | {e([100 * (R[k, n][1] - R['as it is', n][1]) for n in F])} | " + " ".join(f"{R[k, n][0]:6.3f}" for n in U))
main()
