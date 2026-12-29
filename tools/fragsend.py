"""fragsend.py NAME SCAN.zarr UM VOL.zarr RAWTABLE.tsv ORDERS.tsv HOLDOUT.tsv OUTDIR NOTE: a fragment's stretched soft volume (softmap.py) made ready for the training machine: OUTDIR/NAME.zarr (moved there), its -c8 made from it, holdout-NAME.tsv (level-0 voxels, spaces), item-NAME.tsv (ten columns; ink: p over .5 after
stretching), sheets-NAME.tsv (per sheet the raw mean's figures and how its order was decided). Prints cm2, voxels, cells of 128^3 with 1/200 or more known on the face, and what lies in the hold-out boxes."""
import glob, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from numcodecs import Zstd
N, SC, UM, V, TB, OR, HO, O, NOTE = sys.argv[1:10]; UM = float(UM); B = 128; D = f"{O}/{N}.zarr"; X = [list(map(int, l.split()[:6])) for l in open(HO) if l.strip() and l[0] != "#"]
def one(k):
    a = np.frombuffer(Zstd().decode(open(f"{D}/{k}", "rb").read()), np.uint8).reshape((B,) * 3); f = (a > 0) & (a != 2); i = a > 128; o = np.array([int(v) for v in k.split(".")]) * B; h = []
    for b in X: s = tuple(slice(max(b[j] - o[j], 0), max(min(b[j + 3] - o[j], B), 0)) for j in range(3)); h += [int(f[s].sum()), int(i[s].sum())]
    return k, a.reshape(16, 8, 16, 8, 16, 8).max((1, 3, 5)), [int(f.sum()), int(i.sum()), int((a == 2).sum()), int(f.sum() * 200 >= a.size), int((a > 0).sum() * 200 >= a.size), int((i.sum() > 0))] + h
if __name__ == "__main__":
    os.makedirs(O, exist_ok=True); os.replace(V, D); c = f"{O}/{N}-c8.zarr"; os.makedirs(c); m = json.load(open(D + "/.zarray")); m["shape"] = [(s + 7) // 8 for s in m["shape"]]; json.dump(m, open(c + "/.zarray", "w")); C = {}; T = 0
    with ProcessPoolExecutor(int(os.environ.get("JOBS", "8"))) as e:
        for k, s, t in e.map(one, [f for f in os.listdir(D) if f[0] != "."], chunksize=8): T = T + np.array(t); k = [int(v) for v in k.split(".")]; C.setdefault(tuple(v // 8 for v in k), np.zeros((B,) * 3, np.uint8))[tuple(slice(16 * (v % 8), 16 * (v % 8) + 16) for v in k)] = s
    for k, v in C.items(): open(f"{c}/%d.%d.%d" % k, "wb").write(Zstd(5).encode(v.tobytes()))
    q = UM ** 2 / 4e8; ink, bl = T[1] * q, (T[0] - T[1]) * q; open(f"{O}/holdout-{N}.tsv", "w", newline="\n").write("".join(" ".join(map(str, b)) + "\n" for b in X))
    open(f"{O}/item-{N}.tsv", "w", newline="\n").write("\t".join([N, f"/root/lab/ct/{SC}/0", "-", "-", f"/root/lab/data/holdout-{N}.tsv", "1", f"{UM:g}", f"SOFT scroll:{N} {SC[:14]} {NOTE}; ink {ink:.2f} blank {bl:.2f} cm2, {T[3]} cells", f"/root/lab/set2/{N}.zarr,/root/lab/set2/{N}-c8.zarr", "1"]) + "\n")
    H = {l.split("\t")[0]: l.split("\t") for l in open(OR).read().split("\n")[1:] if l}; L = open(TB).read().rstrip("\n").split("\n"); S = [L[0] + "\thow_order\tdepth\trows_fwd\trows_rev"] + ["\t".join([l, *[H[l.split("\t")[0]][j] for j in (2, 3, 5, 6)]]) for l in L[1:]] + ["\t".join([k, "unknown", h[4], *["-"] * (L[0].count("\t") - 2), h[2], h[3], h[5], h[6]]) for k, h in H.items() if h[1] == "unknown"]
    open(f"{O}/sheets-{N}.tsv", "w", newline="\n").write("\n".join(S) + "\n"); print(f"{N}: face {T[0]} voxels, {T[0] * q:.1f} cm2; ink {ink:.2f}, blank {bl:.2f} cm2; by place {T[2]}; cells {T[3]} on the face, {T[4]} with any label, {T[5]} with ink")
    for i, b in enumerate(X): print("hold-out", b, "face %.2f cm2, of it ink %.3f" % (T[6 + 2 * i] * q, T[7 + 2 * i] * q))
