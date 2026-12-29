"""votes0139.py PLACES MAPS S0139 ZONE [--nostos]: the teachers' maps of 0139 made into label canvases (tools/strips.py's form, a mesh node every 4 pixels), for stripseg.py and labels3d.py. PLACES: segplaces.py's folder
(maps, stos); MAPS/om/NAME/{v3,v4,m6,studio}.npz, MAPS/os/NAME/stos.npy as nets.py and stosrun.py wrote them; the canonical map is the published one. Written: ZONE/all/NAME and ZONE/nostudio/NAME (decided without
Studio's map altogether), each with ink.png, vouched.png, code.png, and ZONE/maps/NAME.npz (the four maps, u8, for pictures).
Votes at 0841's cutoffs, layer order reverse, shift 0 (docs/labels.md): R the mean of V3, V4 and m6 over .64, S Studio over .85, T stos over .87 (the greatest of 5 layers), C canonical over .91.
ink: two votes or more, R or S among them; a patch of ink smaller than .02 mm2 is unknown. blank: R under .28, S under .21, T under .5, C under .26, whichever take part. The rest is unknown. Only on the picked tiles.
code.png: the votes over their cutoffs, R 1, S 2, T 4, C 8. Prints cm2, by combination, and what would be lost without T."""
import collections, glob, json, os, sys
import numpy as np, tifffile
from PIL import Image
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from render import surface
I, M, S, Z = sys.argv[1:5]; UM = 9.362; A = (UM * 1e-4) ** 2; CUT = dict(R=.64, S=.85, T=.87, C=.91); LOW = dict(R=.28, S=.21, T=.5, C=.26); BIT = dict(R=1, S=2, T=4, C=8); nostos = "--nostos" in sys.argv
B = collections.defaultdict(list); tot = collections.Counter(); comb = collections.Counter(); seg = {}
for f in glob.glob(I + "/stos/*.npz"): q = np.load(f); B[str(q["segment"])].append((os.path.basename(f)[:-4], (int(q["i0"]) + 8) // 208, (int(q["j0"]) + 8) // 208, int(q["i0"]), int(q["j0"])))
def big(m): L, n = ndi.label(m, np.ones((3, 3))); return (np.bincount(L.ravel()) * (UM / 1000) ** 2 >= .02)[L] & m
SEL = [int(v) for v in sys.argv[sys.argv.index('--part') + 1].split('/')] if '--part' in sys.argv else [0, 1]   # --part k/n: every n-th place from the k-th
for f in sorted(glob.glob(I + "/maps/*.npz"))[SEL[0]::SEL[1]]:
    n = os.path.basename(f)[:-4]; q = np.load(f); s = str(q["segment"]); px = float(q["px"]); H, W = (int(v) // 4 * 4 for v in q["HW"]); i0, j0 = int(q["i0"]), int(q["j0"]); L = q["lab"]; own = np.zeros((H // 4 + 1, W // 4 + 1), bool); own[L[:, 0] // 4, L[:, 1] // 4] = True; own = np.kron(own[:H // 4, :W // 4], np.ones((4, 4), bool)); V = {}
    def net(k): z = np.load(f"{M}/om/{n}/{k}.npz"); o = np.zeros(tuple(int(v) for v in q["HW"]), np.uint8); a = z["reverse"][0]; o[int(z["y0"]):int(z["y0"]) + a.shape[0], int(z["x0"]):int(z["x0"]) + a.shape[1]] = a; return o[:H, :W]
    r = [net(k) for k in ("v3", "v4", "m6")]; ok = own & (r[0] > 0) & (r[1] > 0) & (r[2] > 0); V["R"] = (r[0].astype(np.uint16) + r[1] + r[2]) / 765.; V["S"] = net("studio") / 255.; ok &= V["S"] > 0
    u, v = i0 + np.arange(H) / px, j0 + np.arange(W) / px
    if s not in seg: seg.clear(); seg[s] = tifffile.imread(f"{S}/{s}/canon.tif")
    m = seg[s]; V["C"] = m[np.ix_(np.minimum((u * 20).astype(int), m.shape[0] - 1), np.minimum((v * 20).astype(int), m.shape[1] - 1))] / 255.
    if not nostos:
        T = np.zeros((H, W), np.uint8); have = np.zeros((H, W), bool)
        for b, bi, bj, ib, jb in B[s]:
            y, x = np.nonzero(u.astype(int) // 208 == bi)[0], np.nonzero(v.astype(int) // 208 == bj)[0]
            if not len(y) or not len(x) or not own[np.ix_(y, x)].any(): continue
            t = np.load(f"{M}/os/{b}/stos.npy", mmap_mode="r"); t = np.asarray(t[10:15]).max(0); w = np.ix_(y, x); T[w] = t[np.ix_(np.clip(((u[y] - ib) * px / 2).astype(int), 0, t.shape[0] - 1), np.clip(((v[x] - jb) * px / 2).astype(int), 0, t.shape[1] - 1))]; have[w] = True
        V["T"] = T / 255.; ok &= have
    hi = {k: (V[k] > CUT[k]) & ok for k in V}; code = sum(hi[k].astype(np.uint8) * BIT[k] for k in hi)
    def decide(K):
        c = sum(hi[k].astype(np.uint8) for k in K); lead = hi["R"] | hi["S"] if "S" in K else hi["R"]; a = big((c >= 2) & lead); return a, ok & np.logical_and.reduce([V[k] < LOW[k] for k in K])
    p, _, _, _ = surface(q); p = p[:H:4, :W:4]; bad = ~np.isfinite(p).all(-1); R = dict(scroll="PHerc0139", scan="20250728140407", voxel_um=UM, pixel_um=UM, surface_scale=.25, segment=s, node=[i0, j0], source="votes of ink nets, tools/teach/votes0139.py")
    for kind, K in (("all", [k for k in "RSTC" if k in V]), ("nostudio", [k for k in "RTC" if k in V])):
        a, b = decide(K); d = f"{Z}/{kind}/{n}"; os.makedirs(d + "/surface", exist_ok=True); json.dump(R, open(d + "/record.json", "w"))
        for k, e in enumerate("zyx"): tifffile.imwrite(f"{d}/surface/{e}.tif", np.where(bad, -1, p[..., k]).astype(np.float32), compression="zlib")
        for e, g in (("ink", a), ("vouched", a | b), ("partial", np.zeros_like(a))): Image.fromarray(g.astype(np.uint8) * 255).save(f"{d}/{e}.png")
        Image.fromarray((code & sum(BIT[k] for k in K)).astype(np.uint8)).save(d + "/code.png"); tot[kind, "ink"] += a.sum() * A; tot[kind, "blank"] += b.sum() * A; tot[kind, "papyrus"] += ok.sum() * A
        if kind == "all":
            ink = a; cc = np.bincount(code[a], minlength=16)
            for c in range(16): comb[c] += cc[c] * A
        else: tot["ink of all missing here"] += (ink & ~a).sum() * A; tot["blank here where Studio is over its cutoff"] += (b & hi["S"]).sum() * A
        if "T" in K: a2, b2 = decide([k for k in K if k != "T"]); tot[kind, "ink without stos"] += a2.sum() * A; tot[kind, "ink with stos, none without"] += (a & ~a2).sum() * A; tot[kind, "blank without stos"] += b2.sum() * A; tot[kind, "blank without stos where stos says ink"] += (b2 & hi["T"]).sum() * A
    os.makedirs(Z + "/maps", exist_ok=True); np.savez_compressed(f"{Z}/maps/{n}.npz", **{k: np.uint8(np.rint(x * 255)) for k, x in V.items()}, ok=ok); print(n, "ink %.2f blank %.2f cm2" % (ink.sum() * A, tot["all", "blank"]), flush=True)
for k, v in tot.items(): print(k, "%.2f cm2" % v)
print("ink by votes:", ", ".join("%s %.2f" % ("".join(k for k in "RSTC" if c & BIT[k]), v) for c, v in sorted(comb.items(), key=lambda t: -t[1]) if v))
