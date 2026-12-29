# signloss.py NAME.npz .. (of signcells.py): ground that never got into the strip. What the papyrus in the scan (four levels coarser than the map, by its grey, so half full voxels count half) should give at the strip's own good yield (the third quarter over its heights; the strip's two end heights and all beyond are left out), against the trusted and likely ground; in cells of 256 x 384 x 384 voxels. "by sign": the loss in mirrored places (with the neighbours, SIDE a twentieth of the ground and three tenths of it looking inwards; without the second a crumpled end passes for one) and in empty cells up to two cells from them
import sys, os, json, numpy as np
from scipy import ndimage as nd
from concurrent.futures import ThreadPoolExecutor
import geocheck as gc   # beside it; SCANLIB names scan.so if it is elsewhere
def papyrus(U, um, c):
    if os.path.exists(c): return np.load(c)["p"]
    b, l = U.rsplit("/", 1); s = gc.Scan(f"{b}/{int(l) + 4}", gc.lib()); Z, Y, X = s.shape; V = np.zeros([-(-n // 128) * 128 for n in s.shape], "u1"); nx = -(-X // 128)
    def one(a): return [r for k in range(0, nx, 8) for r in s.run(a[0], a[1], list(range(k, min(k + 8, nx)))).items()]
    with ThreadPoolExecutor(8) as P:
        for l in P.map(one, [(z, y) for z in range(-(-Z // 128)) for y in range(-(-Y // 128))]):
            for (z, y, x), v in l: V[z * 128:z * 128 + 128, y * 128:y * 128 + 128, x * 128:x * 128 + 128] = v.reshape(128, 128, 128)
    n = np.bincount(V[V > 0], minlength=256).astype(float); g = np.arange(256); w0, m0 = np.cumsum(n), np.cumsum(n * g); b = np.nan_to_num((m0[-1] * w0 - m0 * w0[-1]) ** 2 / (w0 * (w0[-1] - w0) + 1e-9)); t = int(b.argmax()); lo, hi = m0[t] / w0[t], (m0[-1] - m0[t]) / (w0[-1] - w0[t])   # air and papyrus: the two means that part the greys best
    F = np.clip((V - lo) / (hi - lo), 0, 1).astype("f4"); F[V == 0] = 0; S = (200, 64, 64); P = np.zeros(S, "f4"); q = np.add.reduceat(np.add.reduceat(np.add.reduceat(F, np.arange(0, F.shape[0], 16), 0), np.arange(0, F.shape[1], 24), 1), np.arange(0, F.shape[2], 24), 2); P[:q.shape[0], :q.shape[1], :q.shape[2]] = q[:200, :64, :64]; P *= (16 * um * 1e-4) ** 3; np.savez_compressed(c, p=P, lo=lo, hi=hi, gb=s.got / 1e9); print(f"air {lo:.0f} papyrus {hi:.0f}, {P.sum():.1f} cm3, {s.got / 1e6:.0f} MB", file=sys.stderr); return P
b3 = lambda a: nd.uniform_filter(a, 3, mode="constant") * 27
for f in sys.argv[1:]:
    E = np.load(f); um = float(E["um"]); P = papyrus(str(E["scan"]), um, f[:-4] + ".pap.npz").astype(float); tl, sd = E["tl"].astype(float), E["side"].astype(float); zp, zt = P.sum((1, 2)), tl.sum((1, 2)); al = zt + E['br'].sum((1, 2)); r = np.nonzero(al > .3 * np.median(al[al > 1]))[0]; on = np.zeros(200, bool); on[r[0] + 1:r[-1]] = 1; on &= zp > .25 * np.median(zp[on]); P[~on] = 0; yb = np.zeros(200); yb[on] = zt[on] / zp[on]; y = np.quantile(yb[on], .75); lost = y * P - tl
    M = (b3(sd) >= .05 * b3(tl)) & (b3(sd) > .05) & (b3(E['ok'] - E['out']) >= .3 * b3(E['ok'])); emp = (b3(tl) < .5 * y * b3(P)) & (P > .05 * np.quantile(P[P > 0], .9)); lab, k = nd.label(M | emp, np.ones((3, 3, 3))); core = nd.binary_dilation(M, np.ones((3, 3, 3)), iterations=2); near = M | (emp & core); b = np.maximum(lost, 0); L = near * b; zl = L.sum((1, 2)); top = [i for i in np.argsort(-zl)[:5] if zl[i] > 1]; zz = np.maximum(y * zp - zt, 0)
    print(f"{os.path.basename(f)[:-4]}\tground {tl.sum():.0f}\tyield {y:.1f} cm2/cm3 (its own best height {yb.max():.1f})\tfull at that yield {y * P.sum():.0f}\tthin heights lack {zz[on].sum():.0f}\tside {sd.sum():.1f}\tlost by sign {L.sum():.0f}\tat z " + " ".join(f"{i * 256}:{zl[i]:.0f}" for i in sorted(top)) + "\tthin heights " + " ".join(f"{i * 256}:{yb[i] / y:.2f}" for i in np.nonzero(on & (yb < .8 * y))[0]), flush=True)
