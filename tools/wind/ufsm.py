"""ufsm.py JUDGE --net CKPT | --fields: the older winding net (github.com/SuperOptimizer/ufsm: 10.7 M weights, 9.6 um) on judge 1. For scoring only: ufsm unwraps are not used, so nothing of this may become a label or enter a list to learn from.
--net: wind96-wk1-best.ckpt (304,000 steps, trained on windows of 384 voxels), run here in torch from its averaged weights on the judge's own boxes of 384 voxels; told the way outwards, as it was in training. WAYS=ways-vct.npz: on vctomo.
--fields: the published answers of an earlier net of the same shape (prod96, 94,872 steps, windows of 640; PHerc*/representations/predictions/fit-fields), old scans only.
Either gives, in cells of two voxels, a turn's fraction (cos and sin), the sheets' direction n n' and their density. There is no head for whole turns, so these are laid out here:
  density: density x n, its sign away from the axis and evened among neighbours, integrated over the box by least squares, weighted by papyrus;
  phase: the slow part of the angle between that and the net's fraction taken out, then the fraction itself with the whole turn next to it.
Writes JUDGE/ufsm-density.npy and ufsm-phase.npy (--fields: ufsm96-..) as judge.py reads them. AXES=FILE: axis.py's centre lines, for scans without one in the fields."""
import subprocess, json, os, shutil, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.fft import dctn, idctn
from scipy.ndimage import gaussian_filter, map_coordinates
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, H + "/../atlas"]
import ct, v3box as B
TMP = os.environ.get('TMPBOX', '/dev/shm/ufsmbox')
def down(f, l=None): s = [slice(None)] * 3; s[f] = slice(1, None) if l else slice(0, -1); return tuple(s)
def half(q): n = [k // 2 for k in q.shape]; return q[:2 * n[0], :2 * n[1], :2 * n[2]].reshape(n[0], 2, n[1], 2, n[2], 2).mean((1, 3, 5))
def twice(q, n): c = [(np.arange(n) - .5) / 2] * 3; return map_coordinates(q, np.stack(np.meshgrid(*c, indexing="ij")).reshape(3, -1), order=1, mode="nearest").reshape((n,) * 3)
def lay(g, w, it=40):   # turns whose steps are g (three maps, per cell, between a cell and the next) with weights w: least squares by conjugate gradients, the even case as its helper
    sh = w[0].shape; L = sum(np.meshgrid(*[2 - 2 * np.cos(np.pi * np.arange(k) / k) for k in sh], indexing="ij")); L[0, 0, 0] = 1; W = [np.minimum(q[down(x, 1)], q[down(x)]) + 1e-3 for x, q in enumerate(w)]
    def div(q):
        o = np.zeros(sh)
        for x in range(3): o[down(x, 1)] += q[x]; o[down(x)] -= q[x]
        return o
    def M(r): q = dctn(r, norm="ortho", workers=4) / L; q[0, 0, 0] = 0; return idctn(q, norm="ortho", workers=4)
    r = div([u * v for u, v in zip(W, g)]); y = np.zeros(sh); z = M(r); q = z.copy(); rz = (r * z).sum()
    for _ in range(it if rz > 0 else 0): Aq = div([u * np.diff(q, axis=x) for x, u in enumerate(W)]); al = rz / (q * Aq).sum(); y += al * q; r -= al * Aq; z = M(r); rn = (r * z).sum(); q = z + rn / rz * q; rz = rn
    return y
def fields(F, lo, n):   # cells lo .. lo + n of a published fit field: papyrus, n n', density (turns a cell), fraction
    d = tempfile.mkdtemp(dir=TMP); G = {}
    for p in ("pc", "ps", "t0", "t1", "t2", "t3", "t4", "t5", "sp", "w"): G[p] = B.cut(F + "/" + p, d, lo, [n] * 3, 4).astype("f4")
    shutil.rmtree(d); m = G["w"] / 255 * (G["sp"] > 0); A = np.empty(m.shape + (3, 3), "f4"); t = [G[f"t{i}"] / 255 for i in range(6)]
    for i in range(3): A[..., i, i] = t[i]
    for c, (i, j) in zip((3, 4, 5), ((0, 1), (0, 2), (1, 2))): A[..., i, j] = A[..., j, i] = t[c] - .5   # z y x. Their README calls t0 xx; against the scan's own gradients and the later net's answers it is zz (r .86; as xx -.42)
    return m, A, np.where(G["sp"] > 0, 8 / np.maximum(G["sp"], 1), 0), ((G["pc"] - 128) + 1j * (G["ps"] - 128)) / 127   # sp = 8 / (h rho), h = 2
class Net:   # ufsm src/unet.c: six levels, two 3^3 convolutions each with GroupNorm (8) and SiLU, a 3^3 step of two with the same down, a linear 2x up and the skip beside it, a 1^3 head; the levels' weights in one flat array, the averaged copy second
    W, DW = (32, 64, 96, 128, 160, 192), (32, 32, 96, 128, 160)
    def __init__(self, f):
        import torch; self.t = torch; h = open(f, "rb"); assert h.read(4) == b"UFSM"; J = json.loads(h.readline()); assert J["widths"] == list(self.W) and J["dec_widths"][:2] == [0, 32] and J["cin"] == 4 and J["cout"] == 11 and J["down_norm"] and J["scale_cond"]
        n = J["nparams"]; at = h.tell(); assert os.path.getsize(f) == at + 20 * n; h.seek(at + 4 * n); self.p = torch.from_numpy(np.fromfile(h, "<f4", n)).cuda().half(); self.o = 0; self.J = J; W, D = self.W, self.DW
        cv = lambda i, o, k=3: (self.take(o, i, k, k, k), self.take(o)); gn = lambda c: (self.take(c), self.take(c)); bl = lambda i, o: (*cv(i, o), *gn(o), *cv(o, o), *gn(o))
        self.enc = [bl(4 if i == 0 else W[i - 1], W[i]) for i in range(6)]; self.down = [cv(W[i], W[i]) for i in range(5)]; self.dec = {i: bl(W[i] + (D[i + 1] if i < 4 else W[5]), D[i]) for i in range(4, -1, -1)}; self.head = cv(W[0], 11, 1); self.dn = [gn(W[i]) for i in range(5)]; self.sc = self.take(W[0]); assert self.o == n
    def take(self, *s): k = int(np.prod(s)); self.o += k; return self.p[self.o - k:self.o].view(*s)
    def conv(self, get, S, w, b, st=1):   # planes of the input by GET(z0, z1), so that no whole second copy lies on the card
        F = self.t.nn.functional; D = S // st; o = self.t.empty((w.shape[0], D, D, D), dtype=self.t.half, device="cuda"); q = max(D // 8, 1)
        for z in range(0, D, q):
            a, e = z * st - 1, min((z + q), D) * st + (1 if st == 1 else 0); x = get(max(a, 0), min(e, S)); x = F.pad(x, (1, 1, 1, 1, int(a < 0), int(e > S))); o[:, z:z + q] = F.conv3d(x[None], w, b, stride=st)[0][:, :min(q, D - z)]
        return o
    def norm(self, x, g, b):
        c, G = x.shape[0], 8; q = c // G
        for i in range(G):
            y = x[i * q:i * q + q]; n = y.numel(); m = sum(y[:, z:z + 48].float().sum(dtype=self.t.float64) for z in range(0, y.shape[1], 48)) / n; v = sum(((y[:, z:z + 48].float() - m.float()) ** 2).sum(dtype=self.t.float64) for z in range(0, y.shape[1], 48)) / n; r = 1 / self.t.sqrt(v + 1e-5)
            for k in range(q): y[k] = self.t.nn.functional.silu((y[k].float() - m.float()) * r.float() * g[i * q + k].float() + b[i * q + k].float()).half()
        return x
    def up(self, x, z0, z1): a, e = max(z0 // 2 - 1, 0), min((z1 + 1) // 2 + 1, x.shape[1]); y = self.t.nn.functional.interpolate(x[None, :, a:e], scale_factor=2, mode="trilinear", align_corners=False)[0]; return y[:, z0 - 2 * a:z1 - 2 * a]
    def __call__(self, ct, dy, dx, um):   # ct: a cube of bytes; dy, dx: a plane's offset of its first voxel from the axis
        t = self.t; S = ct.shape[0]
        with t.no_grad():
            v = t.from_numpy(ct).cuda(); f = v.float(); m, s = f.mean(dtype=t.float64), f.double().var(unbiased=False).sqrt() + 1e-3; x = t.zeros((4, S, S, S), dtype=t.half, device="cuda"); x[0] = ((f - m.float()) / s.float()).half(); del f; g = t.arange(S, device="cuda").float(); Y = t.tensor(dy, device="cuda").float()[:, None, None] + g[None, :, None]; X = t.tensor(dx, device="cuda").float()[:, None, None] + g[None, None]; r = t.sqrt(Y * Y + X * X) + 1e-6; x[2] = (Y / r).half(); x[3] = (X / r).half(); del Y, X, r
            skip = []
            for i in range(6):
                w1, b1, g1, h1, w2, b2, g2, h2 = self.enc[i]; b1 = b1 + self.sc * float(np.log2(um / 4.8)) if i == 0 else b1; n = x.shape[1]; y = self.norm(self.conv(lambda a, e: x[:, a:e], n, w1, b1), g1, h1); x = self.norm(self.conv(lambda a, e: y[:, a:e], n, w2, b2), g2, h2); del y
                if i < 5: skip.append(x); x = self.norm(self.conv(lambda a, e: skip[-1][:, a:e], n, *self.down[i], st=2), *self.dn[i])
            for i in range(4, -1, -1): w1, b1, g1, h1, w2, b2, g2, h2 = self.dec[i]; k = skip.pop(); n = k.shape[1]; c = x; y = self.norm(self.conv(lambda a, e: t.cat([self.up(c, a, e), k[:, a:e]]), n, w1, b1), g1, h1); del k, c, x; x = self.norm(self.conv(lambda a, e: y[:, a:e], n, w2, b2), g2, h2); del y
            w, b = self.head; H = S // 2; out = np.empty((11, H, H, H), "f4"); mat = (v > 0).float()
            for z in range(0, S, 32): q = t.sigmoid(t.einsum("oc,czyx->ozyx", w[:, :, 0, 0, 0].float(), x[:, z:z + 32].float()) + b.float()[:, None, None, None]); q[10] = q[10] / (1 - q[10]).clamp(min=1e-3) / 4; k = mat[z:z + 32]; P = lambda u: t.nn.functional.avg_pool3d(u[None], 2)[0]; out[:, z // 2:z // 2 + 16] = (P(q * k) / P(k[None]).clamp(min=.05)).cpu().numpy()
            m = t.nn.functional.avg_pool3d(mat[None], 2)[0].cpu().numpy()
        A = np.empty(m.shape + (3, 3), "f4"); [A.__setitem__((..., i, i), out[4 + i]) for i in range(3)]
        for c, (i, j) in zip((7, 8, 9), ((0, 1), (0, 2), (1, 2))): A[..., i, j] = A[..., j, i] = out[c] - .5
        return m, A, 2 * out[10], (2 * out[2] - 1) + 1j * (2 * out[3] - 1)
def turns(m, A, rho, E, lo, ax):   # rho: turns a cell
    n = m.shape[0]; k = m > .5
    N = np.linalg.eigh(A)[1][..., -1]; z = np.arange(n) + lo[0]; Y = (np.arange(n) + lo[1])[None, :, None] - ax(z)[:, 0][:, None, None]; X = (np.arange(n) + lo[2])[None, None] - ax(z)[:, 1][:, None, None]; r = np.hypot(Y, X) + 1e-6; s = np.sign(N[..., 1] * Y / r + N[..., 2] * X / r); s[s == 0] = 1; first = s.copy(); S = N * s[..., None]
    for _ in range(6): mean = np.stack([gaussian_filter(S[..., a] * m, 4) for a in range(3)], -1); f = np.sign((S * mean).sum(-1)); f[f == 0] = 1; S = S * f[..., None]
    c = [half(rho * S[..., a] * m) / np.maximum(half(m), .05) * 2 for a in range(3)]; g = [(q[down(x, 1)] + q[down(x)]) / 2 for x, q in enumerate(c)]; U = twice(lay(g, [half(m)] * 3), n); cl = np.abs(E); best_, V = None, None
    for sg in (1, -1):   # which way the fraction runs is not told in the file: the one that hangs together with the integrated turns
        q = gaussian_filter((E * np.exp(-2j * np.pi * sg * U)).real * m, 5) + 1j * gaussian_filter((E * np.exp(-2j * np.pi * sg * U)).imag * m, 5); t = np.abs(q).mean()
        if best_ is None or t > best_: best_, V, hs = t, q, sg
    V = half(V); W = (np.abs(V) / np.quantile(np.abs(V), .9)).clip(0, 1) ** 2 + 1e-4; a = lay([np.angle(V[down(x, 1)] * np.conj(V[down(x)])) for x in range(3)], [W] * 3) / (2 * np.pi); a += np.angle((V * np.exp(-2j * np.pi * a)).sum()) / (2 * np.pi); a = twice(a, n); L = U + hs * a; ph = hs * np.angle(E) / (2 * np.pi); return U, ph + np.rint(L - ph), dict(clear=float(np.mean(cl[k])), turned=float(np.mean((np.sign((S * N * first[..., None]).sum(-1)) < 0)[k])), hand=hs)
def main(D, how, ck=None):
    Z = dict(np.load(H + "/" + os.environ.get("WAYS", "ways.npz"), allow_pickle=True)); vct = "-vct" if "vct" in os.environ.get("WAYS", "") else ""; P, bx = Z["P"].astype(float), Z["box"]; V = [np.full((len(P), 3), np.nan) for _ in range(2)]; os.makedirs(TMP, exist_ok=True); AX = json.load(open(os.environ["AXES"])) if "AXES" in os.environ else {}; net = Net(ck) if how == "--net" else None
    def ax_of(b):
        s, scan = str(Z["scan"][b]).split("/"); F = ct.ASH + f"{s}/representations/predictions/fit-fields/{scan[:14]}-fitfields-20261016-ufsm-prod96-h2.zarr"; own = AX.get(f"{s}/{scan.replace('.zarr', '')}")
        try: a = np.array(json.loads(ct.fetch(F + "/fields.json"))["axis"], float)
        except Exception: a = None
        if a is not None and (np.ptp(a, 0).max() > 0 or not own): return F, lambda z: np.stack([np.interp(z, np.arange(len(a)), a[:, i]) for i in (0, 1)], -1), "its own axis"
        A = np.array(own["axis"]); return F, lambda z: np.stack([np.interp(z, A[:, 0], A[:, i]) for i in (1, 2)], -1), "axis of axis.py"
    def one(b, G=None):
        F, ax, say = ax_of(b); at = Z["at"][b]; M = 24 if G is None else 0; lo = np.maximum(at // 2 - M, 0) if G is None else at / 2; U, T, i_ = turns(*(fields(F, lo, 192 + 2 * M) if G is None else G), lo, lambda z: ax(z * 2) / 2); w = np.flatnonzero(bx == b); r = []
        for v in (U, T): g = map_coordinates(gaussian_filter(v, .7), (((P[w].reshape(-1, 3) + at) / 2 - .25) - lo).T, order=1, mode="nearest").reshape(-1, 6); r.append(g[:, [1, 3, 5]] - g[:, [0, 2, 4]])
        return b, w, r, i_, say
    with ThreadPoolExecutor(int(os.environ.get("NP", 5))) as e:
        if net and os.environ.get("VIEW"):   # the same net with less to see: cubes of VIEW voxels a side, chosen as judge.py chooses its windows
            import judge; S = int(os.environ["VIEW"]); J = []
            for b in np.unique(bx):
                if not os.path.exists(f"{D}/{Z['name'][b]}.u8"): continue
                g = np.fromfile(f"{D}/{Z['name'][b]}.u8", "u1").reshape(384, 384, 384); F, ax, say = ax_of(b); at = Z["at"][b]
                for c, i in judge.windows(P, np.flatnonzero(bx == b), S * Z["um"][b] / 2.4, Z["um"][b]):
                    o = np.maximum(c - S // 2, 0).clip(0, 384 - S); q = np.ascontiguousarray(g[tuple(slice(x, x + S) for x in o)]); J.append(e.submit(lambda b, o, i, at, ax, say, G: (b, i, *(lambda t: ([(lambda v: (lambda h: h[:, [1, 3, 5]] - h[:, [0, 2, 4]])(map_coordinates(gaussian_filter(v, .7), ((P[i].reshape(-1, 3) - o) / 2 - .25).T, order=1, mode="nearest").reshape(-1, 6)))(v) for v in t[:2]], t[2]))(turns(*G, (at + o) / 2, lambda z: ax(z * 2) / 2)), say), b, o, i, at, ax, say, net(q, *((at + o)[1:, None] - ax(at[0] + o[0] + np.arange(float(S))).T), float(Z["um"][b]))))
            R = (j.result() for j in J)
        elif net: J = []; [J.append(e.submit(one, b, net(np.fromfile(f"{D}/{Z['name'][b]}.u8", "u1").reshape(384, 384, 384), *(Z["at"][b][1:, None] - ax_of(b)[1](Z["at"][b][0] + np.arange(384.)).T), float(Z["um"][b])))) for b in np.unique(bx) if os.path.exists(f"{D}/{Z['name'][b]}.u8")]; R = (j.result() for j in J)
        else: R = e.map(one, np.unique(bx))
        for b, w, r, i_, say in R: V[0][w], V[1][w] = r; os.environ.get("VIEW") or print(Z["name"][b], len(w), "pairs;", i_, say, flush=True)
    for v, q in zip(V, ("density", "phase")): np.save(f"{D}/ufsm{os.environ.get('VIEW', '') and 'v' + os.environ['VIEW']}{'' if net else '96'}-{q}{vct}.npy", v)
def boxes(lst, ck):   # `ufsm.py boxes LIST CKPT`: the same net at the middle of boxes with labels (lab9.py's .npz with the picture in it): a cube of 384 voxels cut anew from the scan, and the share of the papyrus wrong 12, 32, 64 cells of 9.6 um on, as v3box.py check counts it over the middle 1.23 mm
    net = Net(ck); os.makedirs(TMP, exist_ok=True); W = {}
    for f in open(lst).read().split():
        q = np.load(f); t = dict(l.split(" ", 1) for l in str(q["txt"]).splitlines() if " " in l); s, scan = t["real"].split()[0].split("/"); at, k = np.array(t["at"].split(), float), float(t["step"]); n = q["ph"].shape[0]; a = np.round(at + 2 * k * n - 192).astype(int); d = tempfile.mkdtemp(dir=TMP)
        K = np.stack(np.meshgrid(*[np.arange(x // 128, (x + 383) // 128 + 1) for x in a], indexing="ij"), -1).reshape(-1, 3); ct.get(ct.ASH + f"{s}/volumes/{scan.replace('.zarr', '')}.zarr/0", d + "/z", K, 8); subprocess.run([os.environ.get("VCBOX", H + "/../../out/vcbox" + (".exe" if os.name == "nt" else "")), d + "/z", *map(str, a), "384", "384", "384", d + "/g", "4"], check=True, capture_output=True); g = np.fromfile(d + "/g", "u1").reshape([384] * 3); shutil.rmtree(d)
        x = np.array(t.get("axis", "nan nan nan nan").split(), float); L = n * 4 * k; A = np.array(json.load(open(os.environ["META"]))["axis"]) if np.isnan(x[0]) else np.array([[at[0] + L * j, *(at[1:] + x[2 * j:2 * j + 2] * k)] for j in (0, 1)]); ax = lambda z: np.stack([np.interp(z, A[:, 0], A[:, i]) for i in (1, 2)], -1)   # the box's own line `axis`, in its voxels of 2.4 um; without one the unwrap's (META: its meta.json)
        U, T, i_ = turns(*net(g, *(a[1:, None] - ax(a[0] + np.arange(384.)).T), 2.4 / k), a / 2, lambda z: ax(z * 2) / 2); c = n // 2; o = slice(c - 64, c + 64); P = np.stack(np.meshgrid(*[((at[i] + k * (4 * np.arange(c - 64, c + 64) + 1.5) - a[i]) / 2 - .25) for i in range(3)], indexing="ij")); cg = q["ct"][o, o, o].astype("f4"); h = np.bincount(cg[cg >= 1].astype(int), minlength=256).astype(float); w = h.cumsum(); y = (h * np.arange(256)).cumsum(); b = np.maximum(w[-1] - w, 1); otsu = (v := w * (w[-1] - w) * (y / np.maximum(w, 1) - (y[-1] - y) / b) ** 2).argmax() + 1
        ph = q["ph"][o, o, o] / 512.; ok = (q["see"][o, o, o] > 31) & (q["ph"][o, o, o] > -32768) & (cg > otsu); R = [os.path.basename(os.path.dirname(f)), os.path.basename(f)]
        for who, Q in (("density", U), ("phase", T)):
            Q = map_coordinates(gaussian_filter(Q, .7), P, order=1, mode="nearest"); r = []
            for h in (12, 32, 64):
                w = np.zeros(3)
                for x in range(3): A, B = [slice(None)] * 3, [slice(None)] * 3; A[x], B[x] = slice(h, None), slice(0, -h); A, B = tuple(A), tuple(B); e = ok[A] & ok[B]; D1, D2 = (Q[A] - Q[B])[e], (ph[A] - ph[B])[e]; w += (np.abs(D1 - D2) > .5).sum(), (np.abs(D1 + D2) > .5).sum(), e.sum()
                r.append(100 * min(w[:2]) / max(w[2], 1))
            W.setdefault((R[0], who), []).append(r); print(*R, who, *(f"{h}: {v:.1f}" for h, v in zip((12, 32, 64), r)), i_, flush=True)
    for (d, who), v in W.items(): v = np.array(v); print(d, who, len(v), "boxes", *(f"{h}: {v[:, i].mean():.1f} +- {v[:, i].std(ddof=1) / len(v) ** .5:.1f}" for i, h in enumerate((12, 32, 64))))
if __name__ == "__main__": boxes(*sys.argv[2:]) if sys.argv[1] == "boxes" else main(*sys.argv[1:])
