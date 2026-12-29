"""spfit.py RUN EV.npz START STEPS: one smooth invertible map from an ideal spiral onto PHerc0332's slab, pulled by our tiles and the CT's normals (docs/wsm.md, "One smooth map for all sheets"). The map is villa's (MIT: ext/villa/spiral-fitting: transforms.py, flow_fields.py); driver and losses ours.
START: J=S.npy (first drawn onto that polar field, then let go) or P (a plain spiral) or C=DENS.npz (spdens.py: a plain spiral with the tiles' own count, a loss on it, coarse before fine; docs/wsm.md, "One planned cure"; stops with 4 when far off). RUN.pt keeps the state: the program stops after SLICE seconds (to free the GPU) and goes on from it when run again; at the end RUN-S.npy (the polar field, S's convention), RUN-doubt.npz (tile by tile: its middle, points off, pass).
Environment: LR 1e-4, WN 3 (normals), WD .02 (stretch), WM 5 (least distance), DMIN 6, INIT 2500 steps onto S, SLICE 480"""
import sys, os, time, numpy as np
os.environ.setdefault("FIT_SPIRAL_TRITON", "0"); V = "ext/villa/spiral-fitting"; sys.path.insert(0, V)
import torch
if not hasattr(torch.jit, "script"): torch.jit.script = lambda f: f
from transforms import SpiralAndTransform
RUN, EV, START, STEPS = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); ev = lambda k, d: float(os.environ.get(k, d)); LR, WN, WD, WM, DMIN, INIT, SLICE = ev("LR", 1e-4), ev("WN", 3), ev("WD", .02), ev("WM", 5), ev("DMIN", 6), int(ev("INIT", 2500)), ev("SLICE", 480); t0 = time.time(); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); TAU = 2 * np.pi; Z0, NZ, NT, NR = 616, 973, 1024, 601; K0 = int(ev("K0", 26)); torch.manual_seed(1); rng = np.random.default_rng(1)
CU = START[0] == "C"; U = np.loadtxt("data/umb/ref.txt"); zz = np.arange(2700, 5500, 8.); um = np.stack([zz] + [np.interp(zz, U[:, 0], U[:, k]) for k in (1, 2)], 1); D = np.load(EV); ZA, ZB = 3072 - 64, 5120 + 64; R = 1800.
cfg = dict(model_gap_expander_min_gap=1., model_gap_expander_softplus_bias=4., model_initial_dr_per_winding=ev("DR", 20 if CU else 24), model_flow_voxel_resolution=16, model_flow_field_type="cartesian", model_num_flow_stages=2, model_flow_field_direct_lr=False, model_linear_z_resolution=48, model_gap_expander_logit_resolution=24, model_gap_expander_capacity_windings=int(ev("CAP", 110 if CU else 84)), model_gap_expander_num_windings=int(ev("CAP", 110 if CU else 84)), model_gap_expander_lr_scale=.3)
M = SpiralAndTransform(3, "rk4", torch.tensor([ZA - 160., -R, -R], device=dev), torch.tensor([ZB + 160., R, R], device=dev), torch.tensor(um, dtype=torch.float32, device=dev), cfg, os.environ.get("HAND", "ACW")).to(dev)
fl = [M.flow_field.flows[0]], [M.flow_field.flows[1]]; G_ = M.gap_expander_params
if CU:   # the gaps from the tiles' own turns a voxel: by radius 30, angle 1/16, z 256; smoothed; outward from the centre line
    from scipy.ndimage import gaussian_filter
    C_ = np.load(START[2:]); mc = (C_["a"] + C_["b"]) / 2; al = np.arctan2(mc[:, 1] - np.interp(mc[:, 0], U[:, 0], U[:, 1]), mc[:, 2] - np.interp(mc[:, 0], U[:, 0], U[:, 2])) / TAU % 1; nz = 9; ix = (((mc[:, 0] - ZA) // 256).clip(0, nz - 1).astype(int), (al * 16).astype(int) % 16, (C_["r"] // 30).clip(0, 69).astype(int)); sm, ct = np.zeros((nz, 16, 70)), np.zeros((nz, 16, 70)); np.add.at(sm, ix, C_["d"] / 36); np.add.at(ct, ix, 1.); q = 0
    for sg in ((.7, .7, 1), (2, 2, 2), (4, 4, 4)): a, b = (gaussian_filter(v, sg, mode=("nearest", "wrap", "nearest")) for v in (sm, ct)); q = np.where(ct * 0 + b > 15, a / np.maximum(b, 1e-9), np.nan) if sg[0] == .7 else np.where(np.isnan(q) & (b > 1), a / np.maximum(b, 1e-9), q)
    for i in range(1, 70): q[..., i] = np.where(np.isnan(q[..., i]), q[..., i - 1], q[..., i])
    for i in range(68, -1, -1): q[..., i] = np.where(np.isnan(q[..., i]), q[..., i + 1], q[..., i])
    q = np.concatenate([q, q[..., -1:].repeat(130, 2)], 2); q = np.concatenate([np.zeros((nz, 16, 1)), np.cumsum(q * 30, 2)], 2); re = 30. * np.arange(q.shape[2]); LG = G_.logits; nl, gg = LG.shape[2:]; ii = G_.winding_first_logit_idx.cpu().numpy(); wc = np.arange(gg) * ii[-1] / (gg - 1); jw = np.clip(np.searchsorted(ii, wc, "right") - 1, 0, len(ii) - 2); tn = (wc - ii[jw]) / (ii[jw + 1] - ii[jw]); az = ((.5 - tn) if os.environ.get("HAND", "ACW") == "ACW" else tn) % 1 * 16 - .5; a0 = np.floor(az).astype(int); aw = az - a0; gap = np.zeros((nl, gg)); dr0 = cfg["model_initial_dr_per_winding"]
    for zi in range(nl):
        zq = np.clip((-160 + zi / (nl - 1) * (ZB - ZA + 320)) / 256 - .5, 0, nz - 1); z0 = min(int(zq), nz - 2); N_ = q[z0] * (1 - zq + z0) + q[z0 + 1] * (zq - z0)
        for a in range(16):
            g = np.flatnonzero(a0 % 16 == a); Nn = N_[a][None] * (1 - aw[g, None]) + N_[(a + 1) % 16][None] * aw[g, None]; h0, h1 = (np.array([np.interp(v, n_, re) for v, n_ in zip(jw[g] + tn[g] + e, Nn)]) for e in (0, 1)); gap[zi, g] = np.where(jw[g] == 0, h1 - dr0 * tn[g], h1 - h0)
    v = torch.tensor(np.maximum(gap, 1.5) - 1, dtype=torch.float64) / (dr0 - 1) * np.log1p(np.exp(4.)); v = torch.where(v > 20, v, torch.log(torch.expm1(v))); LG.data[0, 0] = ((v - 4.) / M.gap_softplus_scale / .3).float().to(dev); CA, CB, CD, CR = (torch.tensor(C_[k_][C_["d"] >= .3], dtype=torch.float32, device=dev) for k_ in ("a", "b", "d", "r")); print(f"start with the tiles' count: {len(CD)} pairs, gaps p5 50 95 {np.percentile(gap, [5, 50, 95]).round(1)}")
oth = [p for n, p in M.named_parameters() if "flows" not in n]; SM = ev("SMOOTH", 2)
class Opt:   # Adam for the few, one step size a lattice for the flow: its cells are met too rarely for Adam's own size a cell (each touch would be a full step), and its gradient is smoothed over SMOOTH cells
    def __init__(o): o.a = torch.optim.Adam([dict(params=oth, lr=0.)], betas=(.9, .99)); o.f = [fl[0][0], fl[1][0]]; o.m = [torch.zeros_like(p) for p in o.f]; o.v = [0., 0.]; o.n = 0
    def zero_grad(o, **k): o.a.zero_grad(); [setattr(p, "grad", None) for p in o.f]
    def step(o, lr, fw):
        o.a.param_groups[0]["lr"] = lr; o.a.step(); o.n += 1
        with torch.no_grad():
            for i, p in enumerate(o.f):
                g = p.grad
                if g is None: continue
                if SM > 0:
                    sg = SM if i else max(SM / 6, .6); r = int(2.5 * sg + 1); w = torch.exp(-.5 * (torch.arange(-r, r + 1, device=dev) / sg) ** 2); w = (w / w.sum()).float(); g = g.flatten(0, 1)[:, None]
                    for ax in range(3): sh = [1, 1, 1, 1, 1]; sh[2 + ax] = -1; pd = [0, 0, 0]; pd[ax] = r; g = torch.nn.functional.conv3d(g, w.view(sh), padding=pd)
                    g = g.view(p.shape)
                ms = float((g * g).sum() / max(int(torch.count_nonzero(g)), 1)); o.v[i] = .95 * o.v[i] + .05 * ms; o.m[i].mul_(.9).add_(g, alpha=.1); p.sub_(o.m[i] / (1 - .9 ** o.n) * (fw[i] * lr / ((o.v[i] / (1 - .95 ** o.n)) ** .5 + 1e-20)))
    def state_dict(o): return dict(a=o.a.state_dict(), m=o.m, v=o.v, n=o.n)
    def load_state_dict(o, s): o.a.load_state_dict(s["a"]); o.m, o.v, o.n = s["m"], s["v"], s["n"]
opt = Opt(); FW = (ev("FLO", 1), ev("FHI", 1))
at0 = 0; n_init = INIT if START[0] == "J" else 0; TOT = 10 ** 9 if CU else n_init + STEPS; ks = -1
if os.path.exists(RUN + ".pt"): s = torch.load(RUN + ".pt", map_location=dev); M.load_state_dict(s["m"]); opt.load_state_dict(s["o"]); at0 = s["k"]; ks = s.get("ks", -1); TOT = ks + STEPS if CU and ks >= 0 else TOT; torch.manual_seed(at0); rng = np.random.default_rng(at0)
P, W, NP, NV = (torch.tensor(D[q], dtype=torch.float32, device=dev) for q in ("p", "w", "np", "nv")); BT = int(ev("BATCH", 6))
c0 = P.mean(1).cpu().numpy(); rc = np.hypot(c0[:, 1] - np.interp(c0[:, 0], U[:, 0], U[:, 1]), c0[:, 2] - np.interp(c0[:, 0], U[:, 0], U[:, 2])); use = np.flatnonzero((rc > 160) & (rc < 1700)); print(f"{len(use)} tiles of {len(P)} (not over the centre line), {len(NP)} normals; step {at0} of {TOT}, {dev}", flush=True)
def f_th(T, x):   # radius over the turn's width = number + angle / 2 pi; the ideal angle, turns; the point
    y = T(x); a = torch.atan2(y[..., 1], y[..., 2]) / TAU; return torch.linalg.norm(y[..., 1:], dim=-1) / dr, a, y
def tiles(T, x, w, need=False):
    n, k = w.shape; f, a, _ = f_th(T, x.reshape(-1, 3)); f, a = f.view(n, k), a.view(n, k); da = a - a[:, :1]; da = da - torch.round(da.detach()); r = f - da - w; c = r.detach().median(1, keepdim=True).values; return r - c, c, a[:, :1]
def turns(T, i): n = len(i); f, a, _ = f_th(T, torch.cat([CA[i], CB[i]])); d = a[n:] - a[:n]; return f[n:] - f[:n] - (d - torch.round(d.detach()))
def count():   # the map's turns over the tiles', in all and in three rings
    with torch.no_grad(): T = M.get_slice_to_spiral_transform(); g = torch.Generator(device=dev).manual_seed(5); i = torch.randint(len(CD), (200000,), device=dev, generator=g); t = torch.cat([turns(T, i[a:a + 50000]) for a in range(0, 200000, 50000)]); return [float(t[m].sum() / CD[i][m].sum()) for m in (CD[i] > 0, CR[i] < 600, (CR[i] >= 600) & (CR[i] < 1000), CR[i] >= 1000)]
gm = lambda r, s: (r * r / (r * r + s * s)).mean()
HALF = .5 if M.spiral_outward_sense == "ACW" else 0.   # the map mirrors x for a count that falls with the angle: angle -> 1/2 - angle (turns)
if START[0] == "J" and at0 < n_init:
    cf = START[2:-4] + "-pts.npz"; S = np.load(START[2:], mmap_mode="r"); qz = rng.integers((3008 - Z0) // 8, (5184 - Z0) // 8, 400000); qt = rng.integers(0, NT, 400000); qr = np.sqrt(rng.uniform(60 ** 2, 1750 ** 2, 400000)) / 3; qr = np.minimum(qr.astype(int), NR - 1); o = np.lexsort((qr, qt, qz)); qz, qt, qr = qz[o], qt[o], qr[o]; val = np.concatenate([np.array(S[q])[qt[qz == q], qr[qz == q]] for q in np.unique(qz)]); g = np.isfinite(val); qz, qt, qr, val = qz[g], qt[g], qr[g], val[g]; z = Z0 + 8. * qz; X0 = torch.tensor(np.stack([z, np.interp(z, U[:, 0], U[:, 1]) + 3 * qr * np.sin(TAU * qt / NT), np.interp(z, U[:, 0], U[:, 2]) + 3 * qr * np.cos(TAU * qt / NT)], 1), dtype=torch.float32, device=dev); V0 = torch.tensor(val + K0 + HALF, dtype=torch.float32, device=dev); print(len(V0), "points of the start field, turns", float(V0.min()), float(V0.max()), flush=True)
USE = torch.as_tensor(use, device=dev); k = at0; far = ""; dr = M.get_dr_per_winding().detach()
if CU: print("turns over the tiles', all, r < 600, - 1000, over:", *(f"{v:.3f}" for v in count()), "| settled at", ks, flush=True)
run = {}; t0 = time.time()
while k < TOT and time.time() - t0 < SLICE:
    ini = k < n_init; q = (max(k - ks, 0) if ks >= 0 else 0) / STEPS if CU else (k - n_init) / max(STEPS, 1); fr = min(1, k / 100) * (.1 ** max(0, q)); opt.zero_grad(set_to_none=True); dr = M.get_dr_per_winding(); T = M.get_slice_to_spiral_transform(); L = {}
    if ini: i = torch.randint(len(V0), (60000 * BT,), device=dev); f, _, _ = f_th(T, X0[i]); L["start"] = torch.nn.functional.huber_loss(f, V0[i], delta=.5); _n = .3
    else:
        s = float(1.5 * (.35 / 1.5) ** min(1, q / .6)); i = USE[torch.randint(len(USE), (900 * BT, 1), device=dev)]; j = torch.randint(P.shape[1], (900 * BT, 64), device=dev); r, c, _ = tiles(T, P[i, j], W[i, j]); L["tiles"] = gm(r, s); run["off"] = float((r.abs() > .5).float().mean())
    i = torch.randint(len(NP), (12000 * BT,), device=dev); x, n = NP[i], NV[i]; e = torch.randn_like(n); t = torch.linalg.cross(n, e); t = t / torch.linalg.norm(t, dim=1, keepdim=True); f, _, _ = f_th(T, torch.cat([x - 4 * t, x + 4 * t])); a, b = f.chunk(2); L["normals"] = (.3 if ini else WN) * gm((b - a) * 3, .5)
    if CU: i = torch.randint(len(CD), (20000 * BT,), device=dev); t = turns(T, i); L["count"] = 2 * (1. if ks < 0 else .1 ** min(q, 1)) * torch.nn.functional.huber_loss(torch.log(torch.nn.functional.softplus(t, beta=8) + .02), torch.log(CD[i] + .02), delta=.2) / .2
    nn = 6000 * BT; hi = 62.; kk = torch.sqrt(torch.rand(nn, device=dev) * (hi ** 2 - 9) + 9).floor(); th = torch.rand(nn, device=dev); z = ZA + torch.rand(nn, device=dev) * (ZB - ZA); rr = (kk + th) * dr; sn, cs = torch.sin(TAU * th), torch.cos(TAU * th); pt = lambda z_, y_, x_: torch.stack([z_, y_, x_], -1); o = pt(z, sn * rr, cs * rr); ep = 4.; Q = T.inv(torch.cat([o, o + ep * pt(torch.zeros_like(z), cs, -sn), o + ep * pt(torch.ones_like(z), 0 * z, 0 * z), pt(z, sn * (rr + dr), cs * (rr + dr))])); o_, a, b, up = Q.chunk(4); a, b = (a - o_) / ep, (b - o_) / ep; g1, g2, g3 = (a * a).sum(1), (b * b).sum(1), (a * b).sum(1); tr, dt = g1 + g2, g1 * g2 - g3 * g3; L["stretch"] = WD * ((tr + (tr + 2e-3) / (dt + 1e-3 * tr + 1e-6) - 4).clamp(0, 100)).mean(); d = torch.linalg.norm(up - o_, dim=1); L["least"] = WM * (torch.relu(np.log(DMIN) - torch.log(d + 1e-3)) ** 2).mean()
    loss = sum(L.values()); loss.backward(); M.flow_field.apply_accumulated_field_grad(); bad = [p for p in M.parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]; [torch.nan_to_num_(p.grad, 0, 0, 0) for p in bad]; opt.step(LR * fr, (FW[0], 0.) if CU and ks < 0 else FW); k += 1
    if CU and ks < 0 and k % 100 == 0:
        c_ = count(); print(k, "turns over the tiles':", *(f"{v:.3f}" for v in c_), flush=True)
        if k >= 200 and max(abs(v - 1) for v in c_) <= .03: ks = k; TOT = ks + STEPS; print("settled, the fine lattice from here", flush=True)
        elif k >= 1000: far = "the count has not settled"; break
    if CU and ks >= 0 and k == ks + STEPS // 2:
        with torch.no_grad(): T = M.get_slice_to_spiral_transform(); o_f = float(np.mean([float((tiles(T, P[USE[a:a + 1000]], W[USE[a:a + 1000]])[0].abs() > .5).float().mean()) for a in range(0, len(USE), 1000)]))
        print("half way: tile points off", round(o_f, 4), "| turns", *(f"{v:.3f}" for v in count()), flush=True)
        if o_f > .30: far = "over .30 of the tiles' points are off half way"; break
    if k % int(ev("EVERY", 100)) == 0: print(f"{k} {time.time() - t0:.0f}s dr {float(dr):.2f} " + " ".join(f"{a_} {float(b_):.4f}" for a_, b_ in L.items()) + (f" | off {run.get('off', 9):.3f}" if not ini else "") + f" | turn width p5 50 {float(torch.quantile(d, .05)):.1f} {float(d.median()):.1f}" + (f" | {torch.cuda.max_memory_allocated() / 1e9:.1f} GB" if dev.type == "cuda" else ""), flush=True)
torch.save(dict(m=M.state_dict(), o=opt.state_dict(), k=k, ks=ks), RUN + ".pt")
if far: print("STOPPED", k, far, flush=True)
elif k < TOT: print("PAUSED", k, flush=True); sys.exit(3)
with torch.no_grad():
    dr = M.get_dr_per_winding(); T = M.get_slice_to_spiral_transform(); N = len(P); off = np.zeros(N, "f4"); cc = np.zeros(N, "f4"); dz = []
    for a in range(0, N, 1000): r, c, a0 = tiles(T, P[a:a + 1000].to(dev), W[a:a + 1000].to(dev)); off[a:a + 1000] = (r.abs() > .5).float().mean(1).cpu(); cc[a:a + 1000] = (c - a0)[:, 0].cpu()
    ph = np.angle(np.exp(1j * TAU * cc[use]).mean()) / TAU; x = NP[:200000].to(dev); y = T(x); dz = (y[:, 0] - x[:, 0]).abs().cpu().numpy(); print(f"tile points off {off[use].mean():.4f}; tiles over a tenth off {(off[use] > .1).mean():.3f}; common phase {ph:+.3f}; moved in z p50 95 max {np.percentile(dz, [50, 95, 100]).round(1)} voxels", flush=True); np.savez(RUN + "-doubt.npz", c=c0, off=off, k=D["k"], use=use, const=cc)
    G = np.lib.format.open_memmap(RUN + "-S.npy", "w+", "f4", (NZ, NT, NR)); G[:] = np.nan; th = TAU * np.arange(NT) / NT; rr = 3. * np.arange(NR)
    for q in range((3072 - Z0) // 8, (5120 - Z0) // 8): z = Z0 + 8. * q; X = np.stack(np.broadcast_arrays(z, (np.interp(z, U[:, 0], U[:, 1]) + rr[None] * np.sin(th)[:, None]), (np.interp(z, U[:, 0], U[:, 2]) + rr[None] * np.cos(th)[:, None])), -1).reshape(-1, 3); G[q] = np.concatenate([f_th(T, torch.tensor(X[a:a + 300000], dtype=torch.float32, device=dev))[0].cpu().numpy() for a in range(0, len(X), 300000)]).reshape(NT, NR) - K0 - HALF - ph
    G.flush(); print("SPFITDONE", flush=True)
