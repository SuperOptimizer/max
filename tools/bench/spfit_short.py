"""spfit_short.py RUN EV.npz START STEPS PROBE: a fit by spfit.py's map, losses and optimiser in PyTorch with src/spfit.c's draws (a hash of step, stream and place), to be laid beside `spfit fit` of the same arguments (docs/unroll.md). Prints the losses, means of EVERY steps, and writes the count at PROBE's points: RUN-probe.f32. Environment as spfit's; START C=DENS.npz takes its start state from CSTART (the .pt spfit.py saves with SLICE=0)."""
import sys, os, time, numpy as np
os.environ["FIT_SPIRAL_TRITON"] = "0"; sys.path.insert(0, "ext/villa/spiral-fitting")
import torch
if not hasattr(torch.jit, "script"): torch.jit.script = lambda f: f
from transforms import SpiralAndTransform
RUN, EV, START, STEPS, PROBE = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]; ev = lambda k, d: float(os.environ.get(k, d)); LR, WN, WD, WM, DMIN, INIT, BT, SM, EVERY = ev("LR", 1e-4), ev("WN", 3), ev("WD", .02), ev("WM", 5), ev("DMIN", 6), int(ev("INIT", 500)), int(ev("BATCH", 6)), ev("SMOOTH", 2), int(ev("EVERY", 100)); dev = torch.device("cuda"); TAU = 2 * np.pi; Z0, NT, NR, K0, HALF = 616, 1024, 601, ev("K0", 26), .5
U = np.loadtxt("data/umb/ref.txt"); zz = np.arange(2700, 5500, 8.); um = np.stack([zz] + [np.interp(zz, U[:, 0], U[:, k]) for k in (1, 2)], 1); D = np.load(EV); ZA, ZB = 3072 - 64, 5120 + 64; R = 1800.
CU = START[0] == "C"
cfg = dict(model_gap_expander_min_gap=1., model_gap_expander_softplus_bias=4., model_initial_dr_per_winding=ev("DR", 20 if CU else 24), model_flow_voxel_resolution=16, model_flow_field_type="cartesian", model_num_flow_stages=2, model_flow_field_direct_lr=False, model_linear_z_resolution=48, model_gap_expander_logit_resolution=24, model_gap_expander_capacity_windings=110 if CU else 84, model_gap_expander_num_windings=110 if CU else 84, model_gap_expander_lr_scale=.3)
M = SpiralAndTransform(3, "rk4", torch.tensor([ZA - 160., -R, -R], device=dev), torch.tensor([ZB + 160., R, R], device=dev), torch.tensor(um, dtype=torch.float32, device=dev), cfg, "ACW").to(dev)
def draw(k, s, n):
    with np.errstate(over="ignore"): x = np.uint64((k * 16 + s) << 40 & 0xffffffffffffffff) + np.arange(n, dtype=np.uint64) + np.uint64(0x9e3779b97f4a7c15); x = (x ^ (x >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9); x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94d049bb133111eb); return (x ^ (x >> np.uint64(31))) >> np.uint64(32)
uni = lambda k, s, n: (draw(k, s, n) >> np.uint64(8)).astype("f8") * 2. ** -24
below = lambda k, s, n, m: ((draw(k, s, n) * np.uint64(m)) >> np.uint64(32)).astype("i8")
fl = [M.flow_field.flows[0], M.flow_field.flows[1]]; oth = [p for n, p in M.named_parameters() if "flows" not in n]; ad = torch.optim.Adam(oth, lr=0., betas=(.9, .99)); mm = [torch.zeros_like(p) for p in fl]; vv = [0., 0.]
P, W, NP, NV = D["p"], D["w"], D["np"], D["nv"]; c0 = P.mean(1, dtype="f8"); rc = np.hypot(c0[:, 1] - np.interp(c0[:, 0], U[:, 0], U[:, 1]), c0[:, 2] - np.interp(c0[:, 0], U[:, 0], U[:, 2])); use = np.flatnonzero((rc > 160) & (rc < 1700)); gm = lambda r, s: (r * r / (r * r + s * s)).mean(); T_ = lambda a: torch.tensor(np.asarray(a, "f4"), device=dev)
ks = -1
if CU: M.load_state_dict(torch.load(os.environ["CSTART"], map_location=dev, weights_only=False)["m"]); q = np.load(START[2:]); i = q["d"] >= .3; CA, CB, CD, CR = q["a"][i], q["b"][i], q["d"][i], q["r"][i]
def between(x, n): dr = M.get_dr_per_winding(); y = M.get_slice_to_spiral_transform()(T_(x)); f = torch.linalg.norm(y[..., 1:], dim=-1) / dr; a = torch.atan2(y[..., 1], y[..., 2]) / TAU; d = a[n:] - a[:n]; return f[n:] - f[:n] - (d - torch.round(d.detach()))
def over():
    with torch.no_grad(): j = below(1 << 21, 0, 200000, len(CD)); t = torch.cat([between(np.concatenate([CA[j[a:a + 50000]], CB[j[a:a + 50000]]]), 50000) for a in range(0, 200000, 50000)]).cpu().numpy().astype("f8"); return [float(t[m].sum() / CD[j][m].sum(dtype="f8")) for m in (CD[j] > 0, CR[j] < 600, (CR[j] >= 600) & (CR[j] < 1000), CR[j] >= 1000)]
n_init = INIT if START[0] == "J" else 0; TOT = n_init + STEPS
if n_init:
    S = np.load(START[2:], mmap_mode="r"); N = 400000; g = 1 << 20; qz = (ZA - Z0) // 8 + below(g, 0, N, (ZB - Z0) // 8 - (ZA - Z0) // 8); qt = below(g, 1, N, NT); qr = np.minimum((np.sqrt(3600 + uni(g, 2, N) * (1750. ** 2 - 3600)) / 3).astype("i8"), NR - 1); o = np.argsort(qz, kind="stable"); qz, qt, qr = qz[o], qt[o], qr[o]; val = np.concatenate([np.array(S[q])[qt[qz == q], qr[qz == q]] for q in np.unique(qz)]); g = np.isfinite(val); qz, qt, qr, val = qz[g], qt[g], qr[g], val[g]; z = Z0 + 8. * qz; X0 = np.stack([z, np.interp(z, U[:, 0], U[:, 1]) + 3 * qr * np.sin(TAU * qt / NT), np.interp(z, U[:, 0], U[:, 2]) + 3 * qr * np.cos(TAU * qt / NT)], 1).astype("f4"); V0 = (val + K0 + HALF).astype("f4"); print(len(V0), "points of the start field")
print(len(use), "tiles"); acc = []; at = 0; t0 = time.time()
if os.path.exists(RUN + ".pt"): s = torch.load(RUN + ".pt", map_location=dev, weights_only=False); M.load_state_dict(s["m"]); ad.load_state_dict(s["a"]); mm, vv, at, acc, ks = s["mm"], s["vv"], s["k"], s["acc"], s["ks"]
if CU and at == 0: print("turns over the tiles':", *(f"{v:.4f}" for v in over()))
TOT = (ks + STEPS if ks >= 0 else 1000) if CU else TOT; k = at - 1
while k + 1 < TOT:
    k += 1
    if time.time() - t0 > ev("SLICE", 480): torch.save(dict(m=M.state_dict(), a=ad.state_dict(), mm=mm, vv=vv, k=k, acc=acc, ks=ks), RUN + ".pt"); print("PAUSED", k); sys.exit(3)
    ini = k < n_init; q = (k - ks if ks >= 0 else 0) / STEPS if CU else (k - n_init) / max(STEPS, 1); fr = min(1, k / 100) * (.1 ** max(0, q)); lr = LR * fr; M.zero_grad(set_to_none=True); dr = M.get_dr_per_winding(); T = M.get_slice_to_spiral_transform(); L = {}
    def f_th(x): y = T(x); return torch.linalg.norm(y[..., 1:], dim=-1) / dr, torch.atan2(y[..., 1], y[..., 2]) / TAU
    if ini: i = below(k, 0, 60000 * BT, len(V0)); f, _ = f_th(T_(X0[i])); L["start"] = torch.nn.functional.huber_loss(f, T_(V0[i]), delta=.5)
    else:
        s = float(1.5 * (.35 / 1.5) ** min(1, q / .6)); nt = 900 * BT; i = use[below(k, 0, nt, len(use))][:, None]; j = below(k, 1, nt * 64, P.shape[1]).reshape(nt, 64); f, a = f_th(T_(P[i, j].reshape(-1, 3))); f, a = f.view(nt, 64), a.view(nt, 64); da = a - a[:, :1]; da = da - torch.round(da.detach()); r = f - da - T_(W[i, j]); r = r - r.detach().median(1, keepdim=True).values; L["tiles"] = gm(r, s)
    i = below(k, 2, 12000 * BT, len(NP)); x, n = NP[i], NV[i]; an = TAU * uni(k, 3, 12000 * BT); a = np.cross(n, np.eye(3)[np.argmin(abs(n), 1)]); a /= np.linalg.norm(a, axis=1, keepdims=True); t = np.cos(an)[:, None] * a + np.sin(an)[:, None] * np.cross(n, a); f, _ = f_th(T_(np.concatenate([x - 4 * t, x + 4 * t]))); a, b = f.chunk(2); L["normals"] = (.1 if ini else 1) * WN * gm((b - a) * 3, .5)
    if CU: j = below(k, 7, 20000 * BT, len(CD)); L["count"] = 2 * (1. if ks < 0 else .1 ** min(q, 1)) * torch.nn.functional.huber_loss(torch.log(torch.nn.functional.softplus(between(np.concatenate([CA[j], CB[j]]), len(j)), beta=8) + .02), torch.log(T_(CD[j]) + .02), delta=.2) / .2
    nn = 6000 * BT; kk = T_(np.floor(np.sqrt(uni(k, 4, nn) * (62. ** 2 - 9) + 9))); th = T_(uni(k, 5, nn)); z = T_(ZA + uni(k, 6, nn) * (ZB - ZA)); rr = (kk + th) * dr; sn, cs = torch.sin(TAU * th), torch.cos(TAU * th); pt = lambda z_, y_, x_: torch.stack([z_, y_, x_], -1); o = pt(z, sn * rr, cs * rr); ep = 4.
    Q = T.inv(torch.cat([o, o + ep * pt(torch.zeros_like(z), cs, -sn), o + ep * pt(torch.ones_like(z), 0 * z, 0 * z), pt(z, sn * (rr + dr), cs * (rr + dr))])); o_, a, b, up = Q.chunk(4); a, b = (a - o_) / ep, (b - o_) / ep; g1, g2, g3 = (a * a).sum(1), (b * b).sum(1), (a * b).sum(1); tr, dt = g1 + g2, g1 * g2 - g3 * g3; L["stretch"] = WD * ((tr + (tr + 2e-3) / (dt + 1e-3 * tr + 1e-6) - 4).clamp(0, 100)).mean(); d = torch.linalg.norm(up - o_, dim=1); L["least"] = WM * (torch.relu(np.log(DMIN) - torch.log(d + 1e-3)) ** 2).mean()
    sum(L.values()).backward(); M.flow_field.apply_accumulated_field_grad(); [torch.nan_to_num_(p.grad, 0, 0, 0) for p in M.parameters() if p.grad is not None]; ad.param_groups[0]["lr"] = lr; ad.step()
    with torch.no_grad():
        for i, p in enumerate(fl):
            g = p.grad; sg = SM if i else max(SM / 6, .6); r = int(2.5 * sg + 1); w = torch.exp(-.5 * (torch.arange(-r, r + 1, device=dev) / sg) ** 2); w = (w / w.sum()).float(); g = g.flatten(0, 1)[:, None]
            for ax in range(3): sh = [1, 1, 1, 1, 1]; sh[2 + ax] = -1; pd = [0, 0, 0]; pd[ax] = r; g = torch.nn.functional.conv3d(g, w.view(sh), padding=pd)
            g = g.view(p.shape); ms = float((g * g).sum() / max(int(torch.count_nonzero(g)), 1)); vv[i] = .95 * vv[i] + .05 * ms; mm[i].mul_(.9).add_(g, alpha=.1); p.sub_(mm[i] / (1 - .9 ** (k + 1)) * ((0. if i and CU and ks < 0 else 1.) * lr / ((vv[i] / (1 - .95 ** (k + 1))) ** .5 + 1e-20)))
    if CU and ks < 0 and (k + 1) % 100 == 0:
        c = over(); print(k + 1, "turns over the tiles':", *(f"{v:.4f}" for v in c), flush=True)
        if k + 1 >= 200 and max(abs(v - 1) for v in c) <= .03: ks = k + 1; TOT = ks + STEPS; print("settled")
    acc.append([float(v) for v in L.values()])
    if (k + 1) % EVERY == 0 or k + 1 == TOT: print(f"{k + 1} dr {float(dr):.2f} " + " ".join(f"{n_} {v:.4f}" for n_, v in zip(L, np.mean(acc, 0))) + f" | turn width p5 50 {float(torch.quantile(d, .05)):.1f} {float(d.median()):.1f}", flush=True); acc = []
with torch.no_grad(): dr = M.get_dr_per_winding(); T = M.get_slice_to_spiral_transform(); X = np.fromfile(PROBE, "<f4").reshape(-1, 3); f_th(T_(X))[0].cpu().numpy().astype("<f4").tofile(RUN + "-probe.f32")
