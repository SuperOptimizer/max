"""spfit_ref.py OUT [MODEL.pt]: the reference src/spfit.c is checked against (spfit check OUT): villa's map and spfit.py's losses in PyTorch on fixed points, from fixed parameters, in f64 on the CPU, and beside it PyTorch's own f32 (how far f32 alone is off). Run where spfit.py runs (its paths).
Without MODEL.pt the parameters are drawn: bends of tens of voxels, gaps from a half to twice the turn. Writes raw f32 files; prints PyTorch f32 against f64.
DENS=dens.npz: start C's pairs too, and its loss. DR, CAP: the first turn width, windings. DRAW=1: with MODEL.pt, the drawn bends added to it.
Environment: SEED of the points; ONLY=normals: that loss alone, without the parameters and the fine lattice's gradient (copy p*.f32 from another reference)."""
import sys, os, numpy as np
os.environ["FIT_SPIRAL_TRITON"] = "0"; sys.path.insert(0, "ext/villa/spiral-fitting")
import torch
if not hasattr(torch.jit, "script"): torch.jit.script = lambda f: f
from transforms import SpiralAndTransform
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); TAU = 2 * np.pi; ZA, ZB, R, DMIN = 3072 - 64, 5120 + 64, 1800., 6.
U = np.loadtxt("data/umb/ref.txt"); zz = np.arange(2700, 5500, 8.); um = np.stack([zz] + [np.interp(zz, U[:, 0], U[:, k]) for k in (1, 2)], 1)
cfg = dict(model_gap_expander_min_gap=1., model_gap_expander_softplus_bias=4., model_initial_dr_per_winding=float(os.environ.get("DR", 24)), model_flow_voxel_resolution=16, model_flow_field_type="cartesian", model_num_flow_stages=2, model_flow_field_direct_lr=False, model_linear_z_resolution=48, model_gap_expander_logit_resolution=24, model_gap_expander_capacity_windings=int(os.environ.get("CAP", 84)), model_gap_expander_num_windings=int(os.environ.get("CAP", 84)), model_gap_expander_lr_scale=.3)
SEED = int(os.environ.get("SEED", 5)); ONLY = os.environ.get("ONLY"); rng = np.random.default_rng(SEED); D = np.load("data/sp/ev.npz")
def model(dev, dt):
    M = SpiralAndTransform(3, "rk4", torch.tensor([ZA - 160., -R, -R], device=dev, dtype=dt), torch.tensor([ZB + 160., R, R], device=dev, dtype=dt), torch.tensor(um, dtype=dt, device=dev), cfg, "ACW").to(dev, dt); M.load_state_dict({k: v.to(dt) for k, v in SD.items()}); M.umbilicus_transform._yx = M.umbilicus_transform._yx.float().to(dt); return M   # (the smoothed centre line in f32, as src/spfit.c keeps it)
M0 = SpiralAndTransform(3, "rk4", torch.tensor([ZA - 160., -R, -R]), torch.tensor([ZB + 160., R, R]), torch.tensor(um, dtype=torch.float32), cfg, "ACW"); SD = M0.state_dict()
if len(sys.argv) > 2: SD = torch.load(sys.argv[2], map_location="cpu")["m"]
if len(sys.argv) <= 2 or os.environ.get("DRAW"):
    torch.manual_seed(3); sd = {"flow_field.flows.0": .006, "flow_field.flows.1": .0008, "linear_logits": .0012, "gap_expander_params.logits": .002, "dr_per_winding_logit": .02}
    for k, s in sd.items(): SD[k] = SD[k] + s * torch.randn_like(SD[k])
NAMES = ["flow_field.flows.0", "flow_field.flows.1", "linear_logits", "gap_expander_params.logits", "dr_per_winding_logit"]
wr = lambda n, a: np.asarray(a, "<f4").tofile(f"{OUT}/{n}.f32")
for i, n in enumerate(NAMES):
    if not ONLY: wr(f"p{i}", SD[n].numpy())
P, W = D["p"], D["w"]; c0 = P.mean(1); rc = np.hypot(c0[:, 1] - np.interp(c0[:, 0], U[:, 0], U[:, 1]), c0[:, 2] - np.interp(c0[:, 0], U[:, 0], U[:, 2])); use = np.flatnonzero((rc > 160) & (rc < 1700))
i = np.sort(rng.choice(use, 900, replace=False)); j = rng.choice(P.shape[1], 64, replace=False); tp, tw = P[i][:, j].reshape(-1, 3), W[i][:, j]
i = np.sort(rng.integers(0, len(D["np"]), 12000)); x, n = D["np"][i], D["nv"][i]; t = np.cross(n, rng.standard_normal(n.shape)); t /= np.linalg.norm(t, axis=1, keepdims=True); nn = np.concatenate([x - 4 * t, x + 4 * t]).astype("f4")
z = rng.uniform(ZA, ZB, 60000); a = rng.uniform(0, TAU, 60000); r = np.sqrt(rng.uniform(60 ** 2, 1750 ** 2, 60000)); sp = np.stack([z, np.interp(z, U[:, 0], U[:, 1]) + r * np.sin(a), np.interp(z, U[:, 0], U[:, 2]) + r * np.cos(a)], 1).astype("f4"); sv = (r / 26. + rng.normal(0, .4, 60000)).astype("f4")
kk = np.floor(np.sqrt(rng.random(6000) * (62. ** 2 - 9) + 9)); th = rng.random(6000).astype("f4"); sz = (ZA + rng.random(6000) * (ZB - ZA)).astype("f4")
DENS = os.environ.get("DENS"); LS = ("tiles", "normals", "start", "stretch", "least") + (("count",) if DENS else ())
if DENS: q = np.load(DENS); i = rng.choice(np.flatnonzero(q["d"] >= .3), 20000, replace=False); cx, cd = np.concatenate([q["a"][i], q["b"][i]]), q["d"][i]; wr("cx", cx); wr("cd", cd)
for n_, a_ in dict(tp=tp, tw=tw, nn=nn, sp=sp, sv=sv, kk=kk, th=th, sz=sz).items(): wr(n_, a_)
gm = lambda r, s: (r * r / (r * r + s * s)).mean()
def run(dev, dt):
    M = model(dev, dt); T_ = lambda a: torch.tensor(np.asarray(a), dtype=dt, device=dev); o = {}
    def f_th(T, x): y = T(x); a = torch.atan2(y[..., 1], y[..., 2]) / TAU; return torch.linalg.norm(y[..., 1:], dim=-1) / dr, a, y
    for L in LS:
        if ONLY and L != ONLY: continue
        M.zero_grad(set_to_none=True); dr = M.get_dr_per_winding(); T = M.get_slice_to_spiral_transform()
        if L == "tiles": f, a, y = f_th(T, T_(tp)); o["yt"] = y; f, a = f.view(900, 64), a.view(900, 64); da = a - a[:, :1]; da = da - torch.round(da.detach()); r = f - da - T_(tw); c = r.detach().median(1, keepdim=True).values; o["med"] = c; loss = gm(r - c, .8)
        elif L == "normals": f, _, y = f_th(T, T_(nn)); o["yn"] = y; a, b = f.chunk(2); loss = 3 * gm((b - a) * 3, .5)
        elif L == "start": f, _, y = f_th(T, T_(sp)); o["ys"] = y; loss = torch.nn.functional.huber_loss(f, T_(sv), delta=.5)
        elif L == "count": f, a, y = f_th(T, T_(cx)); o["yc"] = y; d = a[20000:] - a[:20000]; t = f[20000:] - f[:20000] - (d - torch.round(d.detach())); loss = torch.nn.functional.huber_loss(torch.log(torch.nn.functional.softplus(t, beta=8) + .02), torch.log(T_(cd) + .02), delta=.2) / .2
        else:
            z, t_ = T_(sz), T_(th); rr = (T_(kk) + t_) * dr; sn, cs = torch.sin(TAU * t_), torch.cos(TAU * t_); pt = lambda z_, y_, x_: torch.stack([z_, y_, x_], -1); q = pt(z, sn * rr, cs * rr); ep = 4.
            Q = T.inv(torch.cat([q, q + ep * pt(torch.zeros_like(z), cs, -sn), q + ep * pt(torch.ones_like(z), 0 * z, 0 * z), pt(z, sn * (rr + dr), cs * (rr + dr))])); o["q"] = Q; o_, a, b, up = Q.chunk(4); a, b = (a - o_) / ep, (b - o_) / ep; g1, g2, g3 = (a * a).sum(1), (b * b).sum(1), (a * b).sum(1); tr, dt_ = g1 + g2, g1 * g2 - g3 * g3; d = torch.linalg.norm(up - o_, dim=1)
            loss = .02 * ((tr + (tr + 2e-3) / (dt_ + 1e-3 * tr + 1e-6) - 4).clamp(0, 100)).mean() if L == "stretch" else 5 * (torch.relu(np.log(DMIN) - torch.log(d + 1e-3)) ** 2).mean()
        loss.backward(); M.flow_field.apply_accumulated_field_grad(); o["L_" + L] = loss; P_ = dict(M.named_parameters())
        for i, n in enumerate(NAMES): g = P_[n].grad; o[f"g_{L}{i}"] = torch.zeros_like(P_[n]) if g is None else g.clone()
        o = {k: v.detach().cpu().double().numpy() for k, v in o.items()} if False else {k: (v if isinstance(v, np.ndarray) else v.detach().cpu().numpy().astype("f4" if k.startswith("g_") else "f8")) for k, v in o.items()}
    return o
A = run("cpu", torch.float64); [wr(k, v) for k, v in A.items() if not (ONLY and k.endswith("1"))]
B = run("cuda" if torch.cuda.is_available() else "cpu", torch.float32); rows = []
for k in A:
    a, b = A[k].astype("f8"), B[k].astype("f8"); e = abs(a - b).max() if k[0] in "yqm" else np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-300); rows.append((k, e)); print(f"{k:12s} torch f32 against f64: {'max' if k[0] in 'yqm' else 'rel'} {e:.2e}   |ref| {np.linalg.norm(a):.3e}", flush=True)
open(f"{OUT}/torch32.txt", "w").write("".join(f"{k} {e:.3e}\n" for k, e in rows)); ONLY or print("moved by the map, voxels p50 max", np.percentile(np.linalg.norm(A["yt"][:, 1:], axis=1) - np.hypot(*(tp[:, 1:] - np.stack([np.interp(tp[:, 0], U[:, 0], U[:, q]) for q in (1, 2)], 1)).T), [2, 50, 98]).round(1))
