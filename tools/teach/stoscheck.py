"""stoscheck.py PTS.npz MODELDIR (on the rented machine): is the stos net run right? At 120 of its own hand scribbles of 0139, 1667 (training points): its probability there, one window centred on each scribble's
middle point. A net run as it should be tells its own ink from its own blank nearly perfectly; also with the axes turned about (xyz), which should break it."""
import sys, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from render import Store
sys.path.insert(0, sys.argv[2]); import model as m
torch.set_grad_enabled(False); ck = torch.load(sys.argv[2] + "/stos-25.57m-linear-fs4.pt", map_location="cpu", weights_only=True); print({k: v for k, v in ck["settings"].items()}, "update", ck.get("update")); net = m.stos(m.config_from_settings(ck["settings"])); net.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ck["teacher"].items()}); net = net.cuda().eval()
Q = np.load(sys.argv[1])
for s in ("PHerc0139", "PHerc1667"):
    P, y = Q[s + "_p"], Q[s + "_y"]; S = Store(str(Q[s + "_u"])); o = np.rint(P / 8).astype(int) * 8 - 64; S.fetch({tuple((a + d) // 128) for a in o for d in np.stack(np.meshgrid(*[[0, 127]] * 3), -1).reshape(-1, 3)}); X = torch.from_numpy(np.stack([S.read(a, a + 128) for a in o])); R = {k: [] for k in ("as it is", "axes xyz", "no mask")}
    for i in range(0, len(X), 8):
        x = X[i:i + 8].cuda(); b = len(x); v = (x.view(b, 128, 16, 8, 16, 8).amax((3, 5)) != 0).repeat_interleave(8, 2).repeat_interleave(8, 3); p = torch.from_numpy(P[i:i + 8] - o[i:i + 8]).float().cuda()
        for k in R:
            z, w, t = (x, v, p) if k == "as it is" else (x.permute(0, 3, 2, 1), v.permute(0, 3, 2, 1), p.flip(1)) if k == "axes xyz" else (x, torch.ones_like(v), p)
            with torch.autocast("cuda", torch.bfloat16): f = net(torch.where(w, z.float() / 255, 0.), w)
            R[k] += [float(m.ink_logits(net.ink, m.sample_field(f[j].float(), t[j:j + 1], 4)).sigmoid()[0]) for j in range(b)]
    for k, r in R.items(): r = np.array(r); d = r[y][:, None] - r[~y][None]; print(s, k, "AUC %.3f" % ((d > 0).mean() + .5 * (d == 0).mean()), "ink median %.2f, blank %.2f" % (np.median(r[y]), np.median(r[~y])))
