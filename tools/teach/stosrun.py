"""stosrun.py PLACES OUT MODELDIR [--near PX] (on the rented machine): the stos net (scrollprize/stos, villa's model.py, reviewed; weights read with weights_only) round each place's surface in the 2.4 um scan, windows of
128 a step of 64, the gaussian blend of its own infer.py, on the 9.6 um grid; then its probability along the native normals: OUT/NAME/stos.npy u8 [25][H/2][W/2], a pixel two native pixels, a layer one native
voxel, -12..12. --near: only within PX native pixels of a label. --free: a place's chunks are deleted when the next does not want them. Prints windows a second and the CT read."""
import glob, os, queue, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from render import Store, surface, Fine, C
from scipy import ndimage as ndi
I, O, MD = sys.argv[1:4]; near = int(sys.argv[sys.argv.index("--near") + 1]) if "--near" in sys.argv else 0; sys.path.insert(0, MD)
import model as m; torch.set_grad_enabled(False)
ck = torch.load(MD + "/stos-25.57m-linear-fs4.pt", map_location="cpu", weights_only=True); net = m.stos(m.config_from_settings(ck["settings"])); net.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ck["teacher"].items()}, strict=True); net = net.cuda().eval(); D = torch.device("cuda")
T = np.arange(-12, 13.); ax = torch.arange(31., device=D) * 4 + 1.5 - 63.5; g = torch.exp(-ax ** 2 / 512); G = g[:, None, None] * g[None, :, None] * g[None, None]; run = torch.compile(net) if "--compile" in sys.argv else net
def logits(ct, ok):
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16): f = net(ct, ok)
    b, c, d, h, w = f.shape; l = m.ink_logits(net.ink, f.float().permute(0, 2, 3, 4, 1).reshape(-1, c)).view(b, d, h, w); a, e = 3 / 8, 5 / 8
    l = e * l[:, :-1] + a * l[:, 1:]; l = e * l[:, :, :-1] + a * l[:, :, 1:]; return e * l[..., :-1] + a * l[..., 1:]
def prep(f):
    q = np.load(f); n = os.path.basename(f)[:-4]; o = f"{O}/{n}"; os.makedirs(o, exist_ok=True)
    if os.path.exists(o + "/stos.npy"): return None
    p, nm, H, W = surface(q); p, nm = p[::2, ::2], nm[::2, ::2]
    if near:
        L = np.ones((H, W), bool); L[q["lab"][:, 0], q["lab"][:, 1]] = False; p[ndi.distance_transform_edt(L)[::2, ::2] > near] = np.nan
    ok = np.isfinite(p).all(-1); S = Store(str(q["fine"])); F = Fine(f, q["M"]); P = np.stack([F(p[ok] + nm[ok] * t) for t in T]); t0 = time.time()
    cells = np.unique(np.concatenate([np.unique(np.floor((P[i, ::2] + d) / 64).astype(int), axis=0) for i in range(0, len(T), 4) for d in (-4, 4)]), axis=0); win = np.unique((cells[:, None] - np.stack(np.meshgrid(*[[0, 1]] * 3, indexing="ij"), -1).reshape(1, 8, 3)).reshape(-1, 3), axis=0); win = win[(win >= 0).all(1)]
    K = {tuple(k) for a in np.stack(np.meshgrid(*[[0, 1]] * 3, indexing="ij"), -1).reshape(8, 3) for k in np.unique((win + a) // 2, axis=0)}; nf = S.fetch(K); return q, n, o, ok, S, P, win, K, nf, time.time() - t0
def place(r):
    q, n, o, ok, S, P, win, K, nf, tf = r; t1 = time.time()
    lo = win.min(0); dim = win.max(0) - lo + 2; idx = np.full(dim, -1, np.int32); cc = np.unique((win[:, None] + np.stack(np.meshgrid(*[[0, 1]] * 3, indexing="ij"), -1).reshape(1, 8, 3)).reshape(-1, 3), axis=0) - lo; idx[tuple(cc.T)] = np.arange(len(cc)); sm = torch.zeros((len(cc), 16, 16, 16), device="cuda" if len(cc) < 1.5e5 else "cpu"); wt = torch.zeros_like(sm)
    Q = queue.Queue(8); B = 16; order = win[np.lexsort((win // 2).T[::-1])]
    def feed():
        with ThreadPoolExecutor(min(16, os.cpu_count())) as e:
            for i in range(0, len(order), B): w = order[i:i + B]; Q.put((w, torch.from_numpy(np.stack(list(e.map(lambda k: S.read(k * 64, k * 64 + 128), w)))).pin_memory()))
        Q.put(None)
    threading.Thread(target=feed, daemon=True).start()
    while (r := Q.get()) is not None:
        w, x = r; x = x.to(D, non_blocking=True); b = len(w); v = (x.view(b, 128, 16, 8, 16, 8).amax((3, 5)) != 0).repeat_interleave(8, 2).repeat_interleave(8, 3)
        if not v.any(): continue
        l = logits(torch.where(v, x.float() / 255, 0.), v); z = v[:, :124, :124, :124].reshape(b, 31, 4, 31, 4, 31, 4).any(6).any(4).any(2) * G; l = torch.nn.functional.pad(l * z, (0, 1) * 3); z = torch.nn.functional.pad(z, (0, 1) * 3)
        for a in np.ndindex(2, 2, 2): j = torch.from_numpy(idx[tuple((w - lo + a).T)]).long().to(sm.device); s = (slice(None), *(slice(16 * t, 16 * t + 16) for t in a)); sm.index_add_(0, j, l[s].to(sm.device)); wt.index_add_(0, j, z[s].to(sm.device))
    lg = torch.where(wt > 0, sm / wt.clamp_min(1e-9), -40.).clamp(-40, 40).sigmoid().cpu().numpy(); t2 = time.time(); out = np.zeros((len(T), *ok.shape), np.uint8)
    for i in range(len(T)):
        c = (P[i] - 1.5) / 4 - lo * 16; b = np.floor(c).astype(int); fr = c - b; r = np.zeros(len(c), np.float32)
        for a in np.ndindex(2, 2, 2):
            k = b + a; u = k // 16; good = ((k >= 0) & (u < dim)).all(1); e = np.where(good, idx[tuple(np.clip(u, 0, dim - 1).T)], -1); r += np.where(e >= 0, lg[e, k[:, 0] % 16, k[:, 1] % 16, k[:, 2] % 16], 0) * np.prod(np.where(np.array(a) == 1, fr, 1 - fr), 1)
        out[i][ok] = np.clip(np.rint(r * 255), 0, 255)
    np.save(o + "/stos.npy", out); print(f"{n}: {ok.sum() * 4 * (float(q['um']) * 1e-4) ** 2:.2f} cm2, {len(win)} windows {len(win) / max(t2 - t1, 1e-3):.0f}/s, {nf} chunks fetched in {tf:.0f} s beforehand, the net and the rest {time.time() - t1:.0f} s", flush=True)
fs = [f for f in sorted(glob.glob(I + "/*.npz")) if not os.path.exists(f"{O}/{os.path.basename(f)[:-4]}/stos.npy")]
with ThreadPoolExecutor(1) as e:   # the next place is fetched while this one runs; --free: chunks the next does not want are deleted
    nxt = e.submit(prep, fs[0]) if fs else None
    for i in range(len(fs)):
        r = nxt.result(); nxt = e.submit(prep, fs[i + 1]) if i + 1 < len(fs) else None; place(r)
        if "--free" in sys.argv:
            k = nxt.result()[7] if nxt else set()
            for c in r[7] - k:
                if os.path.exists(r[4].file(c)): os.remove(r[4].file(c))
