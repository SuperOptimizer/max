"""flatnet.py REPO WEIGHTS DIR DEPTH C0 C1 [THREADS 4] [--turn] [--mirror]: atlas-fiber-2D (github.com/Qualzz/atlas-fiber-2D, MIT; its code in REPO, its weights file) over a drawn strip (flatdraw.py), docs/fibre.md, 13
Windows of 768 pixels, their middle 512 kept, the grey stretched window by window (its author stretches a whole picture, but those pictures are 300 pixels wide). --turn: the picture turned by 90 degrees, for the upright fibres (what was a row, bottom first, is a column); --mirror: seen from behind. C0 .. C1 are the strip's own columns, 512 at a time.
Writes for every 512 columns DIR/nodes<NAME>-<C0>.npy, the ridge's nodes (flatlines.py), and into DIR/seen<NAME>.u8, [2, H, W], centre and gap as bytes, for the joins. NAME: the depth, with t and m. All in the frame of the picture the net was shown. Needs torch; CPU only"""
import sys, os, time, numpy as np
A = [a for a in sys.argv[1:] if a[:2] != "--"]; R, WT, D, E, C0, C1 = A[:6]; C0, C1 = int(C0) * 8, int(C1) * 8; T = int(A[6]) if len(A) > 6 else 4; TURN, MIR = "--turn" in sys.argv, "--mirror" in sys.argv; NAME = E + "t" * TURN + "m" * MIR
if os.name == "nt": import ctypes; ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)
import torch; torch.set_num_threads(T); sys.path.insert(0, R); from atlas_fiber import model as M; from flatlines import ridge
h, w = np.load(D + "/ground.npz")["X"].shape[:2]; I = np.memmap(f"{D}/pic{E}.u8", "u1", "r", shape=(h * 8, w * 8)); I = I[:, ::-1] if MIR else I; I = I.T[:, ::-1] if TURN else I; H, W = I.shape   # turned: x runs down the strip's rows, y along its columns
f = f"{D}/seen{NAME}.u8"; O = np.memmap(f, "u1", "r+" if os.path.exists(f) else "w+", shape=(2, H, W)); net = M.load(WT, "cpu"); t = time.time(); n = 0
def window(y0, y1, x0, x1):   # the fields of a core, seen with 128 pixels round it
    a, b, c, d = max(0, y0 - 128), min(H, y1 + 128), max(0, x0 - 128), min(W, x1 + 128); p = np.array(I[a:b, c:d]); q = M.normalize(p); q = np.pad(q, ((0, -len(q) % 32), (0, -q.shape[1] % 32)), mode="reflect"); g = M.tensor_fields(net, torch.from_numpy(np.ascontiguousarray(q))[None, None], 1)[0].numpy()[:, :b - a, :d - c]; u = M.unpack(g.copy(), p > 0); return np.stack([u[k][y0 - a:y1 - a, x0 - c:x1 - c] for k in ("center", "ribbon", "width", "angle", "gap")])
for k in range(C0, C1, 4096):   # 512 columns of the strip
    e = min(k + 4096, C1); (ya, yb), (xa, xb) = ((0, H), (k, e)) if not TURN else ((k, e), (0, W))
    if MIR: (ya, yb), (xa, xb) = ((ya, yb), (W - xb, W - xa)) if not TURN else ((H - yb, H - ya), (xa, xb))
    V = []; m = 4   # (four more pixels all round, for the ridge)
    for x in range(xa, xb, 512):
        x1 = min(x + 512, xb); l, r = max(0, x - m), min(W, x1 + m); u, v = max(0, ya - m), min(H, yb + m); N = np.concatenate([window(y, min(y + 504, v), l, r) for y in range(u, v, 504)], 1); n += -(-(v - u) // 504); q = ridge(N, x - l, x1 - l); q[:, 0] += l; q[:, 1] += u; V.append(q[(q[:, 1] >= ya) & (q[:, 1] < yb)]); O[:, ya:yb, x:x1] = np.clip(np.rint(N[[0, 4], ya - u:yb - u, x - l:x1 - l] * 255), 0, 255)
    np.save(f"{D}/nodes{NAME}-{k // 8}.npy", np.concatenate(V).astype("f4")); print(k // 8, sum(map(len, V)), "nodes", f"{(time.time() - t) / n:.2f} s a window", flush=True)
