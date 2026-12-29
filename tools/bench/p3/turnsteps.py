"""turnsteps.py SHEET.npz MAP UM OUT.tsv [MIN_MM 3]: where the drawn sheet's number steps by a turn (pick.py's "rim": a drawn patch with one drawn beside it that lies a sheet off). MAP.rim.u8: 1 on the nodes at the step itself. OUT.tsv: the lines, the longest first, for the recount: the sheets across a line are to be counted in the scan, and the piece behind it moved to the number that comes out"""
import sys, numpy as np
from scipy import ndimage as nd
A = sys.argv; Z = np.load(A[1]); t = open(A[2] + ".txt").read().split(); H, W, OU, OV, Q = int(t[0]), int(t[1]), *map(float, t[2:5]); um = float(A[3]); node = 2 * Q * um * 1e-3; LEAST = float(A[5]) if len(A) > 5 else 3.; B = 4   # a bin: 4 x 4 nodes, some two patches
U, x, s, rim = Z["U"], Z["x"], Z["pick"], Z["rim"]; c, r = (U[:, 0] - OU) / Q, (U[:, 1] - OV) / Q; ok = (Z["leaf"] == 0) & (c >= 0) & (r >= 0) & (c < W) & (r < H); h, w = H // B + 1, W // B + 1; b = lambda k: ((r[k] / B).astype(int), (c[k] / B).astype(int))
back = np.zeros((h, w), bool); back[b(ok & (s == .5))] = True; back = nd.binary_closing(back, np.ones((3, 3))); pc, n = nd.label(back, np.ones((3, 3))); size = np.bincount(pc.ravel(), minlength=n + 1) * (B * node) ** 2 / 100; size[0] = 0   # the pieces taken back, cm2
k = np.nonzero(ok & (rim != 0))[0]; M = np.zeros((h, w), bool); M[b(k)] = True; lab, n = nd.label(nd.binary_dilation(M, np.ones((3, 3))), np.ones((3, 3))); L = lab[b(k)]; o = np.argsort(L, kind="stable"); k, L = k[o], L[o]; at = np.searchsorted(L, np.arange(1, n + 2)); near = nd.grey_dilation(np.where(size[pc] > 0, pc, 0), size=(5, 5)); out = []
for i in range(n):
    q = k[at[i]:at[i + 1]]; p = np.stack([r[q], c[q]], 1); m = p - p.mean(0); d = np.linalg.eigh(m.T @ m)[1][:, 1]; a = m @ d; ln = np.ptp(a) * node
    if ln < LEAST: continue
    v = near[b(q)]; v = v[v > 0]; j = np.bincount(v).argmax() if len(v) else 0
    m_ = min(16, max(1, int(ln / 4))); w_ = np.minimum((((a - a.min()) / max(np.ptp(a), 1e-6)) * m_).astype(int), m_ - 1); pts = [q[np.nonzero(w_ == g)[0][len(np.nonzero(w_ == g)[0]) // 2]] for g in range(m_) if (w_ == g).any()]
    out.append((ln, len(q), float(np.median(np.abs(rim[q]))), float(size[j]), float((s[q] == 1).mean()), pts))
out.sort(key=lambda v: -v[0]); f = open(A[4], "w"); f.write("line\tlength_mm\tpatches\tsheets_off\tpiece_behind_cm2\tplace\tcolumn\trow\tz\ty\tx\toff_here\n")
for i, v in enumerate(out):
    for g, q in enumerate(v[5]): z = x[q] * 2 - .5; f.write(f"{i}\t{v[0]:.1f}\t{v[1]}\t{v[2]:.2f}\t{v[3]:.2f}\t{g}\t{c[q]:.0f}\t{r[q]:.0f}\t{z[0]:.0f}\t{z[1]:.0f}\t{z[2]:.0f}\t{rim[q]:.2f}\n")
f.close(); m = np.zeros((H, W), bool); m[r[k].astype(int), c[k].astype(int)] = True; G = np.memmap(A[2] + ".g.u8", "u1", "r", shape=(H, W)); X = np.memmap(A[2] + ".xyz.f4", "f4", "r", shape=(H, W, 3)); R = np.memmap(A[2] + ".rim.u8", "u1", "w+", shape=(H, W))
for a in range(0, W, 8192):   # the step itself: two neighbours over 12 voxels apart, within 6 nodes of such patches
    lo, hi = max(a - 8, 0), min(a + 8200, W); P = np.nan_to_num(np.asarray(X[:, lo:hi])); g = np.asarray(G[:, lo:hi]) > 1; q = np.zeros(g.shape, bool)
    for ax in (0, 1): s = (np.linalg.norm(np.diff(P, axis=ax), axis=2) > 6) & np.take(g, range(1, g.shape[ax]), ax) & np.take(g, range(g.shape[ax] - 1), ax); z = [(0, 0), (0, 0)]; z[ax] = (0, 1); q |= np.pad(s, z); z[ax] = (1, 0); q |= np.pad(s, z)
    q &= nd.distance_transform_edt(~m[:, lo:hi]) <= 6; R[:, a:min(a + 8192, W)] = q[:, a - lo:a - lo + min(8192, W - a)]
R.flush(); ln = np.array([v[0] for v in out] or [0]); print(f"{len(out)} lines of {LEAST:.0f} mm and over where the number steps by a turn, {ln.sum() / 1000:.1f} m in all, {(ln > 10).sum()} over 10 mm, {(ln > 50).sum()} over 50; {size.sum():.0f} cm2 of pieces taken back, {(size > 1).sum()} over 1 cm2 with {size[size > 1].sum():.0f}; ground at the steps themselves {R.sum() * node * node / 100:.0f} cm2", flush=True)
