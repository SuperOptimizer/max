"""wsmpic.py cross UW ZARR S.npy UMB.txt Z OUT.png [HALF CY CX [ZOOM]]    a CT slice (level-2 voxels) with the field's whole turns drawn on it; HALF: the half side of a crop about CY CX (offsets from the centre line)
wsmpic.py sheet UW ZARR S.npy UMB.txt TURN Z0 NZ OUT.png [SENSE]     one wrap flattened: rows z, columns arc length at the wrap's mean radius; the CT averaged over 3 voxels about the sheet; below it the radius' departure from its mean
S as tools/wsmfull.py makes it. On a sheet S - SENSE x angle / 2 pi is constant: a wrap is the radius where S = TURN + SENSE x angle / 2 pi. The slice's box is read by `uw box`."""
import sys, os, subprocess, tempfile, numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
Z0, DZ, NT, DR = 616, 8, 1024, 3.; TAU = 2 * np.pi
def box(uw, z, o, n):
    t = os.path.join(tempfile.gettempdir(), f"wsmpic{os.getpid()}.u8"); subprocess.run([uw, "box", z, *map(str, o), *map(str, n), t], check=True, stdout=subprocess.DEVNULL); b = np.fromfile(t, np.uint8).reshape(n); os.remove(t); return b
def centre(U, z): return np.interp(z, U[:, 0], U[:, 1]), np.interp(z, U[:, 0], U[:, 2])
def cross(uw, zr, s, u, z, out, half=None, cy=0, cx=0, zoom=1):
    z = int(z); U = np.loadtxt(u); uy, ux = centre(U, z); S = np.load(s, mmap_mode="r"); i = min(max(int(round((z - Z0) / DZ)), 0), len(S) - 1); P = np.array(S[i]); P = np.concatenate([P, P[:1]], 0)
    if half: h = int(half); y0, x0 = int(uy + float(cy)) - h, int(ux + float(cx)) - h; n = 2 * h
    else: y0 = x0 = 0; n = 3936
    y0, x0 = max(0, min(y0, 3941 - n)), max(0, min(x0, 3941 - n)); C = box(uw, zr, (z, y0, x0), (1, n, n))[0]; q = int(zoom)
    if q > 1: C = C.repeat(q, 0).repeat(q, 1)
    g = (np.arange(n * q) + .5) / q - .5; Y, X = np.meshgrid(g + y0 - uy, g + x0 - ux, indexing="ij"); r = np.hypot(Y, X); th = np.mod(np.arctan2(Y, X), TAU) / TAU
    F = map_coordinates(P, [th * NT, np.minimum(r / DR, P.shape[1] - 1.01)], order=1, mode="nearest"); F[r > DR * (P.shape[1] - 1)] = np.nan; F = F + th; k = np.floor(F); e = np.zeros(F.shape, bool)
    for a in (0, 1):   # a whole turn between two pixels; not the ray where the number itself steps
        d = np.diff(k, axis=a) != 0; j = np.abs(np.diff(F, axis=a)) < .5; b = d & j; sl = [slice(None)] * 2; sl[a] = slice(0, -1); e[tuple(sl)] |= b
    lo, hi = np.percentile(C[C > 0], [2, 99.5]) if (C > 0).any() else (0, 255); G = np.clip((C.astype(np.float32) - lo) / max(hi - lo, 1), 0, 1); I = (np.stack([G] * 3, 2) * 255).astype(np.uint8)
    col = np.array([[255, 60, 40], [255, 200, 0], [0, 200, 255], [120, 255, 80], [230, 90, 255]], np.uint8); m = np.nan_to_num(np.rint(F)).astype(int) % 5; I[e] = col[m[e]]; I = Image.fromarray(I)
    if I.width > 2000: I = I.resize((1968, 1968), Image.BOX)
    I.save(out); print(out, "z", z, "box", y0, x0, n, "centre", round(uy), round(ux))
def sheet(uw, zr, s, u, turn, z0, nz, out, sense=-1):
    turn, z0, nz, sense = float(turn), int(z0), int(nz), float(sense); U = np.loadtxt(u); S = np.load(s, mmap_mode="r"); i0, i1 = (z0 - Z0) // DZ, -(-(z0 + nz - Z0) // DZ) + 1; R = np.full((i1 - i0, NT), np.nan); t = turn + sense * np.arange(NT) / NT
    for i in range(i0, i1):
        d = np.array(S[i]) - t[:, None]; x = (d[:, :-1] <= 0) & (d[:, 1:] > 0); j = x.argmax(1); a, b = d[np.arange(NT), j], d[np.arange(NT), j + 1]; R[i - i0] = np.where(x.any(1), DR * (j - a / (b - a)), np.nan)   # (the innermost crossing)
    ok = np.isfinite(R); m = np.nanmean(R); W = int(TAU * m); z = z0 + np.arange(nz); th = np.arange(W) / W * NT; R2 = np.concatenate([R, R[:, :1]], 1); zi, ti = np.meshgrid((z - Z0) / DZ - i0, th, indexing="ij"); r = map_coordinates(np.where(np.isfinite(R2), R2, m), [zi, ti], order=1); good = map_coordinates(np.isfinite(R2).astype(float), [zi, ti], order=1) > .99
    uy, ux = centre(U, z); c, sn = np.cos(th / NT * TAU), np.sin(th / NT * TAU); y, x = uy[:, None] + r * sn, ux[:, None] + r * c; o = [z0, max(0, int(y.min()) - 3), max(0, int(x.min()) - 3)]; n = [nz, min(3941, int(y.max()) + 5) - o[1], min(3941, int(x.max()) + 5) - o[2]]; C = box(uw, zr, o, n); V = 0
    for k in (-1, 0, 1): V = V + map_coordinates(C, [np.repeat((z - z0)[:, None], W, 1), y - o[1] + k * sn, x - o[2] + k * c], order=1, output=np.float32) / 3
    V[~good] = 0; lo, hi = np.percentile(V[good], [1, 99.7]); A = np.clip((V - lo) / (hi - lo), 0, 1) * 255; D = np.clip((r - np.mean(r, 0)) / 40 + .5, 0, 1) * 255; D[~good] = 0
    Image.fromarray(np.concatenate([A, np.full((6, W), 255), D]).astype(np.uint8)).save(out); st = np.abs(np.diff(R, axis=0)); print(f"{out}: turn {turn:g}, mean radius {m:.0f} voxels, {W} x {nz}; found {ok.mean():.3f}; radius steps over 8 voxels between rows 8 apart {np.nanmean(st > 8):.4f}")
{"cross": cross, "sheet": sheet}[sys.argv[1]](*sys.argv[2:])
