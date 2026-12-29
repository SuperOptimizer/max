"""labels3d.py OUT.zarr CTSHAPE(z,y,x) ZONE|CANVASDIR ... [--not NAME,...] [--zmax Z] [--ring MM (.02)] [--rim MM (.15)] [--shell IN,OUT (2,1)] [--air N (6)] [--trace 0|1 (0)] [--near MM (0): blank only so near the canvas' own ink] [--jobs N (3)] [--edge CT.zarr/LEVEL]
2D ink labels on segment meshes (HercuLabels' 2D shelf, tools/hlabels.py) to the trainer's voxels: a u8 zarr on the CT's grid (8 to 10 um), 0 unknown, 1 blank on the written face
where a person said so, 2 blank only by its place (off the face), 255 ink, and OUT.zarr's coarse companion OUT-c8.zarr, the maximum over 8^3 blocks. Never a painted column through the sheet:
  - the written face is found per place (HercuLabels' face_offset; elsewhere the measured papyrus edge if steady; else, with --edge, the
    CT's own edge carried on from the cells around (tools/edge.py); else nothing, or with --trace 1 the mesh), t = outward distance from it;
  - ink: painted pixels more than --rim inside the paint's edge, and each stroke's middle line, t in [-IN, OUT] voxels: the pens were wider than the ink (tools/labwidth.py). The rim is
    unknown on the shell. blank: vouched, unpainted pixels more than --ring from paint, the same shell;
  - off the shell, under ink and blank alike: blank inside the sheet from t = -IN-2 down to its back face, at most 10 voxels; and in the air above from OUT + 2 to
    where the measured gap ends, at most --air (0: nothing is said of the air). The 2 voxels between are unknown: the depth is not known better than that. The neighbouring sheets stay unknown.
  - a voxel hit from several places takes the shell's word over the off-shell one, ink's share of the shell's samples as p.
--not NAME leaves out the canvases whose path holds NAME, =NAME the one of just that name. Earlier arguments win over later ones, voxel by voxel, but a 2 gives way to any other. Prints for each canvas its voxels and cm2, and writes OUT.tsv."""
import itertools, json, os, subprocess, sys, threading
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy import ndimage as ndi
from numcodecs import Zstd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hlabels
B = 128; Z = Zstd(5)
def un(b): return np.frombuffer(Z.decode(b), np.uint8).reshape(B, B, B).copy()
EXE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out", "splat" + (".exe" if os.name == "nt" else ""))
def up(a, i, j):
    """bilinear in a lattice, nan where a corner is"""
    return np.stack([ndi.map_coordinates(a[..., k], [i, j], order=1, mode="nearest") for k in range(a.shape[-1])], -1) if a.ndim == 3 else ndi.map_coordinates(a, [i, j], order=1, mode="nearest")
def face(c, trace):
    """the written face along the normal, a cell of 4 px, smoothed over the cells around; nan where it is not known. HercuLabels' face_offset where it was measured; elsewhere the
    papyrus edge at the place itself (written_face) where it is steady and the mesh lies on the sheet; with trace the mesh for the rest. Against the depth at which the team's
    3D maps of Paris 4 have the ink (lab, 2026-12-23, one place of 384^3): median 0, half within 1 voxel for the first, median 0, half within 1.5 for the second; the mesh is 4 off."""
    f = np.where((c.annot == 1) & (c.basis == 1), c.face, np.nan); w = np.where((c.annot == 1) & (c.steady == 1) & (c.basis != 1), c.wf, np.nan)
    if trace: f = np.where(c.annot == 1, c.face, np.nan)
    # a place that jumps from its neighbours' median is a wrong edge
    f = np.where(np.isfinite(f), f, w); k = np.isfinite(f); near = np.where(k, f, 0); m = ndi.gaussian_filter(k.astype(float), 4); u = ndi.gaussian_filter(near, 4) / np.maximum(m, 1e-6)
    k &= np.abs(f - u) < 2.5; w = k.astype(float); g = ndi.gaussian_filter(np.where(k, f, 0), 1) / np.maximum(ndi.gaussian_filter(w, 1), 1e-6); g[~k] = np.nan; return g
def samples(c, ring, rim, shin, shout, trace, ct=None, near=0):
    """yields points (n, 3), class (0 off-shell, 1 shell), ink (0, 1), weights of area"""
    n = c.normals(); px = c.pxum / 1000; H, W = c.ink.shape
    far = np.ones(c.ink.shape, bool); close = np.full(c.ink.shape, near <= 0); L, N = ndi.label(np.add.reduceat(np.add.reduceat((c.vou | c.ink).astype(np.int32), np.arange(0, H, 64), 0), np.arange(0, W, 64), 1) > 0, np.ones((3, 3)))
    core = np.zeros(c.ink.shape, bool)
    for u in ndi.find_objects(L):
        w = tuple(slice(max(v.start - 1, 0) * 64, (v.stop + 1) * 64) for v in u)
        if c.ink[w].any(): u2 = ndi.distance_transform_edt(~c.ink[w]) * px; far[w] &= u2 > ring; close[w] |= u2 <= near; e = ndi.distance_transform_edt(c.ink[w]) * px; core[w] |= (e > rim) | ((e > 0) & (e >= ndi.maximum_filter(e, 5)))
    m = c.ink & c.vou & core if (c.ink & c.vou).any() else c.ink & core; b = c.vou & ~c.ink & far & close; known = m | b
    g = face(c, trace)
    if ct: import edge; g = edge.fill(c, g * c.side, ct) * c.side
    s = c.side; bk = np.where(np.isfinite(c.bf), (c.bf - g) * s, 0)      # back face as outward distance: negative
    gap = np.where(np.isfinite(c.gap), c.gap, 0) / (1 if c.q == 1 else 1)
    n0 = max(1, int(round(c.pxum / c.um * 2)));  P = []                   # sub-pixels: half a voxel
    for y0 in range(0, H, 512):
        for x0 in range(0, W, 512):
            k = known[y0:y0 + 512, x0:x0 + 512]
            if not k.any(): continue
            i, j = np.nonzero(k); i = i + y0; j = j + x0; I = m[i, j]
            for a, e in itertools.product(range(n0), range(n0)):
                y, x = i + (a + .5) / n0 - .5, j + (e + .5) / n0 - .5; p = up(c.a, (y + 0) * c.s, (x + 0) * c.s); q = up(n, y * c.s, x * c.s) * s
                li, lj = np.clip((i // 4), 0, g.shape[0] - 1), np.clip(j // 4, 0, g.shape[1] - 1); fo, bo, ga = g[li, lj] * s, bk[li, lj], gap[li, lj]
                ok = np.isfinite(p).all(-1) & np.isfinite(fo) & (np.linalg.norm(q, axis=-1) > .5); yield p[ok], q[ok], fo[ok], bo[ok], ga[ok], I[ok]
def splat(c, ring, rim, shin, shout, trace, shape, zmax, ct=None, air="6", near="0"):
    """the canvas' chunks of 128^3 by their index, made by out/splat (src/splat.c)"""
    e = subprocess.Popen([EXE, *map(str, shape), str(zmax), str(shin), str(shout), "10", air], stdin=subprocess.PIPE, stdout=subprocess.PIPE); R = {}
    def rd():
        while h := e.stdout.read(12):
            k = [int(v) for v in np.frombuffer(h, np.int32)]; o = [32 * (v % 4) for v in k]; R.setdefault(tuple(v // 4 for v in k), np.zeros((B, B, B), np.uint8))[o[0]:o[0] + 32, o[1]:o[1] + 32, o[2]:o[2] + 32] = np.frombuffer(e.stdout.read(32 ** 3), np.uint8).reshape(32, 32, 32)
    t = threading.Thread(target=rd); t.start()
    for p, q, fo, bo, ga, I in samples(c, ring, rim, shin, shout, trace, ct, float(near)): e.stdin.write(np.column_stack([p + q * fo[:, None], q, bo, ga, I, np.zeros(len(I))]).astype(np.float32).tobytes())
    e.stdin.close(); t.join()
    if e.wait(): raise SystemExit("splat failed")
    return R
def write(p, shape, C, B):
    os.makedirs(p, exist_ok=True); json.dump(dict(zarr_format=2, shape=list(shape), chunks=[B] * 3, dtype="|u1", compressor=dict(id="zstd", level=5), fill_value=0, order="C", filters=None), open(p + "/.zarray", "w"))
    for k, v in C.items(): open(f"{p}/{k[0]}.{k[1]}.{k[2]}", "wb").write(v if isinstance(v, bytes) else Z.encode(v.tobytes()))
def one(a):
    """a canvas: zone, name, cm2 of ink and blank; its chunks, packed"""
    c = hlabels.Canvas(a[0]); A = (c.pxum * 1e-4) ** 2; row = (c.zone, c.name, round(float((c.ink & c.vou).sum() * A), 3), round(float((c.vou & ~c.ink).sum() * A), 3))
    return row, ({k: Z.encode(v.tobytes()) for k, v in splat(c, *a[1:]).items()} if c.side in (1, -1) else None)
def main():
    a = sys.argv[1:]; opt = {"--not": "", "--zmax": "999999", "--ring": ".02", "--rim": ".15", "--shell": "2,1", "--trace": "0", "--jobs": "3", "--edge": "", "--air": "6", "--near": "0"}
    for k in opt:
        if k in a: i = a.index(k); opt[k] = a[i + 1]; del a[i:i + 2]
    out, shape, no = a[0], tuple(map(int, a[1].split(","))), [t for t in opt["--not"].split(",") if t]; si, so = map(float, opt["--shell"].split(","))
    if os.path.exists(out): raise SystemExit(out + " exists")
    D = [d for z in a[2:] for d in ([z] if os.path.exists(z + "/record.json") else hlabels.canvases([z]))]; T = {}; rows = []
    D = [d for d in D if not any(os.path.basename(d) == t[1:] if t[0] == "=" else t in d for t in no) or print("left out", d)]; a = [(d, *(float(opt[k]) for k in ("--ring", "--rim")), si, so, opt["--trace"] == "1", shape, int(opt["--zmax"]), opt["--edge"], opt["--air"], opt["--near"]) for d in D]
    with ProcessPoolExecutor(int(opt["--jobs"])) as pool:
        for row, R in pool.map(one, a):
            new = [0, 0, 0]
            for k, b in (R or {}).items():
                v = un(b); t = un(T[k]) if k in T else np.zeros((B, B, B), np.uint8); e = (v > 0) & ((t == 0) | ((t == 2) & (v != 2))); t[e] = v[e]; T[k] = Z.encode(t.tobytes())
                new[0] += int((v[e] > 127).sum()); new[1] += int(((v[e] <= 127) & (v[e] != 2)).sum()); new[2] += int((v[e] == 2).sum())
            rows.append((*row, *new, "ok" if R is not None else "no written side")); print(*rows[-1], flush=True)
    write(out, shape, T, B); C = {}; cs = tuple((s + 7) // 8 for s in shape)
    for k, v in T.items():
        m = un(v).reshape(16, 8, 16, 8, 16, 8).max((1, 3, 5)); K = tuple(i // 8 for i in k); o = [16 * (i % 8) for i in k]; C.setdefault(K, np.zeros((B, B, B), np.uint8))[o[0]:o[0] + 16, o[1]:o[1] + 16, o[2]:o[2] + 16] = m
    write(out[:-5] + "-c8.zarr", cs, C, B)
    open(out[:-5] + ".tsv", "w", encoding="utf8", newline="\n").write("zone\tcanvas\tink_cm2\tblank_cm2\tink_vox\tblank_vox\tblank_by_place_vox\tnote\n" + "".join("\t".join(map(str, r)) + "\n" for r in rows))
if __name__ == "__main__": main()
