"""sheets.py CKPT PHercNNNN/segments/SHEETS OUT [quick.py's options]     the loose sheets of a stack (a public folder of tifxyz sheets: sheets.tsv, sNNN/{x,y,z}.tif, filled.png, meta.json) read with our own small ink net, both faces, by quick.py: the sheets stand side by side as one strip, 120 empty nodes between two, each stretched so that its nodes stand 8 voxels apart (as tools/atlas/way/stackin.py lays them for the readers).
OUT/large_y, OUT/small_y: quick.py's folders (large_y: the face towards large y, +n; seen as stored; small_y: turn the columns round, or it is a mirror image). OUT/sheets/sNNN-{large,small}_y.png: a map a sheet, a grey byte a pixel of 9.362 um as map.u8.zst has it (0 not read, else p = (value - 1) / 252); OUT/sheets.tsv: which mesh node a pixel is. Ground whose place is a guess (filled.png 210) is seen by the net and not answered.
--stage fetch / read as quick.py's.
--core 1: sheets out of a scroll, stored as seen from its core (their README says so): only the face towards the core is read, into OUT/core_side, sheets/sNNN-core_side.png and overview-core_side.jpg, seen as stored."""
import io, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); R = H + "/../.."; sys.path[:0] = [H, R + "/tools/atlas"]
import ct, quick
def lay(u, D):
    import tifffile; from PIL import Image; from scipy import ndimage as ndi
    t = [l.split("\t") for l in ct.fetch(u + "/sheets.tsv").decode().splitlines() if l]; S = [dict(zip(t[0], v)) for v in t[1:]]; os.makedirs(D, exist_ok=True); m = json.loads(ct.fetch(f"{u}/{S[0]['sheet']}/meta.json")); um = float(m["voxel_um"]); G2 = {90: 3, 170: 2, 210: 1}
    def one(s):
        with ThreadPoolExecutor(4) as e: b = list(e.map(lambda a: ct.fetch(f"{u}/{s['sheet']}/{a}"), ("z.tif", "y.tif", "x.tif", "filled.png")))
        x = np.stack([tifffile.imread(io.BytesIO(v)) for v in b[:3]], -1).astype("f4"); p = np.array(Image.open(io.BytesIO(b[3]))); f = x[..., 0] >= 0; g = np.zeros(p.shape, "u1"); assert p.shape == f.shape == (int(s["rows"]), int(s["cols"])), s
        for a, c in G2.items(): g[p == a] = c
        g[~f] = 0; ok = g > 1; dc = np.linalg.norm(np.diff(x, axis=1), axis=2)[ok[:, 1:] & ok[:, :-1]]; dr = np.linalg.norm(np.diff(x, axis=0), axis=2)[ok[1:] & ok[:-1]]; sc, sr = float(np.median(dc)) / 8, float(np.median(dr)) / 8
        h, w = p.shape; Y, X = int(h * sr), int(w * sc); r, c = np.mgrid[:Y, :X]; r = r / sr; c = c / sc; y = np.stack([ndi.map_coordinates(np.where(f, x[..., i], 0), (r, c), order=1) for i in range(3)], -1); q = ndi.map_coordinates(f.astype("f4"), (r, c), order=1); n = g[np.minimum(np.rint(r), h - 1).astype(int), np.minimum(np.rint(c), w - 1).astype(int)] * (q >= .999); y[n == 0] = np.nan
        return ((y + .5) / 2).astype("f4"), n.astype("u1"), sr, sc
    with ThreadPoolExecutor(12) as e: T = list(e.map(one, S))
    h = max(t[1].shape[0] for t in T); w = sum(t[1].shape[1] + 120 for t in T) - 120; x = np.full((h, w, 3), np.nan, "f4"); g = np.zeros((h, w), "u1"); at = 0; L = ["sheet\tat\trows\tcols\tstretch_rows\tstretch_cols"]
    for s, (y, n, sr, sc) in zip(S, T): a, b = n.shape; x[:a, at:at + b] = y; g[:a, at:at + b] = n; L.append(f"{s['sheet']}\t{at}\t{a}\t{b}\t{sr:.6f}\t{sc:.6f}"); at += b + 120
    v = m["volume"]; x.tofile(D + "/s.xyz.f4"); g.tofile(D + "/s.g.u8"); open(D + "/s.txt", "w").write(f"{h} {w}\n"); open(D + "/blocks.tsv", "w").write("\n".join(L) + "\n"); json.dump(dict(scroll=v.split("/")[0], um=um, core="+n", scan=f"{ct.ASH}{v.rstrip('/')}/{m.get('level', 0)}"), open(D + "/strip.json", "w")); print(len(T), "sheets, grid", h, w, "; cm2 of grade 3, 2, 1:", [round(float((g == v).sum()) * (8 * um * 1e-4) ** 2, 1) for v in (3, 2, 1)], flush=True)
def cut(d, J, B):   # the sheets (first column, rows, end column) out of map.u8.zst, a frame at a time: the whole map of 1,000 sheets would be 50 to 80 GB in memory
    import zstandard
    W = J["columns"]; M = {l: np.zeros((min(h, J["rows"]), min(r, W) - l), "u1") for l, h, r in B}
    with open(d + "/map.u8.zst", "rb") as z:
        for r0, n, at, size in J["frames"]:
            z.seek(at); a = np.frombuffer(zstandard.ZstdDecompressor().decompress(z.read(size), max_output_size=n * W), "u1").reshape(n, W)
            for l, m in M.items():
                k = min(n, len(m) - r0)
                if k > 0: m[r0:r0 + k] = a[:k, l:l + m.shape[1]]
    return M
def main():
    from PIL import Image; import strippic as sp
    a = sys.argv[1:]; ck, u, out, *o = a; FACES = [("core_side", "+n")] if "--core" in o else [("large_y", "+n"), ("small_y", "-n")]; k = o.index("--core") if "--core" in o else len(o); del o[k:k + 2]; stage = o[o.index("--stage") + 1] if "--stage" in o else ""; D = out + "/lay"; u = ct.ASH + u.rstrip("/").replace(ct.ASH, "")
    if not os.path.exists(D + "/strip.json"): lay(u, D)
    ctd = ["--ct", out + "/ct"]; Q = [sys.executable, "-u", H + "/quick.py", ck, D]
    face = lambda q, side: os.path.exists(f"{out}/{q}/times.txt") or subprocess.run([*Q, f"{out}/{q}", "--side", side, *ctd, "--pictures", "0", *o], check=True); face(*FACES[0])   # (a face that is read stays read)
    if stage == "fetch": return
    [face(*f) for f in FACES[1:]]; os.makedirs(out + "/sheets", exist_ok=True); B = [l.split("\t") for l in open(D + "/blocks.tsv").read().splitlines()[1:]]; T = ["sheet\tfile\tface\trows\tcols\tread_cm2\tover_half\tmesh_rows_a_pixel\tmesh_cols_a_pixel"]
    for q, side in FACES:
        J = json.load(open(f"{out}/{q}/map.json")); J["surface"] = u.replace(ct.ASH, ""); J["face"] = q; J["column_0"] = "the sheets stand side by side: ../sheets.tsv, lay.tsv"; json.dump(J, open(f"{out}/{q}/map.json", "w"), indent=1); f = 8 * J["scan_voxel_um"] / 9.362; M = cut(f"{out}/{q}", J, [(round(int(b[1]) * f), round(int(b[2]) * f), round(int(b[1]) * f) + round(int(b[3]) * f)) for b in B])
        def one(b):
            s = b[0]; sr, sc = map(float, b[4:6]); m = M.pop(round(int(b[1]) * f)); Image.fromarray(m).save(f"{out}/sheets/{s}-{q}.png"); k = m > 0; v = sp.half(sp.half(m, k), sp.half(m, k) > 0); return f"{s}\tsheets/{s}-{q}.png\t{q}\t{m.shape[0]}\t{m.shape[1]}\t{k.sum() * 9.362e-4 ** 2:.2f}\t{(m > 128).sum() / max(1, k.sum()):.4f}\t{1 / f / sr:.6f}\t{1 / f / sc:.6f}", sp.soft(v if side == "+n" else v[:, ::-1])
        with ThreadPoolExecutor(16) as e: V = list(e.map(one, B))
        T += [t for t, _ in V]
        for W in (6000, 12000, 24000, 48000):   # (a jpeg holds 65,500 rows: many sheets stand in longer lines)
            x = y = tall = 0; at = []
            for _, v in V:
                if x and x + v.shape[1] > W: x = 0; y += tall + 40; tall = 0
                at.append((y, x)); x += v.shape[1] + 40; tall = max(tall, v.shape[0])
            if y + tall < 30000: break
        I = np.full((y + tall, max(W, max(c + v.shape[1] for (_, c), (_, v) in zip(at, V)))), 255, "u1")
        for (r, c), (_, v) in zip(at, V): I[r:r + v.shape[0], c:c + v.shape[1]] = v
        Image.fromarray(I).save(f"{out}/overview-{q}.jpg", quality=88)
    open(out + "/sheets.tsv", "w").write("\n".join(T) + "\n"); os.replace(D + "/blocks.tsv", out + "/lay.tsv"); open(out + "/times.txt", "w").write("".join(f"{q}: " + open(f"{out}/{q}/times.txt").read() for q, _ in FACES)); print(open(out + "/times.txt").read(), flush=True); import shutil; shutil.rmtree(out + "/ct"); shutil.rmtree(D)
if __name__ == "__main__": main()
