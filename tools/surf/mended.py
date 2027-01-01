"""mended.py O OLD OUT CUT.tsv --um UM --volume NAME [--jobs 12]: a published strip (OLD: its folder's small files) after uw move (O.*): the new folder OUT, as complete as the old one but for the wraps and the one file (spiral.py, from OUT served as a mirror) and the README.
strip-NNN.tar.zst, strips.tsv, map/, overview.png and -small.jpg as tools/bench/contest/publish.py makes them, the map with the layer seam; ct/ beside the ink pictures; turn-steps.tsv with its places moved; mend.tsv: where the two parts meet now and how far the upper one went, a line a centimetre;
what speaks of places in the scan and not on the strip (centre line, section, flat slips, never-train) as it was."""
import glob, json, os, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None; A = sys.argv; O, OLD, OUT, CUT = A[1:5]; opt = lambda k, d=None: A[A.index(k) + 1] if k in A else d; um, NP = float(opt("--um")), opt("--jobs", "12"); M = os.path.dirname(os.path.abspath(__file__)) + "/../bench/p3"; PY = [sys.executable, "-W", "ignore"]; os.makedirs(OUT, exist_ok=True)
h, w = [int(v) for v in open(O + ".txt").read().split()[:2]]; cm = 8 * um * 1e-4; run = lambda *a, **k: subprocess.run([str(x) for x in a], check=True, **k); G = np.memmap(O + ".g.u8", "u1", "r", shape=(h, w)); X = np.memmap(O + ".xyz.f4", "f4", "r", shape=(h, w, 3))
b = open(O + ".plan", "rb").read(); n = np.frombuffer(b, "i8", 6); src, dr, up, lo, left = [np.frombuffer(b, t, w, 48 + 4 * w * i) for i, t in enumerate(("f4", "f4", "i4", "i4", "i4"))]; P0, C0, h0, w0 = (int(v) for v in n[2:])
if not os.path.exists(OUT + "/strips.tsv"):
    W = OUT + "/.w"; run(*PY, M + "/wholeout.py", O, W, opt("--volume"), 50, NP, env={**os.environ, "VOX": "2", "UM": str(um)}); D = sorted(glob.glob(W + "/strip-*/"))
    with ThreadPoolExecutor(6) as e: list(e.map(lambda d: subprocess.run(f"tar -C {W} -cf - {os.path.basename(d[:-1])} | zstd -q -T2 -10 -o {OUT}/{os.path.basename(d[:-1])}.tar.zst -f", shell=True, check=True), D))
    shutil.move(W + "/strips.tsv", OUT + "/strips.tsv"); shutil.rmtree(W)
if not glob.glob(OUT + "/map/unroll*"): os.makedirs(OUT + "/map", exist_ok=True); run(*PY, M + "/mappack.py", "pack", O, OUT + "/.map", NP); run("split", "-b", 1 << 28, "-d", "-a", 2, OUT + "/.map", OUT + "/map/unroll.map."); os.remove(OUT + "/.map")
cap = run(*PY, M + "/striprows.py", O, OUT + "/overview.png", "--um", um, capture_output=True, text=True).stdout.splitlines()[0]; p = Image.open(OUT + "/overview.png").convert("RGB"); p.resize((p.width // 2, p.height // 2), Image.LANCZOS).save(OUT + "/overview-small.jpg", quality=88); print(cap)
for f in ("centre-line-z-y-x.txt", "section.jpg", "flat-slips.tsv", "never-train.tsv"): shutil.copy(f"{OLD}/{f}", f"{OUT}/{f}")
shutil.copy(OLD + "/readmap.py", OUT + "/map/readmap.py"); J = json.load(open(OLD + "/impossible.json")); assert (J["h"], J["w"]) == (h0, w0); J.update(h=h, w=w); json.dump(J, open(OUT + "/impossible.json", "w"), indent=1)
# places on the strip: where they went
T = np.loadtxt(CUT, skiprows=1, dtype=int); R = np.zeros(w0, int); R[T[:, 1]] = T[:, 2]; k = np.flatnonzero(src >= 0)
L = [l.split("\t") for l in open(OLD + "/turn-steps.tsv").read().splitlines()]; ic, ir = L[0].index("column"), L[0].index("row"); o = ["\t".join(L[0])]; gone = 0
for l in L[1:]:
    c, r = int(l[ic]), int(l[ir]); top = r < R[c]; c1 = int(round(np.interp(c, src[k], k))) if top else c + C0; r1 = int(round(r + P0 + (dr[min(c1, w - 1)] if top else 0))); ok = 0 <= c1 < w and 0 <= r1 < h and (r1 < up[c1] if top else r1 >= lo[c1])
    if not ok: gone += 1; continue
    l[ic], l[ir] = str(c1), str(r1); o.append("\t".join(l))
open(OUT + "/turn-steps.tsv", "w", newline="\n").write("\n".join(o) + "\n"); print("turn steps:", len(o) - 1, "places,", gone, "on ground that is left out now")
o = ["cm_from_core\tmap_column\tupper_part_ends_at_row\tlower_part_begins_at_row\tz\tmoved_out_cm\tmoved_down_mm\tleft_out_mm"]
for c in range(0, w, max(1, round(1 / cm))):
    if src[c] < 0 or up[c] <= 0: continue
    r = np.r_[np.arange(up[c] - 1, max(up[c] - 40, -1), -1), np.arange(lo[c], min(lo[c] + 40, h))]; z = X[r, c, 0]; z = z[z == z]; o.append(f"{c * cm:.1f}\t{c}\t{up[c]}\t{lo[c] if lo[c] < h else ''}\t{z[0] * 2 - .5 if len(z) else float('nan'):.0f}\t{(c - C0 - src[c]) * cm:.2f}\t{dr[c] * cm * 10:+.2f}\t{left[c] * cm * 10:.1f}")
open(OUT + "/mend.tsv", "w", newline="\n").write("\n".join(o) + "\n")
J = json.load(open(OLD + "/strip.json")); J.update(mended="mend.tsv"); json.dump(J, open(OUT + "/strip.json", "w"), indent=1)
# the scan beside the ink pictures (tools/atlas/inkmove.py pictures: half size, the outer end at the left, cut as the strips are)
CT = np.memmap(O + ".ct.u8", "u1", "r", shape=(h, w)); f = 8 * um / 9.362 / 2; os.makedirs(OUT + "/ct", exist_ok=True); S = {}; B = {}; pw = (round((w - w0) * 2 * f) + int((w0 - 1) * 2 * f) + 1) // 2
def ct(l):
    i, a, e = int(l[0][6:]), max(0, round(w - (float(l[1]) + float(l[2])) / cm)), round(w - float(l[1]) / cm); q = np.asarray(CT[:, a:e])[:, ::-1]
    if q.any(): Image.fromarray(q).save(f"{OUT}/ct/ct-{i:03d}.jpg", quality=88); S[str(i)] = q.shape[1]; B[str(i)] = round((w - e) * f, 1)
with ThreadPoolExecutor(4) as e: list(e.map(ct, [l.split("\t") for l in open(OUT + "/strips.tsv").read().splitlines()[1:]]))
# overview.jpg: 9 half-size pixels to one, 7,800 wide, 24 between the lines
q = Image.fromarray(np.asarray(CT[:, ::-1])[::1]).resize((pw // 9, (round((h - h0) * 2 * f) + int((h0 - 1) * 2 * f) + 1) // 2 // 9), Image.BOX); q = np.asarray(q); m = -(-q.shape[1] // 7800); V = np.full((m * (q.shape[0] + 24) - 24, min(7800, q.shape[1])), 255, "u1")
for i in range(m): g = q[:, i * 7800:(i + 1) * 7800]; V[i * (q.shape[0] + 24):][:q.shape[0], :g.shape[1]] = g
Image.fromarray(V).save(OUT + "/ct/overview-ct.jpg", quality=88); z = lambda d: {k: d[k] for k in sorted(d, key=int)}
json.dump({"what": "The scan on this unwrapped surface, beside the ink pictures: ct-NNN.jpg lies under ink-NNN.jpg (f of its pixels to one, 84 pixels down), overview-ct.jpg under overview.jpg. from: where a strip begins, in pixels of the ink pictures from the outer end", "um": um, "f": round(f, 5), "top": 84, "h": h, "strips": z(S), "from": z(B), "overviews": {f"{V.shape[1]}x{V.shape[0]}": "overview-ct.jpg"}}, open(OUT + "/ct/ct.json", "w"))
g = np.zeros(4); st = 0.; sm = np.memmap(O + ".seam.u8", "u1", "r", shape=(h, w))
for a in range(0, w, 8192): g += np.bincount(np.asarray(G[:, a:a + 8192]).ravel(), minlength=4)[:4]; st += float(((np.asarray(sm[:, a:a + 8192]) > 0) & (np.asarray(G[:, a:a + 8192]) >= 2)).sum())
print(json.dumps(dict(h=h, w=w, m=w * cm / 100, high_cm=h * cm, trusted=g[3] * cm * cm, likely=g[2] * cm * cm, bridged=g[1] * cm * cm, seam_cm2=st * cm * cm, lost_cm2=float(left.sum()) * cm * cm, lost_cm_of_strip=float((left > 0).sum()) * cm, seam_mm=st * cm * cm / (((up > 0) & (lo < h)).sum() * cm) * 10, cap=cap))); print("MENDED")
