"""finish.py gather S MOVED D | raw D | tables S D | say D: finish.sh's helpers.
gather: D/m/s.*: the mover's files as they are, and the layers it does not carry (grit kind sup two sure held jump wall x) from /root/S/lay or the kit /root/in/S; "x", every 4th node, is spread out; D/m/layers: their names
raw: trueflat.py's .npy files of D/lay/n as D/lay/s.EXT (g0 too, x thinned again)
tables: turn-steps.tsv and the other figures of the laying in D/lay, rows and columns on the new sheet
say: what the finishing did, in cm2"""
import sys, os, json, shutil, subprocess, numpy as np
W = sys.argv[1]; um = float(os.environ.get("UM", 9.362)); mm2 = (8e-3 * um) ** 2 / 100; OWN = ("ct", "rim", "air", "moved", "state"); OLD = ("grit", "kind", "sup", "two", "sure", "held", "jump")
def shape(o): v = open(o + ".txt").read().split(); return int(v[0]), int(v[1])
def find(S, e):   # a layer of the laying: plain in /root/S/lay, or packed in the kit
    for p in (f"/root/{S}/lay/s.{e}", f"/root/in/{S}/s.{e}"):
        if os.path.exists(p): return np.fromfile(p, "u1")
        if os.path.exists(p + ".zst"): return np.frombuffer(subprocess.run(["zstd", "-dcq", p + ".zst"], stdout=subprocess.PIPE, check=True).stdout, "u1")
if W == "gather":
    S, MV, D = sys.argv[2:5]; h, w = shape(MV + "/s"); T = next((q for q in (f"/root/{S}/lay/s.txt", f"/root/in/{S}/s.txt") if os.path.exists(q) and shape(q[:-4]) == (h, w)), MV + "/s.txt"); shutil.copy(T, D + "/m/s.txt"); L = ["g"]   # the laying's own corner: the mover writes 0 0, and with that fibstep.py looks a place's turn up beside it
    for e in ("xyz.f4", "g.u8", *[f"{x}.u8" for x in OWN]):
        assert os.path.getsize(f"{MV}/s.{e}") == h * w * (12 if e == "xyz.f4" else 1), e; q = f"{D}/m/s.{e}"; os.path.lexists(q) and os.remove(q); os.symlink(f"{os.path.abspath(MV)}/s.{e}", q)
    L += OWN; g = np.fromfile(D + "/m/s.g.u8", "u1")
    air = np.fromfile(D + "/m/s.air.u8", "u1") > 0; q = air & (g >= 2); atall = [int((air & (g == n)).sum()) for n in (3, 2, 1)]   # ground over air is bridged; where only a third was moved, the part below came with its grades as laid
    if q.any(): g[q] = 1; os.remove(D + "/m/s.g.u8"); g.tofile(D + "/m/s.g.u8"); print(f"over air and still graded: {q.sum() * mm2:.1f} cm2, bridged now")
    for e in OLD:
        a = find(S, e + ".u8")
        if a is None: print("no layer", e); continue
        assert a.size == h * w, (e, a.size); a = a.copy()
        if e == "sure": a[g < 2] = 0
        a.tofile(f"{D}/m/s.{e}.u8"); L.append(e)
    p = next((q for q in (f"/root/geo/{S}/g.u8", f"/root/in/{S}/geo-g.u8.zst") if os.path.exists(q)), None)   # the grades before geocheck's marks: ground marked for its shape alone gets its place back (lowgrade.py, DOUBT)
    if p:
        a = np.fromfile(p, "u1") if p[-1] == "8" else np.frombuffer(subprocess.run(["zstd", "-dcq", p], stdout=subprocess.PIPE, check=True).stdout, "u1")
        if a.size == h * w: np.where((g == 1) & (a >= 2) & ~air, 2, 0).astype("u1").tofile(D + "/m/s.pre.u8"); L.append("pre")
        else: print("grades before the marks: another size", a.size, h * w)
    else: print("no grades from before the marks")
    x = find(S, "x.u8")
    if x is not None: np.repeat(np.repeat(x.reshape(-(-h // 4), -(-w // 4)), 4, 0), 4, 1)[:h, :w].tofile(D + "/m/s.x4.u8"); L.append("x4")
    J = find(S, "air.json"); J = json.loads(bytes(J)) if J is not None else {}; N = json.load(open(MV + "/s.air.json")); was = J.get("cm2") or {k: [round(n * mm2, 2)] for k, n in zip(("trusted", "likely"), atall)}; J.update(N); s_ = sum(v[0] for v in J["cm2"].values()); all_ = sum(atall) * mm2
    if abs(all_ - s_) > .1 * all_ + 1:   # the mover counted the part that it moved: the whole strip by its layer, what had been followed there as the laying counted it
        J["cm2"] = {k: [was[k][0] if k != "bridged" else 0, *J["cm2"][k][1:]] for k in ("trusted", "likely", "bridged")}; J["cm2"]["bridged"][0] = round(max(all_ - was["trusted"][0] - was["likely"][0], 0), 2); print(f"air: {s_:.0f} cm2 in the moved part, {all_:.0f} in the whole strip")
    J.setdefault("wall", {"cm2": [0, 0], "followed": 0, "even_inside": 0, "rough": 0}); json.dump(J, open(D + "/lay/s.air.json", "w")); open(D + "/m/layers", "w").write(" ".join(L)); print(h, w, L)
if W == "raw":
    D = sys.argv[2]; n = D + "/lay/n"; h, w = shape(n)
    for e in open(D + "/m/layers").read().split() + ["xyz"]:
        a = np.load(f"{n}.{e}.npy", "r"); assert a.shape[:2] == (h, w), e; a = a[::4, ::4] if e == "x4" else a; np.ascontiguousarray(a).tofile(f"{D}/lay/s.{'x' if e == 'x4' else e}.{'f4' if e == 'xyz' else 'u8'}.part"); os.rename(f"{D}/lay/s.{'x' if e == 'x4' else e}.{'f4' if e == 'xyz' else 'u8'}.part", f"{D}/lay/s.{'x' if e == 'x4' else e}.{'f4' if e == 'xyz' else 'u8'}"); os.remove(f"{n}.{e}.npy")
    open(D + "/lay/s.txt", "w").write(f"{h} {w} 0 0 4\n"); shutil.copy(D + "/lay/s.g.u8", D + "/lay/s.g0.part"); os.rename(D + "/lay/s.g0.part", D + "/lay/s.g0.u8")
if W == "tables":   # a node (r, c) of the old sheet lies at (r, c) + its shift, less the corner that put gave the new one
    from scipy.ndimage import distance_transform_edt
    S, D = sys.argv[2:4]; Z = np.load(D + "/m/s.flat.npz"); U = Z["U"].astype("c16"); Q = int(Z["Q"]); H, V = U.shape; d = U - (np.arange(V)[None] + 1j * np.arange(H)[:, None]); no = np.isnan(d.real); i = distance_transform_edt(no, return_distances=False, return_indices=True); d = d[tuple(i)] * Q
    r0, c0 = int(np.floor(min(d.imag[0].min(), 0))), int(np.floor(min(d.real[:, 0].min(), 0))); at = lambda r, c: (lambda e: (r + e.imag - r0, c + e.real - c0))(d[np.clip(np.asarray(r).astype(int) // Q, 0, H - 1), np.clip(np.asarray(c).astype(int) // Q, 0, V - 1)]); np.save(D + "/lay/corner.npy", [r0, c0])
    src = lambda n: next((p for p in (f"/root/{S}/lay/{n}", f"/root/in/{S}/{n}") if os.path.exists(p)), None); p = src("turn-steps.tsv"); T = [l.rstrip("\n").split("\t") for l in open(p)]; hd = T[0]; print("turn-steps columns:", hd)
    R = [i for i, n in enumerate(hd) if "row" in n]; C = [i for i, n in enumerate(hd) if "col" in n]; assert len(R) == len(C) and R, hd
    for l in T[1:]:
        for a, b in zip(R, C):
            y, x = at(float(l[a]), float(l[b])); l[a], l[b] = f"{float(y):.0f}", f"{float(x):.0f}"
    open(D + "/lay/turn-steps.tsv", "w").write("\n".join("\t".join(l) for l in T) + "\n")
    for n in ("turn-steps.txt", "quirks.txt", "redkind.txt", "gate.txt", "faces.tsv", "slip-flat.tsv", "sec-turns.jpg", "figs.txt"):
        q = src(n); q and shutil.copy(q, D + "/lay/" + n); q or print("not there:", n)
    os.path.exists(D + "/m/fibstep.txt") and shutil.copy(D + "/m/fibstep.txt", D + "/lay/fibstep.txt")
if W == "say":
    D = sys.argv[2]; h, w = shape(D + "/lay/s"); f = lambda e: np.memmap(f"{D}/lay/s.{e}.u8", "u1", "r", shape=(h, w)); T = np.zeros(8); A = []
    for r in range(0, h, 64):
        g, m, s = (np.asarray(f(e)[r:r + 64]) for e in ("g", "moved", "state")); k = g > 1; T += [(g == 3).sum(), (g == 2).sum(), (g == 1).sum(), (k & (m >= 16)).sum(), (k & (m >= 32) & (m < 255)).sum(), (k & (m >= 64) & (m < 255)).sum(), (k & (m == 255)).sum(), (k & (s == 2)).sum()]
    a = T * mm2; k = a[0] + a[1]; print(f"trusted {a[0]:.0f}, likely {a[1]:.0f}, bridged {a[2]:.0f} cm2; of followed ground moved by more than 2 voxels {a[4] / k:.3f}, 4 voxels {a[5] / k:.3f}, not there before {a[6]:.1f} cm2, laid over a small hole {a[7]:.1f} cm2")
