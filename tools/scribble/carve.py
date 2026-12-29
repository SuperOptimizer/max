"""carve.py: the lines of the strip map ("scribble 2", tools/scribble/map.html) as pieces of 1536 x 1536 pixels of a fixed net over the strip, in the form of the small pieces ("scribble 1"), so that tools/atlas/painted.py carries both into the scan the same way.
carve(DOCS, RAW): DOCS {id: document}; writes RAW/ID/nodes.npz and gives back ([entries as in pieces.json], {id: documents}). Ground that lies in a strip's test band (or on test pieces of before) goes into pieces of its own, judge: true; its lines never teach. Barred ground gives nothing, whatever a document says."""
import base64, json, os, sys, zlib
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, H + "/..", H + "/../atlas"]; T = 1536; E = 192   # (nodes a piece)
def unz(s): return zlib.decompress(base64.b64decode(s))
def cells(d):
    for x, y, s in d["cells"]: yield int(x), int(y), np.bitwise_xor.accumulate(np.frombuffer(unz(s), "u1").reshape(512, 512), 0)
def carve(docs, raw):
    import ct, pieces, tiles
    P, D = [], {}; by = {}
    for d in docs.values(): by.setdefault((d["scroll"], d["unwrap"]), []).append(d)
    for (scroll, un), L in sorted(by.items()):
        S = pieces.Strip(scroll[5:]); assert S.un == un and S.um == 9.362, f"{scroll}: drawn on {un}, the table names {S.un}"; J = json.loads(S.file("strip.json", lambda: pieces.get(S.seg + "strip.json"))); assert J["core"] == "-n"; G = {}; M = {}; W = {}
        for d in L:
            if d.get("surface", "laid") != "laid": raise SystemExit(f"{d['id']}: drawn on the surface {d['surface']}: its nodes are not looked up yet")
            for s in json.loads(unz(d["lines"])): b = np.array(s["p"], float).reshape(-1, 2); [W.setdefault((q, r), []).append(s) for q in range(int(b[:, 1].min()) // T, int(b[:, 1].max()) // T + 1) for r in range(int(b[:, 0].min()) // T, int(b[:, 0].max()) // T + 1)]
            for x, y, m in cells(d):
                if not m.any(): continue
                k = x // 8192
                if k not in G: G[k] = tiles.ground(S, k)
                g = np.zeros((512, 512), "u1"); u = G[k][y // 32:y // 32 + 16, x % 8192 // 32:x % 8192 // 32 + 16]; u = np.kron(u, np.ones((32, 32), "u1")); g[:u.shape[0], :u.shape[1]] = u
                for test in (0, 1):
                    v = np.where(g == (3 if test else 1), m, 0)
                    if v.any(): a = M.setdefault((y // T, x // T, test), np.zeros((T, T), "u1")); a[y % T:y % T + 512, x % T:x % T + 512] = v
        url = J["scan"]; JJ = dict(scroll=scroll, scan=url, um=S.um, bar=S.bar, core="-n", h=S.h, w=S.w, grade=2, hold=[], air={scroll: S.air}, unwrap=S.un)
        for (i, j, test), m in sorted(M.items()):
            ID = "%s-map%s-%05d-%07d" % (scroll, "test" if test else "", i * T, j * T); d = f"{raw}/{ID}"; os.makedirs(d, exist_ok=True); a, b = i * E, j * E; I = [(r, c) for r in sorted({*range(max(0, (a - 92) // 80 * 80), min(a + E, S.h - 92) + 1, 80), S.h - 92}) if r < a + E and r + 92 > a for c in sorted({*range(max(0, (b - 92) // 80 * 80), min(b + E, S.w - 92) + 1, 80), S.w - 92}) if c < b + E and c + 92 > b]
            r0, r1, c0, c1 = min(r for r, c in I), max(r for r, c in I) + 92, min(c for r, c in I), max(c for r, c in I) + 92; x, g, t = S.nodes(r0, r1, c0, c1); np.savez_compressed(d + "/nodes.npz", x=x, g=g, t=t, r=r0, c=c0)
            s = W.get((i, j), [{}])[0]; e = m.copy(); e[1:] ^= m[:-1]; z = x[..., 0][np.isfinite(x[..., 0])] * 2 - .5; n = np.bincount(m.ravel(), minlength=6)
            P.append(dict(id=ID, scroll=scroll, unwrap=S.un, scan=url, um=S.um, size=T, node=[a, b], top=i * T, left=j * T, map_height=int(S.h * S.PX) + 8, map_width=int(S.w * S.PX) + 8, mirror=False, z=[int(z.min()), int(z.max())], judge=bool(test), strip=JJ))
            D[ID] = dict(id=ID, form="scribble 1", size=T, marks=base64.b64encode(zlib.compress(e.tobytes())).decode(), edits="", bar_ink=s.get("c", 50) / 100, bar_no_ink=s.get("l", 28) / 100, reach_mm=s.get("r", 30) / 100, source=str(s.get("s", "m")), saved=max(q["saved"] for q in L), judge=bool(test), n=len(W.get((i, j), [])), drawn_px=n[1:4].tolist(), grown_px=n[4:6].tolist())
        print(scroll, len(L), "documents of the strip map,", len(M), "pieces,", sum(k[2] for k in M), "of them on test ground", flush=True)
    return P, D
