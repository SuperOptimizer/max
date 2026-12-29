"""flatup.py NAME [--once] < LOGIN: tiles.py's files of a strip, as they get ready, beside the unwrap on ash2txt (SCROLL/segments/UNWRAP/flat/), through tools/atlas/pub.py's calls and by its rules (the login comes on stdin and stays in memory; only on a machine whose host is verified). Runs beside tiles.py, clears each file away once it is read back the same, and ends when that has written its last stretch. --once: what is ready now.
For each it prints "GROUND K PNG": where one may draw there (tiles.ground, 80 greys a step; base64), which mapsite.py takes on the laptop.
A stretch comes first, is read back over HTTPS (sha256), and only then stands in index.json: a page that reads the index never finds a stretch that is not there."""
import base64, io, json, os, sys, time
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H + "/../atlas", H]
import pub, pieces, tiles
from PIL import Image
W = os.environ["SCRIB"]
README = """# {scroll}, the whole strip as a flat map

The scan along our unwrap `{unwrap}`, and beside it what three ink nets answer, cut into tiles, so that a page can show any part of the {m:.1f} m at any size without loading the rest.

| file | what it is |
|---|---|
| `index.json` | size of the strip, which stretches are there, where the nets see most ink (`ink`: 16 shares for each stretch) |
| `kKKKK.flat` | columns 8192 K to 8192 (K + 1) of the strip, all rows, all tiles of 512 x 512 pixels |

- One pixel is one voxel of the scan ({um} um): pixel i lies at row or column i / 8 of the unwrap's grid. Column 0 is at the core. To see the written side as a reader does, turn the picture left to right.
- A `.flat` file begins with `FLAT1 `, ten digits and a newline. The digits say how long the head is. The head is JSON: `lens` gives for each layer and level the length of every tile, row by row; 0 means that nothing is there. The tiles follow one after another in the order of the head. The server answers byte ranges, so one tile can be read alone.
- Layers: `s` the surface, mean of three voxels across it (levels 0 to 5, WebP). `a` and `b` lie 56 and 28 um behind it, `d` and `e` 28 and 56 um before it (levels 1 to 3, WebP). A pixel of level l covers 2^l pixels. Grey is spread between the two values of `grey` in the index.
- Layer `n` holds the ink nets: red is Reader V3, green Reader V4, blue Studio, none of them mixed with another (levels 1 to 5, WebP without loss; 0 not read, otherwise 1 + 254 p). These are answers of nets, not ink that a person has seen.
- `surface` in the index says which surface the picture was drawn on: `laid` is the unwrap as it stands in this folder.

Scan: `{scan}`. Made by tools/scribble/tiles.py.
"""
def main(n, once):
    S = f"{W}/flat/{n}"; pub.init(sys.stdin.read()); T = None; up = {}; t0 = time.time(); b = 0; P = pieces.Strip(n)
    while True:
        end = once or os.path.exists(S + "/done"); I = json.load(open(S + "/index.json")) if os.path.exists(S + "/index.json") else {"done": {}}; new = [k for k in I["done"] if k not in up]
        if new and T is None:
            T = f"{pub.TOP}{I['scroll']}/segments/{I['unwrap']}/flat"; assert pub.OK.fullmatch(T[len(pub.TOP):]) and "-RESERVED" not in T; pub.private(T); pub.mkdirs(T); O = json.loads(pieces.get(pub.WEB + T + "/index.json", none=True) or b"{}")
            if O.get("surface", "laid") == I.get("surface", "laid"): up = {k: v for k, v in O.get("done", {}).items() if not os.path.exists(f"{S}/" + (v.get("file") or "k%04d.flat" % int(k)))}; new = [k for k in new if k not in up]   # (there already, and cleared away here)
            open(S + "/README.md", "w").write(README.format(m=I["width"] * I["um"] / 1e6, **I))
        for k in new:
            f = I["done"][k].get("file") or "k%04d.flat" % int(k); t = time.time(); r = pub.put(f"{S}/{f}", f"{T}/{f}", False)
            if r != "there" and not pub.same(f"{S}/{f}", f"{T}/{f}"): raise SystemExit(f + " is not the same read back")
            up[k] = I["done"][k]; z = os.path.getsize(f"{S}/{f}"); b += z; J = {**I, "surface": I.get("surface", "laid"), "done": up}; open(S + "/index.up", "w").write(json.dumps(J, separators=(",", ":")))
            for a, c in (("README.md", "README.md"), ("index.up", "index.json")):
                assert not pub.BAD.search(open(f"{S}/{a}", "rb").read()); pub.put(f"{S}/{a}", f"{T}/{c}", True)
            g = io.BytesIO(); Image.fromarray(tiles.ground(P, int(k)) * 80).save(g, "PNG", optimize=True); print("GROUND", k, base64.b64encode(g.getvalue()).decode(), flush=True)
            print(time.strftime("%T", time.gmtime()), r, f, "%.1f MB, %.0f s; %d there, %.2f GB" % (z / 1e6, time.time() - t, len(up), b / 1e9), flush=True)
            if not once: os.remove(f"{S}/{f}")   # (read back the same: the machine's disk is small)
        if end and not new: print("UP", len(up), "stretches,", b, "bytes,", "%.0f s" % (time.time() - t0), pub.WEB + (T or "") + "/", flush=True); return
        if not new: time.sleep(5)
if __name__ == "__main__": main(sys.argv[1], "--once" in sys.argv)
