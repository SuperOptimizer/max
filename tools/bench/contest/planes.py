# planes.py S OUT Z [Z ..]: the scan's pieces (level 1) that the planes Z cross, as lay/raw3 keeps them, for sheetlook.py
import sys, os, json; from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "/root/max/tools/uw/geocheck"); os.environ["SCANLIB"] = "/root/geotool/scan.so"; import geocheck as G
S, O = sys.argv[1:3]; d = json.load(open(f"/root/pkg/{S}.json")); u = (d.get("l1") or d["url"].replace(".zarr/0/", ".zarr/1/")).rstrip("/"); s = G.Scan(u, G.lib()); n = [-(-a // 128) for a in s.shape]; os.makedirs(O, exist_ok=True); ex = ThreadPoolExecutor(8)
for z in sorted({int(a) // 2 // 128 for a in sys.argv[3:]}):
    V = s.layer(z, [(y, x) for y in range(n[1]) for x in range(n[2])], ex); [v.tofile(f"{O}/{a}_{b}_{c}") for (a, b, c), v in V.items()]; print(z, len(V), round(s.got / 1e9, 2), "GB", flush=True)
