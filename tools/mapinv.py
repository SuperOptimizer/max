"""mapinv.py OUT.tsv [METADATA.json.gz]: every segment in the open-data bucket with the ink maps published for it by scan and model: the segment's mesh in the scan's voxels (the tifxyz-transformed of that volume),
its surface volumes, the maps' paths. One line a segment, scan and model. Reads the metadata alone; sizes, areas and z come from tools/mapget.py."""
import gzip, json, re, sys
M = sys.argv[2] if len(sys.argv) > 2 else "dl/s3/metadata.json.gz"; j = json.load(gzip.open(M)); N = {k: v["suffix"] for k, v in j["models"].items()}; R = []
for n, s in j["samples"].items():
    V = {k: v for k, v in s["volumes"].items()}
    for i, g in s["segments"].items():
        T = {}; L = {}
        for d in g["data"]:
            p = d["origins"][0]["path"]; v = (d.get("parameters") or {}).get("target_volume") or next((k for k in V if k in p[len(n):].split("/", 3)[-1]), None)
            if d["type"] in ("tifxyz-transformed",): T.setdefault(v, p)
            if d["type"] == "tifxyz": T.setdefault(g["original_volume_id"], p)
            if d["type"] == "layers-zarr": L.setdefault(v, p)
        for d in g["data"]:
            if d["type"] != "ink-detection": continue
            q = d.get("parameters") or {}; v = q.get("target_volume"); p = d["origins"][0]["path"]; v = v or next((k for k in V if k in p), "?")
            R.append((n, g["id"], g["suffix"] or "", v, V[v]["properties"]["pixel_size_um"] if v in V else "?", N.get(q.get("model_id"), q.get("model_id") or "?"), T.get(v, "-"), L.get(v, "-"), p))
open(sys.argv[1], "w", newline="\n").write("scroll\tsegment\tname\tscan\tum\tmodel\tmesh\tlayers\tmap\n" + "".join("\t".join(map(str, r)) + "\n" for r in R)); print(len(R))
