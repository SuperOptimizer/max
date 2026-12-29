"""shape(scroll, volume): z y x of a scan's level 0, from the bucket's packed copy; kept in shapes.json beside the table"""
import json, os, urllib.request
F = os.environ.get("ATLAS_SHAPES", "shapes.json"); S3 = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"; PACK = "-fast-q1-c64-v0.3.2.vcd3d.zarr"
def shape(s, v):
    d = json.load(open(F)) if os.path.exists(F) else {}
    if v not in d: d[v] = json.loads(urllib.request.urlopen(f"{S3}{s}/volumes/{v.replace('.zarr', PACK)}/0/zarr.json", timeout=60).read())["shape"]; json.dump(d, open(F, "w"))
    return d[v]
