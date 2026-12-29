"""check.py DIR RESERVED.tsv FILE.parquet ..: before a piece of the publication goes up (docs/labels.md). Every patch: one of the corpus'; its highest vertex (from the corpus' own grid, DIR/xyz) below the first barred z of its scan (data/reserved.tsv); a scan of
a prize papyrus that is not in that file is refused; maps of the size of the flat picture, read exactly where the mask says so; no map that is one value. Prints OK and the counts, or the first fault and ends with 1"""
import os, re, sys
import numpy as np, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
A_ = sys.argv[:]; sys.argv[1:] = A_[1:2]; from xyz import dec   # (xyz.py takes its folder from the command line)
sys.argv = A_
D, F = sys.argv[1], sys.argv[3:]; PRIZE = {"PHerc0125", "PHerc0191", "PHerc0211", "PHerc0257", "PHerc0268", "PHerc0358", "PHerc0800", "PHerc0813", "PHerc0826", "PHerc1203", "PHerc1218", "PHerc1447", "PHerc1545"}
BAR = {l.split("\t")[0]: l.split("\t") for l in open(sys.argv[2], encoding="utf8") if l.strip() and l[0] != "#"}
AT = {}
for i in range(59):
    for t in pq.read_table(f"{D}/parts/{i}.parquet", columns=["id", "file", "row", "scan", "scroll"]).to_pylist(): AT[t["id"]] = t
IX = {}; UV = {}
def top(t):
    if t["file"] not in IX: IX[t["file"]] = {int(r[0]): r for r in np.load(f"{D}/xyz/{t['file']}.idx.npy")}
    _, o, h, w, n = map(int, IX[t["file"]][t["row"]])
    with open(f"{D}/xyz/{t['file']}.bin", "rb") as f: f.seek(o); g = dec(f.read(n), h, w)
    return g[2].max() / 64
def size(t):
    if t["file"] not in UV: UV[t["file"]] = {int(r[0]): (int(r[5]), int(r[6])) for r in np.load(f"{D}/uv/{t['file']}.idx.npy")}
    return UV[t["file"]][t["row"]]
for p in F:
    T = pq.read_table(p); near = 1e9; share = []
    for r in T.to_pylist():
        t = AT[r["id"]]; s = r["scroll"]; bad = lambda m: sys.exit(f"REFUSED {p} {r['id']}: {m}")
        if s != t["scroll"] or r["scan"] != t["scan"]: bad("not the corpus' patch")
        q = re.findall(r"(?<!\d)20\d{12}(?!\d)", r["scan"]); b = BAR.get(q[0]) if q else None
        if s in PRIZE and (b is None or b[1] != s or not b[2].isdigit()): bad("a prize papyrus with no bar for this scan")
        if b and b[2].isdigit():
            z = top(t); near = min(near, (int(b[2]) - z) * float(b[5]) / 1000)
            if z >= int(b[2]): bad(f"reaches z {z}, barred from {b[2]}")
        n = r["width"] * r["height"]; m = np.frombuffer(r["mask"], np.uint8)
        if (r["width"], r["height"]) != size(t) or len(m) != n: bad("size")
        for k in r:
            if k[-4:] in ("_pos", "_neg"):
                v = np.frombuffer(r[k], np.uint8)
                if len(v) != n or ((v > 0) != (m > 0)).any(): bad(f"{k}: read where the mask is not, or the other way round")
                if v[m > 0].min() == v.max() and k[:2] != "ks": bad(f"{k}: one value")
        share.append((m > 0).mean())
    print("OK", os.path.basename(p), T.num_rows, "patches; read %.2f of the picture; nearest to a bar %s" % (np.mean(share), "%.1f mm" % near if near < 1e9 else "none there"), flush=True)
