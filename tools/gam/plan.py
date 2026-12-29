"""plan.py OUT.txt [NAME ...]: the pieces of a gambiarra job over whole scans (tools/rent/spot.py add JOB OUT.txt): "scan z y x TAB {ct, r} TAB gigabytes" a line. A region is 2048^3 voxels of 4.8 um; a piece is one or more of them side by side,
up to 12 GB of packed scan (level 1 of the bucket's lossless copies; the listing gives the sizes, nothing is read). Regions without a shard are air and are not asked for. NAME: only these of scans.tsv, in the table's order."""
import collections, os, re, sys, json, urllib.parse as P, urllib.request as U
B = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"; PACK = "-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/"; LIM = 12e9
def listed(p):
    t = ""
    while True:
        x = U.urlopen(U.Request(B + "?list-type=2&max-keys=1000&prefix=" + P.quote(p) + t, headers={"User-Agent": "python"}), timeout=60).read().decode(); yield from re.findall(r"<Key>([^<]*)</Key>.*?<Size>(\d+)", x); m = re.search(r"<NextContinuationToken>([^<]*)", x)
        if not m: return
        t = "&continuation-token=" + P.quote(m[1])
def scans(): return [l.rstrip("\n").split("\t") for l in open(os.path.dirname(os.path.abspath(__file__)) + "/scans.tsv", encoding="utf8") if l[0] != "#"]
def main():
    G = 0; n = 0; f = open(sys.argv[1], "w", newline="\n")
    for i, (name, scroll, scan, *_) in enumerate(scans()):
        if sys.argv[2:] and name not in sys.argv[2:]: continue
        u = f"{scroll}/volumes/{scan}{PACK}1/"; s = json.loads(U.urlopen(U.Request(B + u + "zarr.json", headers={"User-Agent": "python"}), timeout=60).read()); assert s["chunk_grid"]["configuration"]["chunk_shape"] == [1024] * 3
        R = collections.Counter()
        for k, b in listed(u + "c/"): R[tuple(int(v) // 2 for v in k.split("/")[-3:])] += int(b)
        L = []; w = 0
        for r in sorted(R):   # rows along x; a piece ends with its layer
            if L and (w + R[r] > LIM or r[0] != L[-1][0]): yield_(f, i, name, u, L, w); n += 1; L = []; w = 0
            L.append(r); w += R[r]
        if L: yield_(f, i, name, u, L, w); n += 1
        G += sum(R.values()); print(name, s["shape"], len(R), "regions, %.0f GB" % (sum(R.values()) / 1e9), flush=True)
    print(n, "pieces, %.0f GB" % (G / 1e9))
def yield_(f, i, name, u, L, w): f.write("%02d-%s-%02d-%02d-%02d\t%s\t%.3f\n" % (i, name, *L[0], json.dumps(dict(ct=B + u, r=[[v * 2048 for v in r] for r in L])), max(w / 1e9, .02)))
if __name__ == "__main__": main()
