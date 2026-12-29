"""join.py PIECES OUT SCAN_LEVEL1_URL [--q 8] [--part]: the finished pieces of one scan (tools/gam/gam.py; every folder in PIECES with a piece.json) as one zarr v3, OUT: levels 0 (4.8 um) to 4, shards of 1024^3, volcomp chunks of 128^3, OME 0.5 metadata, as the volumes beside it
on ash2txt. The pieces' files are moved (levels 0 and 1) or put into shards (2 to 4). Says which regions of the scan are missing and stops if one is (--part: goes on, for a look at what is there)."""
import collections, glob, json, os, sys, urllib.request
import numpy as np
T = []
for i in range(256):
    c = i
    for _ in range(8): c = c >> 1 ^ (0x82F63B78 if c & 1 else 0)
    T.append(c)
def crc32c(b):
    c = 0xFFFFFFFF
    for v in b: c = T[(c ^ v) & 255] ^ c >> 8
    return c ^ 0xFFFFFFFF
def arr(shape, q): return dict(zarr_format=3, node_type="array", shape=shape, data_type="uint8", chunk_grid=dict(name="regular", configuration=dict(chunk_shape=[1024] * 3)), chunk_key_encoding=dict(name="default", configuration=dict(separator="/")), fill_value=0,
    codecs=[dict(name="sharding_indexed", configuration=dict(chunk_shape=[128] * 3, codecs=[dict(name="volcomp", configuration=dict(q=q))], index_codecs=[dict(name="bytes", configuration=dict(endian="little")), dict(name="crc32c")], index_location="end"))], attributes={}, dimension_names=["z", "y", "x"])
def main():
    src, out, url = sys.argv[1:4]; q = float(sys.argv[sys.argv.index("--q") + 1]) if "--q" in sys.argv else 8.; P = sorted(glob.glob(src + "/*/piece.json")); J = [json.load(open(p)) for p in P]; assert all(j["ct"] == url for j in J), "pieces of another scan"
    want = {tuple(r) for r in json.load(open(src + "/regions.json"))}; have = {tuple(r) for j in J for r in j["regions"]}; print(len(P), "pieces,", len(have), "of", len(want), "regions"); assert want == have or "--part" in sys.argv and have < want, sorted(want ^ have)[:9]
    s = json.loads(urllib.request.urlopen(urllib.request.Request(url + "zarr.json", headers={"User-Agent": "python"}), timeout=60).read())["shape"]; os.makedirs(out); n = b = 0
    for l in range(5):
        os.makedirs(f"{out}/{l}"); json.dump(arr(s, q), open(f"{out}/{l}/zarr.json", "w"), indent=1); s = [-(-v // 2) for v in s]; S = collections.defaultdict(list)
        for p in P:
            d = f"{os.path.dirname(p)}/{l}"
            for a, _, F in os.walk(d):
                for f in F:
                    if l < 2: t = f"{out}/{l}/{os.path.relpath(a, d)}/{f}".replace("\\", "/"); assert not os.path.exists(t), t; os.makedirs(os.path.dirname(t), exist_ok=True); os.rename(f"{a}/{f}", t); n += 1; b += os.path.getsize(t)
                    else: c = tuple(map(int, f.split("."))); S[tuple(v // 8 for v in c)].append((c, f"{a}/{f}"))
        for k, L in S.items():
            I = np.full((512, 2), -1, "<i8"); B = []; at = 0
            for c, f in sorted(L): z, y, x = (v % 8 for v in c); assert I[(z * 8 + y) * 8 + x, 0] < 0, f; e = open(f, "rb").read(); I[(z * 8 + y) * 8 + x] = at, len(e); at += len(e); B.append(e)
            t = f"{out}/{l}/c/{k[0]}/{k[1]}/{k[2]}"; os.makedirs(os.path.dirname(t), exist_ok=True); i = I.tobytes(); open(t, "wb").write(b"".join(B) + i + crc32c(i).to_bytes(4, "little")); n += 1; b += os.path.getsize(t)
    json.dump(dict(zarr_format=3, node_type="group", attributes=dict(ome=dict(version="0.5", multiscales=[dict(version="0.5", name=os.path.basename(out.rstrip("/")), type="downscale", axes=[dict(name=a, type="space") for a in "zyx"],
        datasets=[dict(path=str(l), coordinateTransformations=[dict(type="scale", scale=[float(2 ** l)] * 3)]) for l in range(5)], metadata=dict(source=url, codec="volcomp", net="scrollprize/ink_paris4_3d_4.8um_gambiarra", code="0: not read, else floor(10 logit) + 128, kept to 1 .. 255"))])), consolidated_metadata=None), open(out + "/zarr.json", "w"), indent=1); print(n, "files, %.2f GB" % (b / 1e9))
if __name__ == "__main__": main()
