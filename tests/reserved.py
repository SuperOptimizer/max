"""tests/reserved.py: tools/reserved.py on small label volumes: what it lets through and what it refuses. Needs zstd on PATH"""
import json, os, re, subprocess, sys, tempfile
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, H + "/tools")
from reserved import check, reach, table
T = table(H + "/data/reserved.tsv"); assert T["20250821151737"][1] == 9829 and T["20250821151531"][1] is None
g = re.findall(r'"(PHerc\w+)": \("(\d+)", (\d+)\)', open(H + "/tools/vcbox.py").read()); assert len(g) == 13 and all(T[v][:2] == (s, int(z)) for s, v, z in g)   # the other place that knows them
with tempfile.TemporaryDirectory() as d:
    d = d.replace("\\", "/"); ct = d + "/20250821151737-9.362um.zarr/0"; os.makedirs(ct); N = [14744, 200, 200]; json.dump({"shape": N}, open(ct + "/zarr.json", "w"))
    def vol(name, zs, f=1, n=None):
        p = f"{d}/{name}"; os.makedirs(p); json.dump({"shape": n or [-(-q // f) for q in N]}, open(p + "/.zarray", "w"))
        for z in zs:
            b = bytearray(128 ** 3)
            if z >= 0: b[z % 128 * 128 ** 2 + 77] = 1
            open(f"{p}/{abs(z) // 128}.0.1", "wb").write(subprocess.run(["zstd", "-cq"], input=bytes(b), stdout=subprocess.PIPE, check=True).stdout)
        return p
    I = lambda lab, ct=ct, text="scroll:PHerc0358 20250821151737 x", maps="-", co="-": ["a", ct, maps, co, "-", "1", "9.362", text, lab, "1"]
    ok = lambda w: check(T, w)[0] is None
    low = vol("low", [500, 9317]); assert ok(I(low)) and ok(I(low + "," + vol("lowc", [9317 // 8], 8)))
    last = (9829 - reach(0, 9.362)) // 128 * 128 - 1; assert ok(I(vol("last", [last]))) and not ok(I(vol("over", [last + 1])))   # the last cell a crop may be centred in, and the next
    assert ok(I(vol("empty", [500, -14000])))   # a chunk without a label is none
    assert not ok(I(vol("in", [500, 12000]))) and not ok(I(low + "," + vol("inc", [12000 // 8], 8))) and not ok(I(vol("grid", [500], 1, [14000, 200, 200])))
    assert not ok(I(low, maps="m.zarr")) and not ok(I(low, co="c")) and not ok(I("-"))
    assert not ok(I(low, text="scroll:PHerc0841 20250821151531 x")) and not ok(I(low, text="scroll:PHerc0841 20250821151737 x")) and not ok(I(low, ct=ct[:-1] + "1"))
    N2 = lambda i, s: I(low, ct=f"/x/{i}-9um.zarr/0", text=f"scroll:{s} {i} x"); assert ok(N2("20250821151531", "PHerc0841")) and not ok(N2("20990101000000", "PHerc0841")) and not ok(N2("20250821151531", "PHerc1203"))   # nothing barred; a scan nobody has looked at; a text that names another scroll
    F = lambda k: I(low, ct=f"/x/{k}/ct.zarr", text="fragment PHercParis2Fr47 DLS"); assert ok(F("frag1")) and not ok(F("frag5"))
print("ok")
