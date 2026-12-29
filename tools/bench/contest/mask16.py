"""mask16.py S [--reserved-read]: pkg/S-mask.bin of a scroll whose settings (pkg/S.json) are there but not its mask: level 4 of its uploaded scan (blocks of 16 voxels) at or over the settings' grey, up to the bar; with --reserved-read also pkg/S-RESERVED-mask.bin, up to the scan's end (unwrapping and reading only)"""
import sys, os, json, subprocess, urllib.request, numpy as np
S = sys.argv[1]; os.chdir("/root"); C = json.load(open(f"pkg/{S}.json")); U = C["url"].replace(".zarr/0/", ".zarr/4/"); assert "/volcomp/" in U; D = f"/root/l4-{S}/"
get = lambda f: urllib.request.urlopen(U + f, timeout=300).read(); J = json.loads(get("zarr.json")); n = J["shape"]; c = J["chunk_grid"]["configuration"]["chunk_shape"]; open((os.makedirs(D, exist_ok=True), D)[1] + "zarr.json", "w").write(json.dumps(J))
for z in range(-(-n[0] // c[0])):
    for y in range(-(-n[1] // c[1])):
        for x in range(-(-n[2] // c[2])): os.makedirs(f"{D}c/{z}/{y}", exist_ok=True); open(f"{D}c/{z}/{y}/{x}", "wb").write(get(f"c/{z}/{y}/{x}"))
subprocess.run(["bin/vcbox", D, "0", "0", "0", *map(str, n), f"/dev/shm/l4-{S}", "8"], check=True); A = np.fromfile(f"/dev/shm/l4-{S}", "u1").reshape(n); os.remove(f"/dev/shm/l4-{S}"); b = -(-C["bar"] // 16)
def out(f, m): open(f, "wb").write(b"mask 16 %d %d %d\n" % m.shape + m.tobytes()); print(f, m.shape, "share", round(float(m.mean()), 4), "slices with papyrus", *(np.flatnonzero(m.any((1, 2)))[[0, -1]] * 16))
m = (A >= C["mask"]).astype("u1"); out(f"pkg/{S}-mask.bin", m[:b]); "--reserved-read" in sys.argv and out(f"pkg/{S}-RESERVED-mask.bin", m)
