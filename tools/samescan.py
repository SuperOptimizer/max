"""samescan.py: is each scan copy we train on (dl/ct, the volcomp mirror) voxel for voxel the Challenge's own (the open bucket's raw zarr)? One 128^3 chunk a scan, near a label, as it is and flipped along each axis
within the whole volume's extent is not needed: a flip would show as no correlation in place. Prints the correlation and the mean difference in grey levels."""
import glob, json, os, sys, urllib.request, re
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from zr import read
B = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"; SC = {"20250728140407": "PHerc0139", "20250821151531": "PHerc0841", "20250521151225": "PHerc1451", "20250804134230": "PHerc0814", "20250521125136": "PHerc0009B", "20250820143440": "PHerc0500P2", "20251217075048": "PHerc1667", "20260411134726": "PHercParis4", "20250728152254": None, "20250804142305": None, "20250821151737": None}
S = json.load(__import__("gzip").open("dl/s3/metadata.json.gz"))["samples"]; own = {v: s for s, x in S.items() for v in x["volumes"]}
for d in sorted(glob.glob("dl/ct/*.zarr")):
    n = os.path.basename(d); v = n.split("-")[0]; s = own.get(v)
    if not s: print(n, "not in the bucket's list"); continue
    for lv in sorted(x for x in os.listdir(d) if x in "012"):
        fs = sorted(glob.glob(f"{d}/{lv}/c/*/*/*"), key=os.path.getsize); done = 0
        for f in fs[::-1][:4]:
            k = np.array([int(t) for t in f.replace("\\", "/").split("/")[-3:]]) * 1024 + 512
            try: b = urllib.request.urlopen(f"{B}{s}/volumes/{n}/{lv}/%d/%d/%d" % tuple(k // 128), timeout=60).read()
            except Exception as e: print(n, lv, "chunk not served:", e); break
            if len(b) != 128 ** 3: print(n, lv, "packed otherwise", len(b)); break
            a = np.frombuffer(b, np.uint8).reshape(128, 128, 128).astype(float); c = read(f"{d}/{lv}", *map(int, k // 128 * 128), 128, 128, 128).astype(float)
            if a.std() < 5: continue
            print(s, n[:14], "level", lv, "correlation %.4f, y mirrored within the chunk %.3f, mean difference %.2f" % (np.corrcoef(a.ravel(), c.ravel())[0, 1], np.corrcoef(a[:, ::-1].ravel(), c.ravel())[0, 1], np.abs(a - c).mean())); done = 1; break
