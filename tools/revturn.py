"""revturn.py SET ...: turns the review's pictures of canvases whose rows run up the scroll by 180 degrees, so that all are read the same way up (once a canvas; noted in the meta file)"""
import json, os, sys
import numpy as np, tifffile
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hlabels, revrender as r
UP = ("0846a-prize", "0846b-chen", "p4-org")   # scrolls whose letters stand with their tops at high z
for s in sys.argv[1:]:
    f = f"{r.R}/review/meta/{s}.json"; J = json.load(open(f)); t = []
    for d in [d for z in r.S[s][2] for d in ([z] if os.path.exists(z + "/record.json") else hlabels.canvases([z]))]:
        n = os.path.basename(d)
        if n not in J or "turn" in J[n]: continue
        a = tifffile.imread(d + "/surface/z.tif").astype(float); a[a <= 0] = np.nan; up = (np.nanmedian(np.gradient(a, axis=0)) < 0) != (s in UP); J[n]["turn"] = int(up)
        if not up: continue
        t.append(n)
        for g in J[n]["regions"]:
            for x in ("-ct.jpg", "-lab.png", "-ink.png", "-map.jpg"):
                p = r.R + "/review/img/" + g["b"] + x
                if not os.path.exists(p): continue
                i = Image.open(p); i.load(); b = i.crop((0, 0, i.width, i.height - 22)).transpose(Image.Transpose.ROTATE_180); i.paste(b, (0, 0)); i.save(p, **({"quality": 82} if x[-1] == "g" and x.endswith("jpg") else {"transparency": 0, "optimize": True}))
        json.dump(J, open(f, "w"))
    json.dump(J, open(f, "w")); print(s, len(t), "turned")
