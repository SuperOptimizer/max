"""tmaps.py TRANSFORMS MAPS.json: the way from each scroll's old scan to its vctomo reconstruction (vctomo-align's transform.json, SCROLL/NEW-to-OLD/), as the affine that fits its landmarks best, into the list of ways stream.py keeps forbidden ground with. Ways that are there stay."""
import json, os, sys
import numpy as np
T, M = sys.argv[1:3]; E = json.load(open(M)) if os.path.exists(M) else {}
for s in sorted(os.listdir(T)):
    for d in sorted(os.listdir(f"{T}/{s}")):
        if "-to-" not in d or not os.path.exists(f"{T}/{s}/{d}/transform.json"): continue
        new, old = d.split("-to-"); J = json.load(open(f"{T}/{s}/{d}/transform.json")); f = np.array(J["fixed_landmarks"], float)[:, ::-1]; k = [q for q in J if "landmark" in q and q != "fixed_landmarks"][0]; m = np.array(J[k], float)[:, ::-1]
        B = np.linalg.lstsq(np.column_stack([f, np.ones(len(f))]), m, rcond=None)[0].T; e = np.linalg.norm(f @ B[:, :3].T + B[:, 3] - m, axis=1); W = E.setdefault(s, {}).setdefault(old, {}); there = new in W; W.setdefault(new, B.tolist()); print(s, old, "->", new, "off by", np.percentile(e, [50, 99, 100]).round(2).tolist(), "voxels", "(there already)" if there else "")
json.dump(E, open(M + ".t", "w")); os.replace(M + ".t", M)
