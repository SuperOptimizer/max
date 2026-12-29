"""setsources.py > data/set-sources.tsv: for each label set made of the readers' maps, and the infrared sets and the team's map, whose surface lies under it: a row for each published segment, with the pieces cut from it.
Reads the lists of pieces of 2026-12-24 and 25 (out/, on the laptop only) and the organisers' metadata.json (dl/lic/meta-plain.json, fetched 2026-12-28). A maker is named only where the metadata name one."""
import os; import glob, json, subprocess, sys
L = os.path.expanduser("~/labels/"); E = os.path.expanduser("~/ink/ph2/soft/ensbig/"); B = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"; D = "https://dl.ash2txt.org/"; U = D + "community-uploads/forrest/volcomp/"
M = json.load(open(L + "dl/lic/meta-plain.json", encoding="utf8"))["samples"]
NC = "CC BY-NC 4.0"; BL = NC + " (the bucket's LICENSE.txt; none of its own)"
tsv = lambda t: [l.split("\t") for l in t.replace("\r", "").strip().split("\n")[1:]]
tar = lambda a, f: subprocess.run(["tar", "-xOf", a, f], cwd=L + "out", capture_output=True, text=True, check=True).stdout
rd = lambda f: open(f, encoding="utf8").read()
def span(k):   # s000 s001 s002 s005 -> s000-s002 s005
    k = sorted(int(x[1:]) for x in k); o = []
    for x in k:
        if o and o[-1][1] == x - 1: o[-1][1] = x
        else: o.append([x, x])
    return " ".join("s%03d" % a if a == b else "s%03d-s%03d" % (a, b) for a, b in o)
print("set\tscans\tsurface\tpieces\tn\tsurface_by\tsurface_licence\twhere\tnote")
row = lambda *a: print("\t".join(str(x) for x in a))
p172b = {"s%03d" % i: "20251115002741-auto_grown_20251115002740308_1_flatboi" if i < 14 else "20251115002747-auto_grown_20251115002740308_7_flatboi" for i in range(28)}   # p172b.sh: _1 cut first, then _7, 2 x 7 pieces each; the maps' heights (5339, then 5204) fit the meshes' 629 and 612 rows
P = {"P139r": ("PHerc0139", {r[0]: r[1] for r in tsv(tar("p139sheets.tar", "sheets/P139/sheets.tsv"))}), "P172": ("PHerc0172", {r[0]: r[1] for r in tsv(tar("p172sheets.tar", "sheets/P172/sheets.tsv"))}), "P172b": ("PHerc0172", p172b)}
for k, s in (("P9b", "PHerc0009B"), ("P814", "PHerc0814"), ("P1447", "PHerc1447"), ("P1667", "PHerc1667")): P[k] = (s, {r[0]: r[1] for r in tsv(rd(L + f"out/sheets/{k}/sheets.tsv"))})
for k in ("P9b", "P139r", "P172", "P172b", "P814", "P1447", "P1667"):
    f = sorted(glob.glob(E + k + ".*/sheets.tsv")); use = [{r[0] for r in tsv(rd(x))} for x in f]; assert all(u == use[0] for u in use), k
    s, m = P[k]; g = {}
    for x in sorted(use[0]): g.setdefault(m[x], []).append(x)
    for seg, v in g.items():
        q = [w for w in M[s]["segments"].values() if w["long_id"] == seg]; assert len(q) == 1, seg
        c = ((q[0]["creation"] or {}).get("metadata") or {}).get("credits") or {}
        row("big/ens-" + k, " ".join(x.replace("\\", "/").split("/")[-2].split(".")[-1] for x in f), seg, span(v), len(v), ", ".join(c.get("authors", [])) or "Vesuvius Challenge (maker not recorded)", c.get("license") or BL, f"{B}{s}/segments/{seg}/", "auto_grown: grown by a program from a seed" if "auto_grown" in seg else (c.get("submission") or {}).get("url", ""))
for s, d, n in (("PHerc0525", "max-sheets-20261223", 148), ("PHerc1482p", "max-sheets-20261223", 122), ("PHerc1585p", "max-sheets-20261223", 233), ("PHerc1592p", "max-sheets-20261223", 225), ("PHerc1756p", "max-sheets-20261223", 63), ("cass94snumero", "max-sheets-20261223b", 158)):
    f, = glob.glob(E + s + ".*/sheets.tsv"); u = [r[0] for r in tsv(rd(f))]
    row("big/ens-" + s, f.replace("\\", "/").split("/")[-2].split(".")[-1], d, span(u), f"{len(u)} of {n}", "ours, found and joined by program from winding_surface_model_v3 (scrollprize)", "ours, none written beside them yet; the scan " + NC, f"{U}{s}/segments/{d}/", "no published sheets of others: the pieces are our own")
c = next(w for w in M["PHerc0211"]["segments"].values() if w["long_id"].startswith("20261028201525"))["creation"]["metadata"]["credits"]
row("set/pherc0211-fl", "20261223201402", "20261028201525-crop1711-lines123-v9", "whole", 1, ", ".join(c["authors"]), c["license"], B + "PHerc0211/segments/20261028201525-crop1711-lines123-v9/", f"{c['prize']}: {c['announcement']}")
row("set/pherc0343p-ir", "20260304131111 20261223151716", "2um_front_surface (infrared mask); mesh 20250511003658-tifxyz", "whole", 1, "Vesuvius Challenge (who painted: not recorded)", NC + " (LICENSE.txt in the fragment's own folder)", f"{D}fragments/PHerc0343P/paths/ ; {B}PHerc0343P/segments/20250511003658-tifxyz/", "hand labels from an infrared photograph")
for i, n in ((1, "PHercParis2Fr47"), (2, "PHercParis2Fr143"), (3, "PHercParis1Fr34"), (4, "PHercParis1Fr39")):
    row(f"set/frag{i}-ir", "DLS 54 keV, 3.24 um", n + " infrared mask and textured mesh", "whole", 1, "EduceLab, University of Kentucky (EduceLab-Scrolls); Parsons et al. 2023, doi 10.48550/arXiv.2304.02084", "EduceLab-Scrolls, copyright EduceLab / University of Kentucky: see docs/labels.md", f"{D}fragments/Frag{i}/", "hand labels from an infrared photograph; no licence file in the folder")
row("p4map", "20260411134726", "none: a map of the whole volume", "whole", 1, "Vesuvius Challenge: net student-v12A-25000 (gambiarra)", "the map " + NC + " (the bucket's LICENSE.txt); the net MIT (scrollprize/ink_paris4_3d_4.8um_gambiarra)", B + "PHercParis4/representations/predictions/ink-3d/20260411134726-ink3d-20260926084000-student-v12A-25000-c7766be9-L1.zarr/", "a net's map, not a person's labels")
