"""publish.py DIR PUB: the publication's README.md, example.py, patches.csv and view.html from what ink.py has finished (docs/labels.md): DIR/{plan.json,done,pics,flip}, PUB: a new folder. Facts that change are counted here, not written by hand."""
import base64, collections, csv, glob, io, json, os, sys
import numpy as np
D, P = sys.argv[1:3]; os.makedirs(P, exist_ok=True); PLAN = json.load(open(D + "/plan.json")); DONE = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(D + "/done/*.json")}; DONE = {k: v for k, v in DONE.items() if "elsewhere" not in v}; KS = os.environ.get("KS", "1") == "1"; RIM = os.environ.get("RIM", "16"); W = {}
for r in csv.DictReader(open(D + "/flip/flips.csv")): W[r["id"]] = ("+n" if r["flip"] == "0" else "-n", "table") if r["flip"] else ("", "")
if os.path.exists(D + "/sides.json"): [W.__setitem__(i, tuple(v)) for i, v in json.load(open(D + "/sides.json")).items() if not W[i][0]]
S = collections.defaultdict(lambda: [0, 0., 0, 0]); rows = []; IN = {i: k for k, v in DONE.items() for i in v["q"]}
for c in PLAN:
    for t in c["t"]:
        s = S[t["scroll"]]; s[2] += 1
        if t["id"] in IN: s[0] += 1; s[1] += t["a"]; s[3] += W[t["id"]][0] != ""; rows.append((t["id"], t["scroll"], IN[t["id"]] + ".parquet", *W[t["id"]], t["a"]))
with open(P + "/patches.csv", "w", newline="") as f: w = csv.writer(f); w.writerow("id scroll file written_side written_side_from area_cm2".split()); w.writerows(rows)
OLD = sorted(k for k, v in DONE.items() if not v.get("inner")); OLD = f" (in the first {len(OLD)} pieces, {', '.join(OLD)}, also windows that hang over its edge, with nothing beyond; without them the maps lie a little closer to those of whole sheets, r .958 against .955 on 37 test patches)" if OLD else ""
EX = open(os.path.dirname(os.path.abspath(__file__)) + "/example.py", encoding="utf8").read()
LEARNT = {"PHerc0139": "V3, V4, Studio, KALAMOS S", "PHerc0172": "V3, V4, Studio", "PHerc1667": "V3, V4, Studio", "PHerc0814": "Studio, KALAMOS S", "PHerc0841": "Studio", "PHercMAN5": "Studio", **{k: "KALAMOS S (the answers of other nets there, not letters)" for k in ("PHerc0125", "PHerc0257", "PHerc0800", "PHerc0813", "PHerc1203", "PHerc1218")}}   # by their authors' cards, 26 December 2026
n, a = sum(s[0] for s in S.values()), sum(s[1] for s in S.values()); tab = "\n".join(f"| {k} | {v[0]} | {v[2]} | {v[1]:.1f} | {v[3]} | {LEARNT.get(k, '')} |" for k, v in sorted(S.items()))
open(P + "/README.md", "w", encoding="utf8", newline="\n").write(f"""# Ink maps for ATLAS-30K, both sides of every patch

[ATLAS-30K](https://huggingface.co/datasets/Qualzz20/ATLAS-30K) by Qualzz20 (MIT) holds 29,359 small surface patches from 36 Herculaneum papyri. Here are the answers of {'four' if KS else 'three'} published ink nets on them, laid on the corpus' own flat pictures.

**These are answers of nets, not checked ink.** Nobody has looked them through. A patch is about 3.3 mm wide, so no text can be read from one.

State: {n:,} of {sum(s[2] for s in S.values()):,} patches, {a:,.0f} cm2 (every patch counted by itself, as in the corpus). `view.html` shows some patches picked at random.

## Files

One Parquet file for a few hundred patches of one papyrus, `SCROLL-NN.parquet`, a row a patch. `patches.csv` says which file a patch is in.

| Column | What it holds |
|---|---|
| `id`, `scroll`, `scan`, `voxel_um` | as in the corpus; join on `id` |
| `width`, `height` | the corpus' `flatten_size_px`; every map below is `height` x `width` bytes, row by row |
| `mask` | 0 outside the patch, 1 read but within {RIM} pixels (of 9.362 um) of its rim: less certain, 2 read |
| `v3_pos`, `v3_neg` | Reader V3 on the side the corpus' normals point to (`pos`) and on the other side (`neg`) |
| `v4_pos`, `v4_neg`, `st_pos`, `st_neg` | the same for Reader V4 and for Studio |
| `mean_pos`, `mean_neg` | the plain mean of Reader V3, Reader V4 and Studio |
""" + ("| `ks_pos`, `ks_neg` | KALAMOS S; not in the mean |\n" if KS else "") + f"""| `written_side` | `+n` (use `_pos`), `-n` (use `_neg`), or empty: not known |
| `written_side_from` | `table`: the public table of sides; `ct`: our own test of the CT |
| `ct_profile` | 49 bytes: mean grey level of the patch at -24 to +24 voxels along the normal |

In every map 0 means not read, and 1 to 255 is the net's answer from 0 to 1: `p = (value - 1) / 254`.

All maps lie on the corpus' flat picture as it is, which shows the patch as seen from the `pos` side. To read the `neg` side as one would see it, mirror the picture left to right.

```python
{EX}```

## Label volumes

`volumes/atlas-SCROLL.tar` holds the mean of the three nets on the written side, laid back into the scan: soft labels for training a net in 3D, one volume a papyrus. `atlas-SCROLL.tar.sha256` beside it is its checksum. The volumes appear papyrus by papyrus, after its maps.

- `atlas-SCROLL.zarr`: 8-bit, on the grid of the scan's level at 8 to 10 um (the level the corpus names). 0: not known. 2: blank by its place, inside the sheet or in the air before it. All other values are `1 + 254 p` on a shell of 3 voxels at the written face.
- `atlas-SCROLL-c8.zarr`: known voxels counted in blocks of 8.
- `atlas-SCROLL.tsv`: a line for every patch.

Left out: patches whose side is not known, pixels within 8 of a patch's rim, and places where the CT shows no clear step from papyrus to air. PHercParis4 and the papyri we keep for testing have no volume.

## How they were made

- The CT is the scan each patch of the corpus names, read from lossless copies (PHerc1756p: from its Volcomp copy, the only one).
- 17 layers, 9.362 um apart, along the normal of the patch, the middle one on the mesh. All nets were given the same layers, on every scan. The authors of KALAMOS read layers one voxel apart; on scans of 7.9 to 8.6 um that is a little closer than here.
- The nets need a wider view than a patch. Round its rim the surface is carried on smoothly and the CT read there, so that a net sees papyrus and no black edge. Only pixels inside the patch are given. Near the rim the carried-on surface can leave the sheet: that is what `mask` = 1 warns of.
- Reader V3, Reader V4 and KALAMOS S: windows of 384 pixels, a patch in the middle of one, or several at most 192 apart, blended. Studio: its own windows of 128 pixels every 64, only those that lie whole on the carried-on surface{OLD}, its inner layers computed in 8 bits as nwc does by default (for the 871 patches of `PHerc0125-00`, `PHerc0125-01` and `PHerc0841-00` in 16 bits; on 19 patches the two agree to a correlation of .9996 in the median).
- In `PHerc0211-00`, `PHerc0490B-00`, `PHerc0800-12a`, `PHerc0800-12b` and `PHerc1667-00` the nets saw black in part of the carried-on surface, 16 pixels or more outside the rim of patches longer than 352 pixels. We made `PHerc1667-00` and `PHerc0490B-00` again without this fault: in `mean` at most .25 % of the pixels change sides of .5. The files here are the first ones.
- Each side is read as one sees it from there: layers turned round and the picture mirrored, then laid back.
- Run with [nwc](https://github.com/SuperOptimizer/nwc), checked against the nets' own programs.

## Which side is written

ATLAS-30K calls all patches recto, but about a third have their normals towards the back. `table` is [atlas-30k-flips](https://github.com/DanoTom/atlas-30k-flips) by Daniel Tommasi (MIT), made from the patches' geometry alone. Where that table leaves a patch open, `ct` is our reading of the CT along the normal: sharp fall from papyrus to air on the written side. The ink maps were never used to choose a side. A warning from our own test: the CT along the normal shows on which face of the sheet the mesh lies, and that is not always the written one. On PHerc0813 it points to the other side than the geometry on most patches.

How the corpus' meshes were made is not stated on its card.

## What the nets had seen before

By their authors' cards, some of these papyri were in the nets' training. There the maps are likely to look better than on a papyrus the nets had never seen.

| Papyrus | Patches here | Patches in the corpus | cm2 | Side known | Learnt from by |
|---|---|---|---|---|---|
{tab}

PHercParis4 (881 patches) comes last: better ink maps of it exist elsewhere. None of these are used as labels by us.

For the 2026/27 ink prize: every patch of the 13 prize papyri lies below the reserved upper third. KALAMOS S has by its authors' statement seen no reserved part; KALAMOS L was not used.

## Credit and licences

| What | By | Licence |
|---|---|---|
| ATLAS-30K: patches, normals, flat coordinates | Qualzz20 | MIT |
| atlas-30k-flips: sides | Daniel Tommasi | MIT |
| [Reader V3](https://huggingface.co/domenicor046/reader-v3), [Reader V4](https://huggingface.co/domenicor046/reader-v4) | Domenico Russo | MIT |
| [Studio](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt), soft-loss release of 23 October 2026 | Priyank Aranke | maps CC BY-NC 4.0 |
""" + ("| [KALAMOS S](https://github.com/AndreasHad04/kalamos) | AndreasHad04, l1t-w1n, Louis De Puyfontaine, Domenico Russo, evilaliv3 | MIT |\n" if KS else "") + """| The scans | Giorgio Angelotti et al., [Vesuvius Challenge](https://scrollprize.org/data) | the challenge's data terms |

So `st_*` and `mean_*` are for non-commercial use with credit (CC BY-NC 4.0); the other maps are MIT.
""")
open(P + "/example.py", "w", encoding="utf8", newline="\n").write(EX)
from PIL import Image
def b64(m, hi=255): o = io.BytesIO(); Image.fromarray(m).save(o, "JPEG", quality=82); return "data:image/jpeg;base64," + base64.b64encode(o.getvalue()).decode()
cards = collections.defaultdict(list); inn = {r[0] for r in rows}
for f in sorted(glob.glob(D + "/pics/*.npz")):
    i = os.path.basename(f)[:-4]
    if i not in inn: continue
    z = np.load(f); m = z["mask"] if "mask" in z else z["mean_pos"] > 0; k = m > 0; lo, hi = np.percentile(z["ct"][k], (1, 99)); c = np.where(k, np.clip((z["ct"].astype(float) - lo) / max(hi - lo, 1) * 255, 0, 255), 18).astype(np.uint8); g = lambda q: np.where(k, q, 40).astype(np.uint8); s, why = W[i]
    pics = [("papyrus", c), ("pos, ink" + (" (written side)" if s == "+n" else ""), g(z["mean_pos"])), ("neg, ink" + (" (written side)" if s == "-n" else ""), g(z["mean_neg"])[:, ::-1])]
    cards[i.split("-x")[0]].append(f'<figure><figcaption>{i.split("-", 1)[1]}{"" if s else " &middot; side not known"}</figcaption><div class="r">' + "".join(f'<div><img loading="lazy" alt="{t}" src="{b64(q)}"><span>{t}</span></div>' for t, q in pics) + "</div></figure>")
open(P + "/view.html", "w", encoding="utf8", newline="\n").write("""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ATLAS-30K ink maps</title><style>
:root{--b:#f6f4ef;--t:#23201b;--m:#6d665b;--l:#d9d3c7}@media(prefers-color-scheme:dark){:root{--b:#171512;--t:#e9e4da;--m:#a39b8d;--l:#38342d}}body{margin:0 auto;max-width:1180px;padding:28px 18px 60px;background:var(--b);color:var(--t);font:16px/1.55 system-ui,sans-serif}h1{font-size:28px;margin:0 0 8px}h2{font-size:19px;margin:34px 0 10px;border-top:1px solid var(--l);padding-top:16px}p{max-width:70ch}a{color:inherit}main{display:block}.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,540px),1fr));gap:18px}figure{margin:0}figcaption{font-size:13px;color:var(--m);margin-bottom:5px}.r{display:grid;grid-template-columns:repeat(3,1fr);gap:6px}.r img{width:100%;display:block;background:#282828}.r span{font-size:12px;color:var(--m)}</style><main><h1>ATLAS-30K ink maps</h1>
""" + f"""<p>Up to three patches of each papyrus, picked at random before anything was inked, none left out for its looks. Left the papyrus, then the mean answer of Reader V3, Reader V4 and Studio on both sides, each as seen from its side. White is ink by the nets.</p><p>These are answers of nets, not checked ink. A patch is about 3.3 mm wide: no text can be read from one. State: {n:,} patches, {a:,.0f} cm<sup>2</sup>. Format, settings, credits and licences: <a href="README.md">README.md</a>. Which file holds which patch: <a href="patches.csv">patches.csv</a>. How to read one: <a href="example.py">example.py</a>.</p><p>""" + ", ".join(f'<a href="{k}.parquet">{k}</a> ({v["bytes"] / 1e6:.0f} MB)' for k, v in sorted(DONE.items())) + "</p>" + "".join(f'<h2>{k}</h2><div class="g">{"".join(v)}</div>' for k, v in sorted(cards.items())) + "</main></html>"); print(n, "patches", round(a, 1), "cm2", sum(map(len, cards.values())), "shown")
