"""trialreadme.py: READMEs and files.tsv of the folders in strips/trials (second readings of a slab, one column at 13 depths): what, which nets, "a trial, not checked" """
import os,glob,hashlib,pyarrow.parquet as pq
T="strips/trials/"; W="https://dl.ash2txt.org/community-uploads/forrest/volcomp/"
CR="""## Credit and licences

[Reader V3](https://huggingface.co/domenicor046/reader-v3) and [Reader V4](https://huggingface.co/domenicor046/reader-v4) by Domenico Russo (MIT); [Studio](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt), soft-loss release of 23 October 2026, by Priyank Aranke: the `st_` maps are CC BY-NC 4.0, for non-commercial use with credit. The scan: Vesuvius Challenge, under its [data terms](https://scrollprize.org/data). Run with [nwc](https://github.com/SuperOptimizer/nwc), December 2026.
"""
COL="""| Column | What it holds |
|---|---|
| `id`, `top`, `left`, `height`, `width` | the piece, and its place on the unwrap's whole map in pixels of 9.362 um |
| `v3_core`, `v4_core`, `st_core` | Reader V3, Reader V4, Studio on the side that faces the core |
| `v3_outer`, `v4_outer`, `st_outer` | the same nets on the outer side, where the file has them |
| `mask` | 0 not read, 1 near the edge of what was read (less certain), 2 read |
| `grade`, `z` | lowest grade of the ground, height of the piece in the scan |

A map is `width` bytes a row. 0: not read, else `p = (value - 1) / 254`. Column 0 is at the core; seen so one looks at the sheet from outside, mirror it left to right for the side that faces the core.

"""
import json; J={s:json.load(open(f"new/{s[5:]}J/d/strip.json"))["judge"] for s in ("PHerc0211","PHerc0358","PHerc1447")}; U="max-unroll-20261227-vctomo"
def files(d):
    F=sorted(f.replace("\\","/")[len(d)+1:] for f in glob.glob(d+"/**/*",recursive=True) if os.path.isfile(f) and not f.endswith("files.tsv"))
    with open(d+"/files.tsv","w",newline="\n") as o: [o.write(f"{hashlib.sha256(open(d+'/'+f,'rb').read()).hexdigest()}\t{os.path.getsize(d+'/'+f)}\t{f}\n") for f in F]
    return len(F)
for s,(lo,hi) in J.items():
    d=T+s+"-second-reading-20261228"; M=sorted(glob.glob(d+"/maps/*.parquet"))
    if not M: print(s,"no maps yet"); continue
    n=sum(pq.read_metadata(m).num_rows for m in M); C=pq.read_schema(M[0]).names
    open(d+"/README.md","w",encoding="utf8",newline="\n").write(f"""# {s}: a slab right below the reserved part, read a second time

**A trial, not checked.** Answers of three published ink nets, Reader V3, Reader V4 and Studio. A mark is no proof of a letter. Nobody has read a text here.

The slab of the papyrus right below the part held back for the Grand Prize was read once more, on boxes drawn by lot, to see how far two readings of the same ground agree. The surface is that of the unwrap of the whole height, [{U}-RESERVED]({W}{s}/segments/{U}-RESERVED/). The first reading was made on the unwrap of the lower part, [{U}]({W}{s}/segments/{U}/), and lies in [reader-v3-v4-studio-{U}]({W}{s}/representations/predictions/ink/reader-v3-v4-studio-{U}/); use that one if you want the maps of the scroll. The two unwraps count their columns differently.

Here are {len(M)} files, {n:,} pieces. **Answers stand only where z of the scan is {lo:,.0f} to {hi:,.0f}**; the reserved part begins at {hi:,.0f}. The pieces themselves reach further to both sides, and there the maps hold 0 (not read). So the column `z`, the height of a piece, can lie outside that range.

**Please do not train on this slab.** We test our own nets on it and leave it out of what we teach them.

## Files

`maps/BOX-NN.parquet`, a row a piece. `files.tsv`: sha256, bytes and name of every file.

{COL}{CR}"""); print(s,files(d),"files",lo,hi,n,"pieces",C)
d=T+"PHerc1447-one-column-13-depths-20261228"
open(d+"/README.md","w",encoding="utf8",newline="\n").write(f"""# PHerc1447: one column read at 13 depths

**A trial, not checked.** Answers of three published ink nets, Reader V3, Reader V4 and Studio. A mark is no proof of a letter. Nobody has read a text here.

The question was whether empty lines in a column show ink when the surface is moved a little along its normal. One stretch of the unwrap [max-unroll-20261227-vctomo]({W}PHerc1447/segments/max-unroll-20261227-vctomo/), 431.4 to 437.0 cm from the core, was read at the surface itself and with the surface moved by one to six voxels of 8.640 um to either side, on both sides of the sheet. The answer was no: the lines that are empty at the surface stay empty at every depth. The ground lies below the part held back for the Grand Prize.

## Files

- `maps/d00.parquet`: at the surface. `dP1` to `dP6`: moved by one to six voxels away from the core. `dM1` to `dM6`: towards the core. One row a file.
- `files.tsv`: sha256, bytes and name of every file.

{COL}{CR}"""); q=pq.read_table(d+"/maps/d00.parquet",columns=["z","top","left","height","width"]).to_pylist(); print("1447 depth",files(d),"files",q)
