"""trainlist.py: data/items-train.tsv and data/items-val1451.tsv from the merged sets (tools/merge.py) that are there: the line src/train.c reads, ink and blank in the sources' text (cm2 of splatted face: voxels / 4 layers),
cells of 1/200 or more known; and out/send/shards-SCAN.tsv for each scan (tools/shardlist.py)."""
import glob, json, os, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from numcodecs import Zstd
I = [("0841", "20250821151531", 0, 9.366, "PHerc0841", "all-pherc0841", "-", "Studio -e, herculaneum-strips whole and partial"), ("0814", "20250804134230", 0, 9.362, "PHerc0814", "all-pherc0814", "-", "Studio, strips whole and partial, stos scribbles; nothing within 2.5 mm of 46527"),
 ("0139", "20250728140407", 0, 9.362, "PHerc0139", "all-pherc0139", "-", "organisers -e, strips whole, stos scribbles"), ("0009b", "20250521125136", 0, 8.64, "PHerc0009B", "all-pherc0009b", "-", "Studio -e, stos scribbles"),
 ("1667", "20251217075048", 2, 9.596, "PHerc1667", "all-pherc1667", "data/holdout-1667.tsv", "organisers -e, stos scribbles; w029 out"), ("p4", "20260411134726", 2, 9.6, "PHercParis4", "all-pherc-p4", "data/holdout-p4.tsv", "organisers, stos scribbles"),
 ("0500p2", "20250820143440", 0, 9.362, "PHerc0500P2", "all-pherc0500p2", "-", "infrared, stos scribbles"), ("0358", "20250821151737", 0, 9.362, "PHerc0358", "pherc0358-tschudi-e", "-", "Tschudi by hand, below z 9317 (reserved from 9829)"),
 ("0846a", "20250728152254", 0, 9.362, "PHerc0846A", "pherc0846a-prize-e", "-", "Chen's prize sheet"), ("0846b", "20250804142305", 0, 9.362, "PHerc0846B", "pherc0846b-chen-e", "-", "Chen by hand")]
F = [(f"frag{k}", f"frag/frag{k}/ct.zarr", 9.36, f"frag{k}-ir", f"fragment {n} DLS 54 keV, infrared") for k, n in ((1, "PHercParis2Fr47"), (2, "PHercParis2Fr143"), (3, "PHercParis1Fr34"), (4, "PHercParis1Fr39"))]; os.makedirs("out/send", exist_ok=True)
def c1(f): a = np.frombuffer(Zstd().decode(open(f, "rb").read()), np.uint8); return np.count_nonzero(a > 127), np.count_nonzero(a == 1), np.count_nonzero(a) * 200 >= len(a)
def count(z): t = np.array(list(EX.map(c1, glob.glob(z + "/*.*.*"), chunksize=32)), np.int64).sum(0); return t[:2], t[2]
def line(name, ct, hold, um, src, s): n, c = count(f"set/{s}.zarr"); a = n * (um * 1e-4) ** 2 / 4; print(name, "ink %.2f blank %.2f cm2, %d cells" % (*a, c), flush=True); return "\t".join([name, ct, "-", "-", hold, "1", str(um), src + "; ink %.2f blank %.2f cm2, %d cells" % (*a, c), f"set/{s}.zarr,set/{s}-c8.zarr", "1"])
def scan(v): return os.path.basename(glob.glob(f"dl/ct/{v}*.zarr")[0])
def shards(v, l, s, um, sc): print(subprocess.run([sys.executable, "tools/shardlist.py", f"dl/ct/{scan(v)}/{l}", f"set/{s}.zarr", str(um), f"out/send/shards-{sc}.tsv", sc], capture_output=True, text=True, check=True).stdout.strip(), flush=True)
def main():
    global EX; EX = ProcessPoolExecutor(8)
    L = ["# every allowed converted set, one merged volume a scan (docs/labels.md). The weight is 1 everywhere: set the shares. PHerc1451, 46527, w029, p4h, fragments 5 and 6 and PHercParis3 are not in it and must not be added"]
    for n, v, l, um, sc, s, h, t in I:
        if not os.path.exists(f"set/{s}-c8.zarr") or not os.listdir(f"set/{s}-c8.zarr"): print("not there yet:", s); continue
        L.append(line(n, f"ct/{scan(v)}/{l}", h, um, f"scroll:{sc} {v} {t}", s)); shards(v, l, s, um, sc)
    for n, c, um, s, t in F: L.append(line(n, c, "-", um, t, s))
    open("data/items-train.tsv", "w", encoding="utf8", newline="\n").write("\n".join(L) + "\n")
    v = "20250521151225"; t = line("val-1451", f"ct/{scan(v)}/0", "-", 8.64, f"HELD OUT FOR GOOD scroll:PHerc1451 {v} herculaneum-strips' hand strokes, 18 places, 5 with blank", "val-pherc1451-strips"); open("data/items-val1451.tsv", "w", encoding="utf8", newline="\n").write("# the unseen scroll, for --val only, never in a training list\n" + t + "\n"); shards(v, 0, "val-pherc1451-strips", 8.64, "PHerc1451")
if __name__ == "__main__": main()
