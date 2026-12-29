"""whole.py UNWRAPMAPS OUT DIR.. [--net TEXT] [--strips strips.tsv]     a whole strip read by the small flat net (`flat2d read CKPT LIST DIR --strip 8192`: DIR/strip-LEFT-TOP-H-W.u8) in the readers' own form: OUT/maps/PHercNNNN-LEFT.parquet (tiles of 1,024 pixels of 9.362 um: top, left, height, width, flat_core 1 + 254 p, mask) and OUT/pictures (tools/atlas/strippic.py, one grey scale for all).
UNWRAPMAPS: the unwrap's folder of maps on ash2txt as tools/flat/cut.py takes it, for the strip's size and which way up it lies. The banks before that: cut.py with NOLEARN=1 PIECE=768, so that the pieces lie over one another."""
import glob, json, os, re, shutil, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cut, strip, numpy as np
def main():
    import pyarrow as pa, pyarrow.parquet as pq
    a = sys.argv[1:]; opt = {k: a[a.index(k) + 1] for k in ("--net", "--strips") if k in a}; a = [v for v in a if v not in opt and v not in opt.values()]; maps, out, dirs = a[0].rstrip("/"), a[1], a[2:]; n = re.search(r"PHerc\w+", maps)[0]; os.makedirs(out + "/maps", exist_ok=True); T = 1024; cm2 = ink = 0
    b = re.findall(r'href="([^"/]+\.npz)"', cut.fetch(f"{cut.A}{maps}/boxes/").decode())[0]; D = tempfile.mkdtemp(); _, S = strip.unbox(cut.fetch(f"{cut.A}{maps}/boxes/{b}"), D); json.dump(S, open(D + "/strip.json", "w")); meta = {"scan": S["scan"].rstrip("/").split("/volumes/")[1], "voxel_um": str(S["um"]), "pixel_um": "9.362", "net": opt.get("--net", ""), "licence": "CC BY-NC 4.0", "sides": "core"}
    for f in sorted(g for d in dirs for g in glob.glob(d + "/strip-*.u8")):
        l, t, h, w = [int(v) for v in re.findall(r"-(\d+)", os.path.basename(f))]; m = np.memmap(f, "u1", "r", shape=(h, w)); R = []
        for y in range(0, h, T):
            for x in range(0, w, T):
                c = np.array(m[y:y + T, x:x + T])
                if not c.any(): continue
                cm2 += (c > 0).sum() * (cut.UM * 1e-4) ** 2; ink += (c > 128).sum() * (cut.UM * 1e-4) ** 2; R.append(dict(id=f"{n}-t{t + y:06d}-l{l + x:07d}", top=t + y, left=l + x, height=c.shape[0], width=c.shape[1], flat_core=c.tobytes(), mask=(255 * (c > 0)).astype("u1").tobytes()))
        if R: pq.write_table(pa.Table.from_pylist(R).replace_schema_metadata(meta), f"{out}/maps/{n}-{l:07d}.parquet", compression="zstd", row_group_size=8)
    print(f"{n}: {cm2:.0f} cm2 read, over .5: {100 * ink / max(cm2, 1e-9):.2f} %", flush=True)
    A = ["--strips", opt["--strips"]] if "--strips" in opt else ["--cols", os.environ["COLS"]] if "COLS" in os.environ else []
    subprocess.run([sys.executable, "-u", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../atlas/strippic.py"), out + "/maps", D + "/strip.json", out + "/pictures", "--nets", "flat", *A], check=True); shutil.rmtree(D)
if __name__ == "__main__": main()
