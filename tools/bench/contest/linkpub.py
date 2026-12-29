"""linkpub.py DIR SLABS.txt UMB OUT INFO.json K ..: what is left of the votes once they are counted, as a folder for others: DIR/K.tar.zst (keeplink.sh's, one a slab: patches, links, middles, directions, solves), hard links, with slabs.tsv, centre line, readlinks.py, README.txt, files.tsv, for tools/atlas/pub.py. INFO: votepub.py's, and count (a file: the joint count's turn numbers of all slabs K one after the other, u.n.zst, or absent) count_of (the folder of the strip laid from that count) raw (the folder of the raw votes, or a sentence). RESERVED and the lower part never share a folder"""
import sys, os, json, hashlib
D, SL, U, O, I = *sys.argv[1:5], json.load(open(sys.argv[5])); K = sorted(map(int, sys.argv[6:])); os.makedirs(O, exist_ok=True); T = {int(l.split()[0]): list(map(int, l.split())) for l in open(SL) if l.strip()}; bar = I["bar"]
assert I["reserved"] or not bar or all(T[k][1] + 616 <= bar + 1 or T[k][1] + 744 <= bar + 128 for k in K), "a slab above the bar in the lower part's folder"
def ln(p, n):
    q = f"{O}/{n}"
    if not os.path.exists(q): os.link(p, q)
N = []
for k in K: ln(f"{D}/{k}.tar.zst", f"{k}.tar.zst"); N.append(f"{k}.tar.zst")
open(O + "/slabs.tsv", "w").write("slab\tz\ty\tx\tnz\tny\tnx\n" + "".join(f"{k}\t{z}\t{y}\t{x}\t744\t{ny}\t{nx}\n" for k, z, y, ny, x, nx in (T[k] for k in K))); open(O + "/centre-line-z-y-x.txt", "w").write(open(U).read()); N += ["slabs.tsv", "centre-line-z-y-x.txt", "readlinks.py", "README.txt"]
if I.get("count"): ln(I["count"], "turns.n.zst"); N.append("turns.n.zst")
if I.get("never"): open(O + "/never.tsv", "w").write(open(I["never"]).read()); N.append("never.tsv")
open(O + "/readlinks.py", "w").write('''"""readlinks.py K: one slab's patches and links as arrays, from K.g, K.s, K.geo.npz, K.n (unpack K.tar.zst first: tar --zstd -xf K.tar.zst); python3 and numpy"""
import sys, numpy as np
def slab(k):
    f = open(f"{k}.g", "rb"); n, m = map(int, f.readline().split()[1:]); size = np.fromfile(f, "i4", n); link = np.fromfile(f, [("a", "i4"), ("b", "i4"), ("k", "i4"), ("w", "f4")], m); g = np.load(f"{k}.geo.npz"); r = len(g["c"]); mid = np.full((n, 3), np.nan, "f4"); mid[:r] = g["c"] * 2; mid[:r][g["faces"] == 0] = np.nan; normal = np.zeros((n, 3), "f4"); normal[:r] = g["v"]
    return dict(size=size, link=link, middle=mid, normal=normal, direction=np.fromfile(f"{k}.s", "i4")[:n], turn=np.fromfile(f"{k}.n", "i4")[:n])
if __name__ == "__main__":
    d = slab(sys.argv[1]); l, t = d["link"], d["turn"]; print({k: v.shape for k, v in d.items()}); met = t[l["b"]] - t[l["a"]] == l["k"]; print("links met by the slab's own turn numbers, share of the weight:", round(float(l["w"][met].sum() / l["w"].sum()), 4))
''')
gb = sum(os.path.getsize(f"{O}/{n}") for n in N if n.endswith(".zst")) / 1e9
part = f"RESERVED: this is ground of the part of the scroll held back for the Grand Prize (z {bar:,} and up). Nobody who enters the prize may train on anything in this folder." if I["reserved"] else f"Only the part below the reserved one (z under {bar:,})." if bar else "The whole height of the scroll; it has no reserved part."
nv = ("\nNever to be trained on, by our own rule: the boxes in never.tsv (places that judges use).\n" if I.get("never") else "") + (f"\nNEVER TRAIN: {I['notice'].rstrip()}\n" if I.get("notice") else "")
open(O + "/README.txt", "w").write(f"""{I['scroll']}: patches of sheet and the links between them, from the votes of the Winding Surface Model v3 ({gb:.1f} GB, {len(K)} slabs)

{part}
{nv}
WHAT IT IS. The net (WSM v3 by ScrollPrize, huggingface.co/scrollprize/winding_surface_model_v3, weights unchanged) read the scan in cubes; the overlapping answers were voted together and cut into patches: small connected pieces of one sheet. A link says how many turns lie between two patches, and how much weight the net gives that. Whoever wants to count the turns of this scroll in another way can start here, without a card and without the scan. It is a machine's answer and holds mistakes. {I['raw']}
Scan: {I['volume']}, voxel {I['um']} um. Sense of winding {I['sense']}. Made {I['date']} with SuperOptimizer/max at commit {I['commit']}.

FILES. slabs.tsv: slab, first voxel z y x, size nz ny nx. Neighbouring slabs share 128 planes. centre-line-z-y-x.txt: the scroll's centre as used. All in voxels of the scan.
K.tar.zst, for each slab K (cells are 2 voxels wide, counted over the whole scan):
  K.g          a line "uwv1 PATCHES LINKS"; an int32 of cells for each patch; then for each link int32 a, int32 b, int32 k, float32 w: patch b lies k turns on from patch a, with weight w (k = 0: the same sheet)
  K.s          an int32 for each patch: its direction from the centre line, 4096 steps around. A link over the line 2047 / 2048 counts the turn that ends there
  K.geo.npz    c: each patch's middle, cells z y x; v: the sum of its faces' normals; faces: how many faces (0: no middle); pap: cells on papyrus
  K.spc.npy    uint8: the distance to the next sheet, eighths of a cell (0: unknown)
  K.rel.npy    int8, 4 x 4 for each patch: its relief over its own plane
  K.npz        area: each patch's area; oa ob ok oc: the patches it shares with the next slab (this slab's, the next one's, turns between, weight)
  K.n          an int32 for each patch: its turn, solved from this slab alone
  K.num.npz, K.mid.npz   the same from three slabs together, and what did not agree. Steps on our way, not needed
{"turns.n.zst  an int32 for each patch: its turn by the last count over all slabs at once (" + I.get("count_slabs", "the slabs of this folder") + " in rising order, one after the other). The strip segments/" + I["count_of"] + " was laid from it" + chr(10) if I.get("count") else ""}readlinks.py K: one slab as arrays. files.tsv: size and sha256 of every file.
""")
sha = lambda p: hashlib.file_digest(open(p, "rb"), "sha256").hexdigest()
open(O + "/files.tsv", "w").write("file\tbytes\tsha256\n" + "".join(f"{n}\t{os.path.getsize(f'{O}/{n}')}\t{sha(f'{O}/{n}')}\n" for n in N)); print(f"{len(N) + 1} files, {gb:.2f} GB\nLINKPUB DONE")
