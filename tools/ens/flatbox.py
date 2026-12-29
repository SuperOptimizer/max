"""flatbox.py FLAT-SLIPS.tsv OUT.json [UM 9.362 [MM 2]]: a segment's flat-slips.tsv (the patches along the slabs' borders where the two countings differ) as boxes z0 y0 x0 z1 y1 x1 in the
scan's voxels, MM to each side of the plane, for cutbox.py: labels in them say nothing. A row whose axis is not z is refused"""
import sys, json
R = [l.rstrip("\n").split("\t") for l in open(sys.argv[1])]; H = R[0]; R = [dict(zip(H, r)) for r in R[1:] if r != [""]]; um = float(sys.argv[3]) if len(sys.argv) > 3 else 9.362; d = round((float(sys.argv[4]) if len(sys.argv) > 4 else 2.) * 1000 / um)
assert R and all(r["axis"] == "z" for r in R), "rows along another axis"
B = [[int(r["plane"]) - d, int(r["y0"]), int(r["x0"]), int(r["plane"]) + d, int(r["y1"]), int(r["x1"])] for r in R]; json.dump(B, open(sys.argv[2], "w")); print(len(B), "boxes, planes", sorted({r["plane"] for r in R}, key=int))
