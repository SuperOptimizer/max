"""reserved.py RESERVED.tsv LIST.tsv [DRYDIR]: (on the ink machine; python3 and zstd alone) refuses a training list that comes into the prize's reserved regions (data/reserved.tsv: the first barred z of each scan). Every item of LIST: its scan must be in the
file (one that is not has not been looked at) and be the one its CT's path and its text both name, at the file's level. On a scan with a barred part: labels only, no teachers' maps and no coarse CT, its label volumes on the CT's grid, and no
crop of any cell that holds a label may reach the barred z (a crop of 192^3 at 9.6 um is centred anywhere in its cell of 128^3: to the cell's end, half a crop and 2 voxels). DRYDIR/*/dry.tsv: no crop drawn there reaches it either. Ends with 1 if not"""
import glob, json, math, os, re, subprocess, sys
def table(f):
    L = [l.rstrip("\r\n").split("\t") for l in open(f, encoding="utf8") if l.strip() and l[0] != "#"]; T = {}
    for w in L[1:]:
        if len(w) != 7 or w[0] in T or not (w[2] == "none" or w[2].isdigit()): raise SystemExit("reserved: a row that is not good: " + " ".join(w))
        T[w[0]] = (w[1], None if w[2] == "none" else int(w[2]), w[4])
    return T
def shape(p):
    for q in ("zarr.json", ".zarray"):
        if os.path.exists(f"{p}/{q}"): return json.load(open(f"{p}/{q}"))["shape"]
    raise SystemExit("reserved: no array at " + p)
def reach(cellend, um): return math.ceil(cellend + .5 * 9.6 / um * 192 + 2)
def top(p):
    """the highest z with a label in a zarr of 128^3 zstd chunks named z.y.x; every chunk of its highest rows is read until one holds a label"""
    F = {}
    for f in os.listdir(p):
        if re.fullmatch(r"\d+\.\d+\.\d+", f): F.setdefault(int(f.split(".")[0]), []).append(f)
    for k in sorted(F, reverse=True):
        m = -1
        for f in F[k]:
            b = subprocess.run(["zstd", "-dcq", f"{p}/{f}"], stdout=subprocess.PIPE, check=True).stdout
            if len(b) != 128 ** 3: raise SystemExit(f"reserved: {p}/{f}: {len(b)} bytes")
            m = max(m, (len(b.rstrip(b"\0")) - 1) // 128 ** 2 if b.strip(b"\0") else -1)
        if m >= 0: return k * 128 + m
    raise SystemExit("reserved: no label in " + p)
def check(T, w):
    """what is wrong with an item, or None, and what was seen"""
    ids = set(re.findall(r"(?<!\d)20\d{12}(?!\d)", w[1])); t = set(re.findall(r"(?<!\d)20\d{12}(?!\d)", w[7])); fr = set(re.findall(r"/(frag\d+)/", w[1])); s = ids | fr or t
    if len(s) != 1 or (ids and t != ids): return "which scan? its path and its text do not name one and the same", ""
    s = s.pop()
    if s not in T: return f"scan {s} is not in the file: not looked at", ""
    scroll, first, lv = T[s]
    if not re.search(re.escape(scroll) + r"(?![0-9A-Za-z])", w[7]): return f"scan {s} is {scroll}'s, its text says otherwise", ""
    if not fr and w[1].rstrip("/").split("/")[-1] != lv: return f"not level {lv}", ""
    if first is None: return None, "no barred part"
    if first == 0: return "barred whole", ""
    if w[2] != "-" or w[3] != "-" or len(w) < 9 or w[8] == "-": return "a scan with a barred part takes labels alone, no maps and no coarse CT", ""
    n = shape(w[1]); hi = 0; tops = []
    for p in w[8].split(","):
        m = shape(p); f = max(1, round(n[0] / m[0])); z = top(p) * f + f - 1; tops.append(z)
        if m != [-(-q // f) for q in n]: return f"{p} is not on the CT's grid", ""
        hi = max(hi, reach((z // 128 + 1) * 128, float(w[6])))
    u = f"barred from z {first}, labels up to {max(tops)}, crops can reach {hi}"; return (None if max(tops) < first and hi <= first else u), u
if __name__ == "__main__":
    T = table(sys.argv[1]); R = {w[0]: w for w in (l.rstrip("\r\n").split("\t") for l in open(sys.argv[2], encoding="utf8") if l.strip() and l[0] != "#")}; bad = 0; free = []
    if not R: raise SystemExit("reserved: an empty list")
    for k, w in R.items():
        e, u = check(T, w)
        if e: print(f"reserved: {k}: REFUSED: {e}"); bad = 1
        elif u == "no barred part": free.append(k)
        else: print(f"reserved: {k}: {u}: ok")
    n = 0
    for f in glob.glob(sys.argv[3] + "/*/dry.tsv") if len(sys.argv) > 3 else []:
        for l in open(f):
            q = l.split("\t"); w = R[q[1]]; s = (re.findall(r"20\d{12}", w[7]) or [None])[0]; first = T[s][1] if s in T else None; n += 1
            if first is not None and reach(int(q[2]) + 128, float(w[6])) > first: print(f"reserved: {q[1]}: REFUSED: a crop drawn at z {q[2]}"); bad = 1
    print(f"reserved: {len(R)} items, {len(free)} on scans without a barred part{f', {n} drawn crops' if n else ''}: {'FAILED' if bad else 'ok'}"); sys.exit(bad)
