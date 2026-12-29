"""labelnets.py LIST.. | --vol VOLUME.. | --test: which nets gave the labels a run is to learn from? Every label volume must name its nets, and all of them must be allowed (data/ink-nets.tsv). Exit 1 when a volume names none, or one that is not allowed or not listed.
LIST: a trainer's crop list, `z y x d SCAN/0 - um LABELS.zarr M(12)`; a line of 8 fields has no label volume, its target is Paris 4's published map (row p4map). VOLUME: a label volume (folder .zarr, BOX.tar), a map file (.parquet, .npz) or a folder's name.
What a volume says: "nets" in its .zattrs (a map file: its "nets" and the names of its columns), and its row in data/label-nets.tsv; where both speak they must agree. A barred net's name anywhere in the path refuses it too. Volumes need not be on this disk if the table names them.
Use from Python: T = labelnets.load(); why = T.ask(path): None is allowed, else a line that says why not; T.nets(path): the names"""
import collections, json, os, re, sys, tarfile
H = os.path.dirname(os.path.abspath(__file__)); D = os.environ.get("MAX_DATA", H + "/../data")
def rows(f):
    L = [l.rstrip("\r\n").split("\t") for l in open(f, encoding="utf8") if l.strip() and l[0] != "#"]
    if len(L) < 2 or any(len(l) != len(L[0]) for l in L): raise SystemExit(f"labelnets: {f} does not read: nothing may be used")
    return [dict(zip(L[0], l)) for l in L[1:]]
sp = lambda s: [x.strip() for x in s.split(",") if x.strip()]
class Table:
    def __init__(s, d=D):
        s.N = {r["net"]: r for r in rows(d + "/ink-nets.tsv")}; s.A = {}; s.V = {r["volume"]: r for r in rows(d + "/label-nets.tsv")}
        for n, r in s.N.items():
            if r["allowed"] not in ("yes", "only", "guide", "table", "no"): raise SystemExit(f"labelnets: {n}: allowed says {r['allowed']}")
            for a in {n, *sp(r["names"])}:
                if s.A.setdefault(a.lower(), n) != n: raise SystemExit(f"labelnets: {a} is the name of two nets")
        s.bad = [(re.compile(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])"), n) for a, n in s.A.items() if s.N[n]["allowed"] == "no" and len(a) > 3]   # (short names, v5 say, stand for versions in paths)
    def key(s, p): return "p4map" if p == "p4map" else "/".join(p.replace("\\", "/").rstrip("/").split("/")[-2:])
    def own(s, p):
        """what the file says itself: (nets, scroll, kind) or None"""
        a = None; q = lambda x: x if isinstance(x, list) else re.split(r"[ ,]+", x.strip())
        if os.path.isdir(p) and os.path.exists(p + "/.zattrs"): a = json.load(open(p + "/.zattrs", encoding="utf8"))
        elif p.endswith(".tar") and os.path.isfile(p):
            with tarfile.open(p) as t: a = next((json.loads(t.extractfile(m).read()) for m in t if m.name.endswith(".zattrs")), None)
        elif p.endswith(".parquet") and os.path.isfile(p):
            import pyarrow.parquet as pq
            c = pq.read_schema(p); m = c.metadata or {}; a = dict(nets=sorted({*[x for x in q(m.get(b"nets", b"").decode()) if x], *s.cols(c.names)}))
        elif p.endswith(".npz") and os.path.isfile(p):
            import numpy as np
            with np.load(p, allow_pickle=False) as z: a = dict(nets=s.cols(z.files))
        if not a or not a.get("nets"): return None
        return [x for x in q(a["nets"]) if x], str(a.get("scan", "")), a.get("kind", "")
    def cols(s, names): return sorted({m[1] for n in names for m in [re.match(r"(v\d+|st|ks[ab]|m\d)(r|_\w+)?$", n)] if m})
    def nets(s, p):
        r, o = s.V.get(s.key(p)), s.own(p); return sorted({s.A.get(x.lower(), x) for x in [*(sp(r["gave"]) if r else []), *(o[0] if o else [])]})
    def ask(s, p):
        for q, n in s.bad:
            if q.search(p.lower()): return f"the path names {n}: {s.N[n]['why']}"
        r, o = s.V.get(s.key(p)), s.own(p); f = lambda L: {s.A.get(x.lower(), "?" + x) for x in L}
        if not r and not o: return "names no net, and data/label-nets.tsv has no row for it"
        g = f(o[0]) if o else set()
        if r and o and g != f(sp(r["gave"])): return f"says {', '.join(sorted(g))}, but the table says {r['gave']}"
        if r: g = f(sp(r["gave"]))
        if not g: return "its row names no net"
        for n in sorted(g):
            if n[0] == "?": return f"{n[1:]} is not in data/ink-nets.tsv"
            a = s.N[n]
            if a["allowed"] in ("no", "guide"): return f"{n} may not give labels: {a['why']}"
            if a["allowed"] == "table" and not r: return f"{n}: only a row of data/label-nets.tsv may say so"
            if a["allowed"] == "only" and not (r and f"{r['scroll']}={r['kind']}" in a["where"].split()): return f"{n}: only {a['where']}, by a row of data/label-nets.tsv"
        for n in sorted(f(sp(r["over"])) if r else []):
            if n[0] == "?": return f"drawn over {n[1:]}, which is not in data/ink-nets.tsv"
            if s.N[n]["allowed"] == "no": return f"drawn over {n}: {s.N[n]['why']}"
def load(d=D): return Table(d)
def lists(F):
    C = collections.Counter()
    for f in F:
        for i, l in enumerate(open(f, encoding="utf8"), 1):
            t = l.split()
            if not t or t[0][0] == "#": continue
            if len(t) == 8: C["p4map"] += 1
            elif len(t) == 20: C[re.sub(r"/\d+$", "", t[7])] += 1
            else: raise SystemExit(f"labelnets: {f}, line {i}: {len(t)} fields, not 8 or 20")
    return C
def test():
    """volumes made up here: each must be refused or taken as it should"""
    import tempfile, numpy as np
    T = load(); bad = 0
    with tempfile.TemporaryDirectory() as d:
        def vol(n, **a): p = f"{d}/{n}"; os.makedirs(p); a and json.dump(a, open(p + "/.zattrs", "w")); return p
        def npz(n, *k): np.savez(f"{d}/{n}", **{x: np.zeros(2, np.uint8) for x in k}); return f"{d}/{n}"
        S = "20261223155235-8.640um"; Q = [("three teachers", vol("a/B.zarr", scan=S, nets=["v3", "v4", "st"]), 1), ("Reader V5 alone", vol("b/B.zarr", scan=S, nets=["v5"]), 0), ("Reader V5 among the three", vol("c/B.zarr", scan=S, nets=["v3", "v4", "st", "v5"]), 0),
            ("no word", vol("d/B.zarr", scan=S), 0), ("no .zattrs", vol("e/B.zarr"), 0), ("an empty list", vol("f/B.zarr", nets=[]), 0), ("a net nobody knows", vol("g/B.zarr", nets=["v6"]), 0), ("KALAMOS S", vol("h/B.zarr", nets=["v3", "ksa"]), 0),
            ("V5's folder that says V3", vol("reader-v5-max-unroll-20261226/B.zarr", nets=["v3"]), 0), ("gambiarra by its own word", vol("i/B.zarr", nets=["gambiarra"]), 0), ("a net not recorded by its own word", vol("j/B.zarr", nets=["not-recorded"]), 0),
            ("a guide's own map", vol("k/B.zarr", nets=["v8-in"]), 0), ("says V5, the table says the three", vol("set/atlas-pherc0125.zarr", nets=["v5"]), 0), ("Paris 4's map", "p4map", 1), ("the table alone", "/root/lab/set/all-pherc0139-v4.zarr", 1),
            ("V5's map as published", npz("place.npz", "v5_core", "v5_other_order", "zyx", "where"), 0), ("the teachers' maps", npz("maps.npz", "v3", "v4", "st", "v3r", "v4r", "str"), 1), ("maps of no name", npz("m.npz", "map"), 0)]
        for n, p, ok in Q:
            y = T.ask(p); w = (y is None) == bool(ok); bad += not w; print("ok   " if w else "WRONG", n, "->", y or "allowed: " + " ".join(T.nets(p)))
        r = T.V["set/pherc1447-nader.zarr"]; T.V["x/B.zarr"] = {**r, "over": "reader-v5"}; y = T.ask("/x/B.zarr"); bad += y is None; print("ok   " if y else "WRONG", "a hand's strokes over V5's map ->", y)
        T.V["x/C.zarr"] = {**r, "gave": "gambiarra", "over": "", "scroll": "PHerc1447", "kind": "marks"}; T.V["x/D.zarr"] = {**T.V["x/C.zarr"], "scroll": "PHerc0841"}; y, z = T.ask("/x/C.zarr"), T.ask("/x/D.zarr"); bad += y is None or z is not None; print("ok   " if y and not z else "WRONG", "gambiarra's marks on PHerc1447 ->", y, "; on PHerc0841 ->", z or "allowed")
    y = [k for k in T.V if (w := T.ask(k)) and (k[0] != "x")]; bad += len(y); print(f"{len(T.V) - 3} rows of the table, not allowed: {y}"); print("LABELNETS TEST", "FAILED" if bad else "PASSED"); sys.exit(bool(bad))
def main():
    if sys.argv[1:] == ["--test"]: return test()
    if not sys.argv[1:]: raise SystemExit(__doc__)
    T = load(); a = sys.argv[1:]; C = collections.Counter(a[1:]) if a[0] == "--vol" else lists(a); bad = 0; G = collections.Counter()
    if not C: raise SystemExit("labelnets: no crop in the lists")
    for p, n in sorted(C.items()):
        if (y := T.ask(p)): bad += 1; print("REFUSED", p, f"({n} crops):", y)
        else: G[" ".join(T.nets(p))] += n
    [print("%8d crops: %s" % (n, g)) for g, n in G.most_common()]; print(f"LABELNETS {len(C)} label volumes, {bad} refused"); sys.exit(bool(bad))
if __name__ == "__main__": main()
