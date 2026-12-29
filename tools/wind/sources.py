"""sources.py: the unwraps the winding net learns from (docs/unroll.md), the scans they lie on, and the ground that no box may touch.
A source: scan (the bucket's folder), pack (ash: our volcomp copy, about 15 MB a place of 1024^3 at 2.4 um but q 8; s3: the bucket's packed copy, voxel for voxel the plain scan, up to 260 MB; stream.py --pack s3 takes it for the fine scans), level and um there, seg (which segments), mesh (which of a segment's meshes: the
scan it is written on; the meshes' voxels are the scan's level 0), axis (umb: a file of points with its scale to level 0; else the inner turns' middle), share of the places drawn, trust (how far the surfaces are to be trusted, 0 .. 1), off (where the
sheet's middle lies from the surface, voxels of the box, measured: --measure). A scan with `via` is a new reconstruction (vctomo) of the one the surfaces lie on (old): tools/wind/shift.py measures the way from one to the other. Sources of one mesh set may read several scans of it (scans: a list, drawn by chance)."""
P4 = "PHercParis4/representations/spiral/20260411134726-spiral-dataset-20261019084150/"
P3 = "https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHercParis3/segments/max-unroll-20261226/"   # our own; only trusted ground (grade 3): with the likely ground its numbering failed the gate
V = lambda scan, um, pack="s3", level=0, w=1., **k: dict(scan=scan, um=um, pack=pack, level=level, w=w) | k
SRC = {
    "p4": dict(scroll="PHercParis4", seg=r"/202607011831\d\d-w\d+-\d+/", mesh="on-20260411134726-2.4um.tifxyz", umb=(P4 + "umbilicus.json", 4), share=.22, trust=1, um0=2.4, turns=(-99, 15), beyond=.5,   # further out .03 to .07 of the points of checked patches lie on another turn than the rest of their patch (docs/unroll.md)
               scans=[V("20260411134726-2.400um-0.2m-78keV-masked", 2.4, "ash", w=.55), V("20260411134726-2.400um-0.2m-78keV-masked", 9.6, "ash", 2, w=.45)]),
    "s1667": dict(scroll="PHerc1667", seg=r"/20260612121456-w011", mesh="on-20251217075048-2.399um.tifxyz", umb=None, share=.15, trust=1, um0=2.399,
                  scans=[V("20251217075048-2.399um-0.2m-78keV-masked", 2.399, "ash", w=.55), V("20251217075048-2.399um-0.2m-78keV-masked", 9.596, "ash", 2, w=.45)]),
    "s0139": dict(scroll="PHerc0139", seg=r"-w0\d\d_", mesh="on-20260102150214-2.399um.tifxyz", umb=("PHerc0139/representations/umbilicus/20260102150214-umbilicus-20260826112529.json", 1), share=.11, trust=1, um0=2.399,
                  scans=[V("20260102150214-2.399um-0.2m-78keV-masked", 2.399, "ash", w=.55)]),
    "s0139c": dict(scroll="PHerc0139", seg=r"-w0\d\d_", mesh="on-20250728140407-9.362um.tifxyz", umb=None, share=.14, trust=1, um0=9.362,
                   old=[V("20250728140407-9.362um-1.2m-113keV-masked", 9.362, "ash")], scans=[V("20261223220525-9.362um-1.2m-113keV-vctomo-pag1000-masked", 9.362, "ash", via="20250728140407")]),
    "s0172": dict(scroll="PHerc0172", seg=r"-w0\d\d_", mesh="on-20261206143101-7.91um.tifxyz", umb=None, share=.15, trust=1, um0=7.91, scans=[V("20261206143101-7.910um-53keV-vctomo-pag80-masked", 7.91, "ash")]),
    "s0814": dict(scroll="PHerc0814", seg=r"auto_grown", mesh="on-20260309142202-2.399um.tifxyz", umb=None, share=.04, trust=.8, um0=2.399,
                  scans=[V("20260309142202-2.399um-0.2m-78keV-masked", 2.399, "ash", w=.55)]),
    "s0814c": dict(scroll="PHerc0814", seg=r"auto_grown", mesh="on-20250804134230-9.362um.tifxyz", umb=None, share=.04, trust=.8, um0=9.362,
                   old=[V("20250804134230-9.362um-1.2m-113keV-masked", 9.362, "ash")], scans=[V("20261223201937-9.362um-1.2m-113keV-vctomo-pag1000-masked", 9.362, "ash", via="20250804134230")]),
    "p3": dict(scroll="PHercParis3", strips=[P3 + f"strip-{i:03d}.tar.zst" for i in range(43)], grades={3: 1}, umb=None, share=0, trust=1, um0=2.4,   # share 0 since 27 December: its bands are numbered wrongly against each other across faces of 512-voxel cubes (faces.py). Not before a recount
               scans=[V("20260427095331-2.400um-0.2m-78keV-masked", 2.4, "ash", w=.55), V("20260427095331-2.400um-0.2m-78keV-masked", 9.6, "ash", 2, w=.45)]),
    "s0358": dict(scroll="PHerc0358", strips=["/data/p358/s.xyz.f4"], grades={3: 1}, umb=None, share=.12, trust=1, um0=9.362,   # retired, s0358v below takes its place: do not fetch it again. Our strip of the lower part, was pkg/p358-strip-vctomo in the private store; a scroll the judge asks about too: its score stands apart
                  scans=[V("20261223203033-9.362um-1.2m-113keV-vctomo-pag1000-masked", 9.362, "ash")]),
    "s0191": dict(scroll="PHerc0191", strips=["/data/p191/s.xyz.f4"], grades={3: 1}, umb=None, share=.1, trust=1, um0=9.362,   # slab -12 alone, .58 cm high, 408 cm2 trusted (contest/keep/0191-slab-12; the innermost 720 and outermost 3,600 columns blanked); badly crumpled; one of the judge's scrolls
                  scans=[V("20261223220531-9.362um-1.2m-113keV-vctomo-pag1000-masked", 9.362, "ash")]),
    # our three strips of 27 December, counts held at the cubes' faces (private store, contest/keep/0211-lower, 1447-lower and, for PHerc0358, 0358vct-lower; 0358-lower is its older scan's strip, not this one: README.txt says how, gate.txt); wrong steps of 3.6 mm by the fibres: 0211 .000 trusted, .004 likely; 1447 .000, .000; 0358 .000, .028, so its likely ground counts half
    "s0211": dict(scroll="PHerc0211", strips=["/data/p211/s.xyz.f4"], grades={3: 1, 2: 1}, umb=None, share=.1, trust=1, um0=9.362,   # columns from 71,000 on blanked: torn pieces. A scroll the judge asks about too: its score stands apart
                  scans=[V("20261223201402-9.362um-1.2m-113keV-vctomo-pag1000-masked", 9.362, "ash")]),
    "s1447": dict(scroll="PHerc1447", strips=["/data/p1447/s.xyz.f4"], grades={3: 1, 2: 1}, umb=None, share=.12, trust=1, um0=8.64,
                  scans=[V("20261223155235-8.640um-1.2m-116keV-vctomo-pag1000-masked", 8.64, "ash")]),
    "s0358v": dict(scroll="PHerc0358", strips=["/data/p358v/s.xyz.f4"], grades={3: 1, 2: .5}, umb=None, share=.12, trust=1, um0=9.362,   # in place of s0358, the same papyrus: never both
                  scans=[V("20261223203033-9.362um-1.2m-113keV-vctomo-pag1000-masked", 9.362, "ash")]),
    # four more scrolls of the bucket, for variety (27 December); none is asked about by the judge
    "s0009b": dict(scroll="PHerc0009B", seg=r"/2025", mesh="on-20250820154339-2.401um.tifxyz", umb=None, share=.07, trust=.8, um0=2.401,
                   scans=[V("20250820154339-2.401um-0.3m-77keV-masked", 2.401, "ash", w=.6), V("20250820154339-2.401um-0.3m-77keV-masked", 9.604, "ash", 2, w=.4)]),
    "s0009bc": dict(scroll="PHerc0009B", seg=r"/2025", mesh="on-20250521125136-8.64um.tifxyz", umb=None, share=.07, trust=.8, um0=8.64,
                    old=[V("20250521125136-8.640um-1.2m-116keV-masked", 8.64, "ash")], scans=[V("20261223152530-8.640um-1.2m-116keV-vctomo-pag1000-masked", 8.64, "ash", via="20250521125136")]),
    "s0343p": dict(scroll="PHerc0343P", seg=r"/2025", mesh="on-20260304131111-2.215um.tifxyz", umb=None, share=.05, trust=.8, um0=2.215, scans=[V("20260304131111-2.215um-0.4m-111keV-masked", 2.215, "ash")]),
    "s0343pc": dict(scroll="PHerc0343P", seg=r"/2025", mesh="on-20250521134555-8.64um.tifxyz", umb=None, share=.05, trust=.8, um0=8.64,
                    old=[V("20250521134555-8.640um-1.2m-116keV-masked", 8.64, "ash")], scans=[V("20261223151716-8.640um-1.2m-116keV-vctomo-pag1000-masked", 8.64, "ash", via="20250521134555")]),
    "smanbp": dict(scroll="PHercMANBp", seg=r"-w[0-5]_", mesh="intermediate/tifxyz_original", umb=None, share=.08, trust=.8, um0=2.399,
                   scans=[V("20251216152116-2.399um-0.2m-78keV-masked", 2.399, "ash", w=.6), V("20251216152116-2.399um-0.2m-78keV-masked", 9.596, "ash", 2, w=.4)]),
    "s0841": dict(scroll="PHerc0841", seg=r"/2026", mesh="on-20260319124803-2.403um.tifxyz", umb=None, share=.05, trust=.8, um0=2.403,
                  scans=[V("20260319124803-2.403um-0.2m-77keV-masked", 2.403, "ash", w=.6), V("20260319124803-2.403um-0.2m-77keV-masked", 9.612, "ash", 2, w=.4)]),
    "s0500": dict(scroll="PHerc0500P2", seg=r".", mesh="on-20250526151718-2.215um.tifxyz", umb=None, share=.03, trust=.8, um0=2.215, scans=[V("20250526151718-2.215um-0.4m-111keV-masked", 2.215, "ash")]),
}
# Retired on 27 December 2026: every published unwrap. prep.py, stream.py and gate.py refuse them; the entries stay for the scans' names and for what earlier runs learnt from.
# Why, by the grey picture alone (docs/wind.md, "The published unwraps are out"): the lines of Paris 4, PHerc0139, 0172 and 1667 are smooth and run beside or across the sheets, 20 to 29 % of the cells they call "on the sheet" lie in open air, against 7 to 9 % for our own strips
RETIRED = {"s0358": "s0358v lies on the same papyrus"} | dict.fromkeys("p4 s1667 s0139 s0139c s0172 s0814 s0814c s0009b s0009bc s0343p s0343pc smanbp s0841 s0500".split(), "a published unwrap, retired on 27 December 2026")
for k in RETIRED: SRC[k]["share"] = 0; SRC[k]["retired"] = RETIRED[k]
def allowed(names):   # before anything is fetched or drawn
    b = [f"{k}: {SRC[k]['retired']}" for k in names if SRC[k].get("retired")]
    if b: raise SystemExit("retired sources: " + "; ".join(b))
class Full(Exception): pass
def line(b=0):   # on a laptop (Windows) these programs fetch 8 MB in all, counted in out/wind-line.txt, and then refuse: a slow line, and the stream belongs on a rented machine. WINDMB=500 opens it
    import os
    if os.name != "nt": return
    f = os.path.dirname(os.path.abspath(__file__)) + "/../../out/wind-line.txt"; n = float(open(f).read()) if os.path.exists(f) else 0
    if b: open(f, "w").write(str(n + b))
    elif n + 4e6 > 1e6 * float(os.environ.get("WINDMB", 8)): raise Full(f"{n / 1e6:.0f} MB have come over the laptop's line already: run this on a rented machine")
