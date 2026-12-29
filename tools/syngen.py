"""gen.py LIST...: scrolls for training: KIND:SEED each, made and packed into /root/syn/KIND-SEED.syn; the settings jittered by the seed. JOBS at once."""
import os, random, subprocess as sp, sys
from concurrent.futures import ThreadPoolExecutor
def cfg(kind, seed):
    r = random.Random(seed * 7919 + 13); u = r.uniform; a = []
    if kind in ("ordinary", "packed"): a = ["--press", "%.2f" % (u(.25, .6) if kind == "ordinary" else u(.75, 1.0))]
    elif kind in ("lobed", "torn", "ragged", "crumpled", "square", "stick"):
        a = ["--press", "%.2f" % u(.4, .85), "--dent", "%.3f" % u(.12, .25)]
        if r.random() < .5: a += ["--flowz", "%d" % u(500, 1500)]
        if kind != "stick": a += ["--oval", "%.2f" % u(.05, .4)]
    o = kind in ("ordinary", "lobed", "torn", "ragged", "stick", "folded", "loose")   # the open, sharp look; the others: the packed, soft one
    # the wrap's thickness: PHerc0332's is 22 voxels in the middle (tools/fibpitch.py), other scrolls' perhaps less; seeds from 4000 on (before: the recipes' 6 - 7, half of that)
    if seed >= 4000: a += ["--thick", "%.1f" % u(8, 15), "--strands", "%.2f" % (u(2.2, 3.6) if kind in ("ordinary", "lobed", "torn", "ragged", "stick", "folded", "loose") else u(1, 2.5))]
    if r.random() < .35: a += ["--blur", "%.2f" % u(.95, 1.4), "--noise", "%.1f" % u(4, 9), "--tex", "%.2f" % u(.08, .16)]      # native 9 um scans: soft
    else: a += ["--blur", "%.2f" % u(.4, .65), "--noise", "%.1f" % u(3.5, 9), "--tex", "%.2f" % u(.12, .26)]                    # level 2 of the 2.4 um scans: sharp and grainy
    if o and kind != "ragged" and r.random() < .5: a += ["--tangle", "%.1f" % u(3, 8), "--jumble", "%.2f" % u(.05, .2)]      # crinkled sheets with air between them (PHerc0814, PHerc1299)
    if not o and float(a[a.index("--tex") + 1]) > .15: a[a.index("--tex") + 1] = "%.2f" % u(.1, .15)      # (more draws bars across packed sheets, which no real scan has; seeds up to 3007 were made without this line)
    if not o: a += ["--shut", "%.2f" % u(.3, .8), "--fuse", "%.2f" % u(.3, .6)]
    if kind not in ("torn", "ragged") and r.random() < .3: a += ["--damage", "%.2f" % u(.2, .6)]
    return a
def one(ks):
    k, s = ks.split(":"); o = f"/root/syn/{k}-{s}"
    if os.path.exists(o + ".syn"): return
    a = cfg(k, int(s))
    with open(f"/root/logs/gen-{k}-{s}.log", "w") as f:
        print(" ".join(a), file=f, flush=True)
        rc = sp.call(["sh", "/root/max/tools/synscroll/make.sh", k, s, o, "--nz", os.environ.get("NZ", "256"), "-j", os.environ.get("J", "12"), *a], stdout=f, stderr=f) or sp.call(["/root/max/out/wsmtrain", "pack", o, o + ".syn"], stdout=f, stderr=f)
    if not rc:
        for n in os.listdir(o):
            if n != "meta.txt": os.remove(f"{o}/{n}")
    print(k, s, "failed" if rc else "made", *a, flush=True)
with ThreadPoolExecutor(int(os.environ.get("JOBS", "4"))) as ex: list(ex.map(one, sys.argv[1:]))
