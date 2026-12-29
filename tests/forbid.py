"""tests/forbid.py: data/forbidden.tsv is what tools/forbid.py makes of its sources today; a missing, cut or foreign file ends a program; bars, boxes, whole scrolls, unknown scans. Then tools/wind/check.py asks the stream itself"""
import os, subprocess, sys, tempfile
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, H + "/tools"); import forbid
def dies(f):
    try: forbid.load(f)
    except SystemExit: return True
G = open(H + "/data/forbidden.tsv", "rb").read(); T = forbid.load(H + "/data/forbidden.tsv")
with tempfile.TemporaryDirectory() as d:
    f = d + "/f.tsv"; subprocess.run([sys.executable, H + "/tools/forbid.py", "make"], env=os.environ | {"FORBIDDEN": f}, check=True, stdout=subprocess.DEVNULL); assert open(f, "rb").read() == G, "data/forbidden.tsv is old: python tools/forbid.py make"
    L = G.decode().splitlines(True); assert dies(d + "/none")
    for x in (L[:-1], L[:-5] + L[-1:], L[:9] + ["wind\tPHercX\t2099\n"] + L[9:], [l.replace("wind", "wnid") for l in L], []): open(f, "w", encoding="utf8").write("".join(x)); assert dies(f)
ask = lambda use, s, v, lo, n=100: T.ask(use, s, v, lo, [x + n for x in lo])
assert ask("ink", "PHerc0358", "20250821151737", (9728, 0, 0)) is None and ask("ink", "PHerc0358", "20250821151737", (9730, 0, 0)) and ask("ink", "PHerc0358", "20250821151737", (9000, 0, 0), 300) is None and T.ask("ink", "PHerc0358", "20250821151737", (9000, 0, 0), (9300, 9, 9), 600)
assert ask("wind", "PHerc0139", "20250728140407", (4400, 2100, 2700)) and ask("ink", "PHerc0139", "20250728140407", (4400, 2100, 2700)) is None and ask("wind", "PHerc0139", "20250728140407", (4352, 2048, 2688 - 420)) and ask("wind", "PHerc0139", "20250728140407", (4352, 2048, 2688 - 421)) is None   # 3 mm are 320.4 voxels
assert all(ask(u, "PHerc0500P2", v, (0, 0, 0)) for u in ("wind", "v3", "paint", "look", "run") for v in ("20250820143440", "20250526151718", "20990101000000")) and ask("wind", "PHerc0139", "20990101000000", (0, 0, 0)) and ask("wind", "PHerc0139", "20250820143440", (0, 0, 0))
assert T.scroll("look", "PHerc1451") and all(T.scroll(u, "PHerc" + s) for s in "0125 0175B 0257 0268 0483A 0490A 0490B 0813 1203 0846A".split() for u in ("wind", "v3", "look")) and all(T.scroll("look", s) and T.scroll("v3", s) is None and T.scroll("wind", s) is None for s in ("PHerc0191", "PHerc0211", "PHerc0358"))
assert all(ask(u, "PHerc0211", "20250821151803", (2600, 3600, 5200)) and ask(u, "PHerc0211", "20250821151803", (19000, 4000, 4000)) for u in ("wind", "v3")) and forbid.both().T[1].box.get("20261223201402")   # its judge's box, its reserved third, and the ink nets' columns there
assert all(T.scroll(u, "PHerc" + s) is None for s in "0175A 0483B 0800 0826 0846B 1545".split() for u in ("wind", "v3", "look"))   # released on 27 December 2026, but not their judge's boxes and not the reserved third:
assert all(ask(u, "PHerc0826", "20250821151701", (8000, 4600, 4700)) is None and ask(u, "PHerc0826", "20250821151701", (2700, 4700, 4800)) and ask(u, "PHerc0826", "20250821151701", (11281, 4600, 4700)) for u in ("wind", "v3"))
J2 = [l.split("\t") for l in open(H + "/data/judge2.tsv", encoding="utf8").read().splitlines() if l[0] != "#"][1:]; assert len(J2) == 216 and len({r[0] for r in J2}) == 9 and all(ask(u, "PHerc1218", v, (3000, 3000, 3000)) for u in ("wind", "v3", "paint", "look", "judge2") for v in ("20250521120456", "20261223210333"))   # the second judge's boxes: closed for windings, v3, painter and looks, 3 mm round them; open for the judge itself and for ink
for r in J2:
    s, v, z = r[0], r[1].split("-")[0], [int(x) for x in r[4:7]]; near = [z[0] + 100, z[1] + 100, z[2] + 256 + 2990 / float(r[3])]
    assert all(ask(u, s, v, [x + 78 for x in z]) and ("judge" in T.ask(u, s, v, z, [x + 256 for x in z])) for u in ("wind", "v3", "paint", "look")) and "judge" not in (T.ask("ink", s, v, z, [x + 256 for x in z]) or "") and ask("wind", s, v, near) and ask("paint", s, v, near) and T.ask("judge2", s, v, z, [x + 256 for x in z]) is None
assert ask("judge2", "PHerc0139", "20261223220525", (3000, 3000, 3000)) and ask("judge2", "PHerc0332", "20251211183505", (3000, 3000, 3000)) and ask("judge2", "PHerc1218", "20261223210333", (15400, 3000, 3000)) and ask("judge2", "PHerc1218", "20250521120456", (4400, 4100, 1700)) and ask("judge2", "PHerc1218", "20250521120456", (4400, 4100, 2048 + 340))
t = "um 2.4\nn 640 640 640\ncell 4\nreal PHerc0139/20250728140407-9.362um ash level 0\nat 4352 2048 2688\nstep 0.25636\n"; s, v, a, b = forbid.place(t); assert (s, v) == ("PHerc0139", "20250728140407") and abs(b[0] - 4352 - 640 * .25636) < 1e-6 and T.ask("wind", s, v, a, b)
assert forbid.place(t.replace("level 0", "level 2").replace("step 0.25636\n", ""))[2][0] == 4 * 4352 and forbid.place("n 8 8 8\nscroll synth-any-1\n") is None
# fibre: open on the judge's nine scrolls below their bars, where wind is closed; closed on every bar, on PHerc1218, on what the fibre nets are judged on, and on the judges' own boxes
assert all(T.scroll("fibre", "PHerc" + s) is None for s in "0125 0175B 0257 0268 0483A 0490A 0490B 0813 1203".split()) and all(T.scroll("fibre", "PHerc" + s) for s in "0332 1218 1451 0306B 0343 0500P2".split())
assert ask("fibre", "PHerc0813", "20250821151723", (8000, 4600, 4700)) is None and ask("wind", "PHerc0813", "20250821151723", (8000, 4600, 4700)) and "reserved" in ask("fibre", "PHerc0813", "20250821151723", (30000, 4600, 4700)) and "judge" in ask("fibre", "PHerc0813", "20250821151723", (3100, 4700, 4200))
assert all(ask(u, "PHerc1218", v, (3000, 3000, 3000)) for u in ("fibre", "wind") for v in ("20250521120456", "20261223210333")) and ask("fibre", J2[0][0], J2[0][1].split("-")[0], [int(x) + 78 for x in J2[0][4:7]])
with tempfile.TemporaryDirectory() as d:   # a list: one box of a strip on PHerc0813 and it is refused, whoever made the labels; without it, it passes
    for s, v in (("PHerc0813", "20250821151723"), ("PHerc0826", "20250821151701")): os.mkdir(f"{d}/{s}"); open(f"{d}/{s}/box.txt", "w").write(f"um 9.362\nn 232 232 232\nreal {s}/{v}-9.362um.zarr level 0\nat 8000 4600 4700\nstep 1\nplace strip w012\n")
    for use, L, c in (("wind", "PHerc0826 PHerc0813", 1), ("wind", "PHerc0826", 0), ("fibre", "PHerc0826 PHerc0813", 0)):
        open(d + "/l", "w").write("".join(f"{d}/{s}\n" for s in L.split())); r = subprocess.run([sys.executable, H + "/tools/forbid.py", "boxes", use, d + "/l"], stdout=subprocess.PIPE, text=True); assert r.returncode == c and ("PHerc0813" in r.stdout) == bool(c), r.stdout
if subprocess.run([sys.executable, H + "/tools/wind/check.py"], stdout=subprocess.PIPE).returncode: sys.exit("tools/wind/check.py: forbidden ground is let through")
print("ok")
