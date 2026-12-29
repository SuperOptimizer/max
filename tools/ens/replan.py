"""replan.py DIR NEW.lst [BIGF]: the rest of the long run after a new plan (big.py over more volumes, or with Paris 3's windows): NEW.lst without what the parts up to the one after the next have (DIR/now + 1), in its order, cut into parts of about 2,400 -> DIR/big-NN.lst
from there on. The old lists of those parts go to DIR/old-T/, their .ok too. BIGF: the folder of filled volumes; a window is the same whichever of the two its labels come from, and takes the filled one where it is whole (DIR/filled names the sets). Then DIR/again: bigrun.sh begins anew at the next part, with the new number of steps"""
import sys, os, glob, re, time, collections
D, NEW = sys.argv[1:3]; F = sys.argv[3] if len(sys.argv) > 3 else None; PART = 2400; rd = lambda f: [l for l in open(f).read().split("\n") if l.strip()]
now = int(open(D + "/now").read()); key = lambda l: " ".join(l.split()[:5] + [os.path.basename(l.split()[7])])
P = sorted(glob.glob(D + "/big-[0-9][0-9].lst")); keep = [p for p in P if int(p[-6:-4]) <= now + 1]; go = [p for p in P if int(p[-6:-4]) > now + 1]; used = {key(l) for p in keep for l in rd(p)}
full = set(rd(D + "/filled")) if F and os.path.exists(D + "/filled") else set(); L = [l for l in rd(NEW) if key(l) not in used]
def fill(l):
    w = l.split(); n = os.path.basename(w[7]); w[7] = f"{F}/{n}" if n[:-5] in full else w[7]; return " ".join(w)
L = [fill(l) for l in L]; n = max(1, round(len(L) / PART)); O = f"{D}/old-{int(time.time())}"; os.makedirs(O)
if now + 1 + n > 98: raise SystemExit("too many parts")
for p in go: os.replace(p, O + "/" + os.path.basename(p)); [os.replace(q, O + "/" + os.path.basename(q)) for q in (p[:-4] + ".ok", p[:-4] + ".have") if os.path.exists(q)]
for i in range(n): f = f"{D}/big-{now + 2 + i:02d}.lst"; open(f + ".t", "w").write("\n".join(L[i * PART:(i + 1) * PART if i < n - 1 else None]) + "\n"); os.replace(f + ".t", f)
open(D + "/again", "w").write("1\n"); q = collections.Counter(re.sub(r"\.zarr$", "", os.path.basename(l.split()[7])) if "/p4map/" not in l else "p4-map" for l in L)
print(f"part {now} trains; {len(used)} windows before part {now + 2} stay; {len(L)} after it in {n} parts (were {len(go)}); sets:", dict(q.most_common(40)))
