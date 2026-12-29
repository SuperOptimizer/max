"""shards.py OUT PLACES.json ...: the scan's pieces (1024^3 shards) all places need, each fetched once into OUT, WORK (24) at a time, in the places' order; OUT/ready-NAME once a place has all of its own. Places already done are left out (SKIP=/root/lock/: those begun too)"""
import sys, os, json, threading; from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")); import ctget
OUT = sys.argv[1]; P = [p for f in sys.argv[2:] for p in json.load(open(f)) if not any(os.path.exists(a + p["name"]) for a in ("/root/done-", *os.environ.get("SKIP", "").split()))]; need, who, seen = {}, {}, []; mu = threading.Lock(); got = [0, 0]
for p in P:
    s, v = p["vct"].split("/"); d = f"{OUT}/{v}/0"; u = f"{ctget.S}{s}/volumes/{v}/0"
    if d not in seen: seen.append(d); ctget.fetch(OUT, p["vct"], 5, "all"); ctget.fetch(OUT, p["vct"], 0, [])
    o = [a - 16 for a in p["origin"]]; e = [a + n + 32 for a, n in zip(o, p["size"])]; need[p["name"]] = {(d, u, f"c/{z}/{y}/{x}") for z in range(max(o[0], 0) // 1024, (e[0] - 1) // 1024 + 1) for y in range(o[1] // 1024, (e[1] - 1) // 1024 + 1) for x in range(o[2] // 1024, (e[2] - 1) // 1024 + 1)}
    for k in need[p["name"]]: who.setdefault(k, []).append(p["name"])
def one(k):
    d, u, c = k
    if not os.path.exists(f"{d}/{c}"):
        b = ctget.get(f"{u}/{c}")
        if b is not None: os.makedirs(os.path.dirname(f"{d}/{c}"), exist_ok=True); open(f"{d}/{c}.part", "wb").write(b); os.replace(f"{d}/{c}.part", f"{d}/{c}"); got[1] += len(b)
    with mu:
        if not os.path.exists(f"{d}/{c}"): open(d + "/absent.txt", "a").write(c + "\n")
        got[0] += 1
        for n in who[k]:
            need[n].discard(k)
            if not need[n]: open(f"{OUT}/ready-{n}", "w").close()
with ThreadPoolExecutor(int(os.environ.get("WORK", 24))) as e: list(e.map(one, list(who)))
print(len(P), "places,", got[0], "shards,", round(got[1] / 1e9, 1), "GB", flush=True)
