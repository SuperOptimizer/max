"""slabfetch.py OUT SHARDZ...: the ufsm fit field's planes sp, t0 .. t5 of PHercParis3 (512^3 shards of its half-resolution grid) as a local zarr. Public files, for comparison only: never input to a solve."""
import sys, os, urllib.request as U, urllib.error, concurrent.futures as C
F = os.environ.get("FIT", "https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHercParis3/representations/predictions/fit-fields/20260427095331-fitfields-20261016-ufsm-prod96-h2.zarr/")
def get(p):
    for k in range(5):
        try: return U.urlopen(F + p, timeout=90).read()
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
        except OSError: pass
    raise SystemExit("cannot read " + p)
def one(p):
    if os.path.exists(os.path.join(sys.argv[1], p)): return 0
    b = get(p); q = os.path.join(sys.argv[1], p)
    if b is None: return 0
    os.makedirs(os.path.dirname(q), exist_ok=True); open(q, "wb").write(b); return len(b)
J = [f"{a}/{x}" for a in os.environ.get("PLANES", "sp t0 t1 t2 t3 t4 t5").split() for x in ["zarr.json"] + [f"c/{z}/{y}/{x}" for z in sys.argv[2:] for y in range(11) for x in range(11)]]
with C.ThreadPoolExecutor(16) as p: n = list(p.map(one, J))
print("files", sum(k > 0 for k in n), "of", len(J), "GB", round(sum(n) / 1e9, 3))
