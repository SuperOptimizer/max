"""offers.py GPU HOURS GB_DOWN DISK_GB [GB_UP] [RAM_GB] [CORES]: vast.ai offers by what the whole job costs, not by the hour.
Total = (hours + hours to fetch) x (card + disk) + GB down x its price + GB up x its price. The key is read where rentset.py says and never printed.
Example: offers.py "RTX 5090" 24 800 300"""
import json, os, sys, urllib.request; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import rentset
if len(sys.argv) < 5: sys.exit(__doc__)
gpu = sys.argv[1]; h, gb, disk = map(float, sys.argv[2:5]); up, ram, cores = [float(x) for x in (sys.argv[5:] + ["0", "32", "8"][len(sys.argv) - 5:])[:3]]
q = {"gpu_name": {"in": [gpu]}, "num_gpus": {"eq": 1}, "rentable": {"eq": True}, "rented": {"eq": False}, "type": "on-demand", "disk_space": {"gte": disk},
     "cpu_ram": {"gte": ram * 1000}, "cpu_cores_effective": {"gte": cores}, "reliability2": {"gte": .98}, "duration": {"gte": h * 3600 * 1.2}, "allocated_storage": disk,
     "order": [["dph_total", "asc"]], "limit": 200}
r = urllib.request.Request("https://console.vast.ai/api/v0/bundles/", method="POST", data=json.dumps(q).encode(),
                           headers={"Authorization": "Bearer " + rentset.key("vast_key"), "Content-Type": "application/json", "Accept": "application/json"})
L = []
for o in json.load(urllib.request.urlopen(r, timeout=60))["offers"]:
    d, u = o.get("inet_down_cost") or 0, o.get("inet_up_cost") or 0
    load = gb * 8000 / max(o["inet_down"], 1) / 3600  # hours to fetch at the line's own figure
    if o["cpu_ram"] / 1000 * (o.get("gpu_frac") or 1) < ram: continue  # the share of the host's memory that comes with the card
    L.append(((h + load) * o["dph_total"] + gb * d + up * u, o, d, u, load))
L.sort(key=lambda x: x[0]); print(f"{gpu}: {h:g} h, {gb:g} GB down, {up:g} GB up, {disk:g} GB of disk; {len(L)} offers, the cheapest job first")
print("offer      job $   $/h   traffic $  $/GB down  hours to fetch  cores  RAM  disk free  reliable  place")
for t, o, d, u, load in L[:12]:
    print(f"{o['id']:<9} {t:6.2f}  {o['dph_total']:.3f}  {gb * d + up * u:8.2f}   {d:.4f}   {load:8.1f}      {o.get('cpu_cores_effective') or 0:4.0f}  {o['cpu_ram'] / 1000 * (o.get('gpu_frac') or 1):4.0f}  {o['disk_space']:6.0f}      {o['reliability2']:.3f}    {o.get('geolocation')}")
if L:
    c = min(L, key=lambda x: x[1]["dph_total"]); print(f"cheapest by the hour: {c[1]['id']} at ${c[1]['dph_total']:.3f}/h, the job ${c[0]:.2f}")
