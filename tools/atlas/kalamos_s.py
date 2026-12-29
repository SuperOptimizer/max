"""kalamos_s.py READERV3.pth KALAMOS_S.safetensors OUT.pth: KALAMOS S (AndreasHad04, MIT; two nets of Reader V3's build) under the names nwc's ink9um loader reads, with V3's config (its scaling is the same: middle and spread, cut at the 1st and 99th hundredth). Refuses KALAMOS L, which is barred here. (torch, safetensors)"""
import re, sys, torch
from safetensors.torch import load_file
v3, src, out = sys.argv[1:4]
if not re.search(r"kalamos_s_[ab]\.safetensors$", src): raise SystemExit("only kalamos_s_a and kalamos_s_b")
c = torch.load(v3, map_location="cpu", weights_only=True); m = c["model"]; a = load_file(src); used = set(); E, D = "network.shared_encoder.", "network.shared_decoder."
def name(k):
    """the tensor of theirs that stands for ours"""
    if r := re.fullmatch(r"depth_fusion\.features\.(\d)\.(\w+)", k): return f"entry.{r[1]}.{r[2]}"
    if r := re.fullmatch(r"depth_fusion\.attention_logits\.(\w+)", k): return f"depth.{r[1]}"
    k = re.sub(r"all_modules\.0\.", "conv.", re.sub(r"all_modules\.1\.", "norm.", k)); q = lambda t: 0 if t == "conv" else 1
    if r := re.fullmatch(re.escape(E) + r"stem\.convs\.0\.(conv|norm)\.(\w+)", k): return f"stem.{q(r[1])}.{r[2]}"
    if r := re.fullmatch(re.escape(E) + r"stages\.(\d)\.blocks\.(\d)\.conv([12])\.(conv|norm)\.(\w+)", k): return f"enc.{r[1]}.{r[2]}.body.{int(r[3]) - 1}.{q(r[4])}.{r[5]}"
    if r := re.fullmatch(re.escape(E) + r"stages\.(\d)\.blocks\.(\d)\.skip\.\d+\.(conv|norm)\.(\w+)", k): s = max(int(x.split(".")[4]) for x in a if x.startswith(f"enc.{r[1]}.{r[2]}.skip.")); return f"enc.{r[1]}.{r[2]}.skip.{s - 1 + q(r[3])}.{r[4]}"
    if r := re.fullmatch(re.escape(D) + r"transpconvs\.(\d)\.(\w+)", k): return f"up.{r[1]}.{r[2]}"
    if r := re.fullmatch(re.escape(D) + r"stages\.(\d)\.convs\.0\.(conv|norm)\.(\w+)", k): return f"dec.{r[1]}.{q(r[2])}.{r[3]}"
    if r := re.fullmatch(r"network\.task_(?:heads|decoders)\.ink\.(?:.*\.)?(weight|bias)", k): return f"head.{r[1]}"
    if r := re.fullmatch(re.escape(E) + r"(.*)", k): return None
n = {}
for k, v in m.items():
    t = name(k)
    if t is None or t not in a: raise SystemExit(f"no tensor of theirs for {k} {tuple(v.shape)} ({t})")
    if a[t].shape != v.shape: raise SystemExit(f"{k} {tuple(v.shape)} is not {t} {tuple(a[t].shape)}")
    n[k] = a[t].clone(); used.add(t)
if left := set(a) - used: raise SystemExit("left over: " + " ".join(sorted(left)))
c["model"] = type(m)(n); c["config"]["description"] = "KALAMOS S, " + src.replace("\\", "/").split("/")[-1]; torch.save(c, out); print(len(n), "tensors from", len(used))
