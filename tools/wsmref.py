"""wsmref.py VILLA CKPT.pt CT.u8 OUT: the PyTorch reference of WSM v3 for `wsm ref` (CPU, f32): the model's own code (ScrollPrize/villa, atlas_surface/model.py AtlasV9Model, its dinovol_2)
on one raw S^3 u8 tile, ema_model loaded strictly. Only vc_reader is replaced: its Normalize("zscore", nonzero) is written out here from vc_reader/src/cpp/transforms/cpu/normalization.hpp
(the voxels that are not 0 give the mean and the population deviation, zeros stay 0). OUT: ct.u8, and x, x_norm_patchtokens, dec_feat, band, Q, phi_96, phasor_delta_96, phase (base_96 + delta) as raw f32."""
import os, shutil, sys, types
import numpy as np, torch
V, ck, ct, out = sys.argv[1:5]; os.makedirs(out, exist_ok=True)
sys.path[:0] = [V + "/vesuvius/src", V + "/dinovol"]
vc, tr = types.ModuleType("vc_reader"), types.ModuleType("vc_reader.transforms")
class Normalize:
    def __init__(s, mode, nonzero=True, masked=False, eps=1e-6): assert (mode, nonzero, masked) == ("zscore", True, False); s.eps = eps
    def batch(s, x):
        x = x.double(); y = []
        for v in x:
            p = v[v != 0]; y.append(torch.where(v != 0, (v - p.mean()) / p.std(correction=0).clamp_min(s.eps), 0.0))
        return torch.stack(y).float()
tr.Normalize = Normalize; vc.transforms = tr; sys.modules["vc_reader"] = vc; sys.modules["vc_reader.transforms"] = tr
for n in ("vesuvius", "vesuvius.neural_tracing", "vesuvius.neural_tracing.winding_models"):   # (their __init__s import what is not needed here)
    k = types.ModuleType(n); k.__path__ = [V + "/vesuvius/src/" + n.replace(".", "/")]; sys.modules[n] = k
from vesuvius.neural_tracing.winding_models.atlas_surface.model import AtlasV9Model
C = torch.load(ck, map_location="cpu", weights_only=False, mmap=True); cfg = C["cfg"]
print("step", C.get("step"), "| cfg:", {k: cfg[k] for k in cfg if any(s in k for s in ("norm", "phasor_", "attention", "decoder", "side", "width", "slim"))})
m = AtlasV9Model(init_backbone="none", pooled_phasor_grid=int(cfg.get("pooled_phasor_grid", 0)), pooled_phasor_max_turns=float(cfg.get("pooled_phasor_max_turns", .55)),
                 vit_attention_mode=cfg.get("vit_attention_mode", "full"), decoder_96_only=bool(cfg.get("decoder_96_only", False)), ct_norm=cfg.get("ct_norm", "zscore_nonzero"))
r = m.load_state_dict({k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in C["ema_model"].items()}, strict=False)
print("missing", r.missing_keys, "unexpected", r.unexpected_keys); assert not r.unexpected_keys and all(k.endswith("periods") for k in r.missing_keys)
m.eval().float(); u = np.fromfile(ct, np.uint8); S = round(len(u) ** (1 / 3)); u = u.reshape(S, S, S); K = {}
fb = m.backbone.forward_features
def bf(*a, **k): o = fb(*a, **k); K["x_norm_patchtokens"] = o["x_norm_patchtokens"]; return o
m.backbone.forward_features = bf
fd = m.decoder.forward
def df(x, *a, **k): y = fd(x, *a, **k); K["x"], K["dec_feat"] = x, y[3]; return y
m.decoder.forward = df
with torch.no_grad(): o = m(torch.from_numpy(u)[None, None])
K.update({k: o[k] for k in ("band", "Q", "phi_96", "phasor_delta_96")}); K["phase"] = o["base_96"] + o["phasor_delta_96"]
if os.path.abspath(ct) != os.path.abspath(out + "/ct.u8"): shutil.copy(ct, out + "/ct.u8")
for k, v in K.items(): v.float().numpy().astype(np.float32).tofile(f"{out}/{k}.f32"); print(k, tuple(v.shape), float(v.abs().mean()))
