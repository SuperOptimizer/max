"""afvref.py NETDIR DNADIR DIR: AFV V2's own PyTorch code (NETDIR: the published model.py, plans.json, checkpoint_final.pth; DNADIR: the package dynamic_network_architectures unpacked) on DIR/ct.u8 (128^3), on the CPU: DIR/seg.f32, centre.f32, direction.f32 for `fibre ref` (src/fibre.c)"""
import sys, numpy as np
N, D, O = sys.argv[1:4]; sys.path[:0] = [N, D]
import torch
from model import load_model, normalize_ct
x = torch.from_numpy(np.fromfile(O + "/ct.u8", "u1").reshape(1, 1, 128, 128, 128).copy())
with torch.no_grad(): r = load_model(N)(normalize_ct(x))
for k in ("seg", "centre", "direction"): r[k].numpy().astype("f4").tofile(f"{O}/{k}.f32"); print(k, tuple(r[k].shape), float(r[k].abs().mean()))
