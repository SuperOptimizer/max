"""degaug.py MODEL.json OUT: the tables train --degrade uses, from mega's measured model of a real 9.362 um scan against the 2.4 um one
(degmodel-v1.json: intensity curve, noise level by brightness, noise spectrum): float32 curve[256], float32 sd[256], then a periodic block
of that noise, int8 [192^3], 32 a standard deviation"""
import json, sys
import numpy as np
m = json.load(open(sys.argv[1])); v = np.arange(256.); c = np.interp(v, m["curve_src"], m["curve_dst"]); sd = np.array(m["noise_sd_by_level"])
P = np.array(m["noise_psd"]); n = 192; k = np.fft.fftfreq(n); kk = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + np.fft.rfftfreq(n)[None, None] ** 2)
w = np.fft.irfftn(np.fft.rfftn(np.random.default_rng(9).standard_normal((n,) * 3)) * np.sqrt(np.interp(kk * 2 * len(P), np.arange(len(P)) + .5, P)), (n,) * 3, axes=(0, 1, 2))
with open(sys.argv[2], "wb") as f:
    f.write(c.astype("<f4").tobytes() + np.interp(c / m["level_bin"], np.arange(len(sd)), sd).astype("<f4").tobytes()); f.write(np.clip(np.rint(w / w.std() * 32), -127, 127).astype(np.int8).tobytes())
