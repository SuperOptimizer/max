"""views.py: stands in for bignet in judge.py (BIGNET="python|tools/wind/views.py", REAL=out/bignet, TTA=0,7,13,22,38,41): asks the net in several turned and mirrored views and gives the middle one of its answers, cell by cell, once each is brought to the first's sign and level. CORR=FILE: how well the views agree, a number a window"""
import os, shutil, subprocess, sys
import numpy as np
a = sys.argv; W = os.environ["TTA"]; r = subprocess.run([os.environ["REAL"], *a[1:], "--tta", W], capture_output=True, text=True)
if r.returncode: sys.stderr.write(r.stdout[-500:] + r.stderr[-800:]); sys.exit(r.returncode)
T = a[7]; h = int(a[a.index("--tile") + 1]) // 2; U = [T if int(x) == 0 else f"{T}/t{int(x):02d}" for x in W.split(",")]; B = []
for f in sorted(f for f in os.listdir(T) if f.endswith(".bin")):
    q = [np.fromfile(f"{u}/{f}", "u1") for u in U]; t = np.stack([x[:2 * h ** 3].view("<i2").astype("f4") / 2048. for x in q]); b = np.mean([x[2 * h ** 3:3 * h ** 3] for x in q], 0); t -= t.mean(1, keepdims=True); t *= np.sign((t * t[0]).sum(1))[:, None]; B += [np.mean([np.corrcoef(t[0], x)[0, 1] for x in t[1:]])]
    open(f"{T}/{f}", "wb").write(np.clip(np.round(np.median(t, 0) * 2048), -32767, 32767).astype("<i2").tobytes() + b.round().astype("u1").tobytes() + q[0][3 * h ** 3:].tobytes())
for u in U[1:]: shutil.rmtree(u)
"CORR" in os.environ and open(os.environ["CORR"], "a").write(" ".join(f"{x:.3f}" for x in B) + "\n")
