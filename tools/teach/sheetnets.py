"""sheetnets.py LAYERS OUT NAME[,NAME...] SHEET... (FLAT=1 in the environment: not mirrored, the maps fwdm and revm left empty): V3, V4, m6 and Studio on whole sheets (sheetrender.py), with nwc's inksdk on this machine, starting nothing new after 6 minutes (exit 3: run it again; start it under the GPU's lock). Both layer orders, and the sheet as it lies
and mirrored (columns turned round, as the seven 8.139 um scans are): OUT/SHEET/NAME.npz, u8 fwd, rev, fwdm, revm [H][W], all in the sheet's own pixels (the mirrored maps are turned back); 0: not read."""
import os, subprocess, sys, tempfile, time
import numpy as np
W = os.path.expanduser("~/win"); X = W + "/nwc/out/examples/inksdk.exe"; C = os.path.abspath("dl/w"); E = dict(os.environ, NWC_MCC=W + "/mcc/mcc.exe", NWC_TUNE="0", NWC_SEARCH="0")
if os.name != "nt": X, E = "/root/nwc/build/examples/inksdk", dict(os.environ)   # the rented machine, /root/env.sh sourced
else: E["PATH"] = W + "/mcc/cuda/lib64;" + W + "/mcc/cuda/bin;" + W + "/mcc/bin;" + E["PATH"]
P = dict(v3=("ink_9um@reader-v3", "v3.pth"), v4=("ink_9um@reader-v4", "v4.pth"), m6=("ink_9um@rectina-m4", "m6.pth"), studio=("studio@softloss-20261023", "studio.safetensors")); I, O = sys.argv[1:3]
def run(n, V):
    with tempfile.TemporaryDirectory(dir="out" if os.name == "nt" else "/dev/shm") as T:
        V.tofile(T + "/v.u8"); r = subprocess.run([X, "run", P[n][0], "--ckpt", f"{C}/{P[n][1]}", "--vol", T + "/v.u8", *map(str, V.shape), "--out", T, "--dir", "b"], capture_output=True, text=True, env=E)
        if r.returncode: raise SystemExit(r.stdout[-1500:] + r.stderr[-1500:])
        ok = np.fromfile(T + "/valid.u8", np.uint8).reshape(V.shape[1:]) > 0; return [np.where(ok, np.clip(np.rint(1 + 254 * np.fromfile(f"{T}/{d}.f32", np.float32).reshape(V.shape[1:])), 1, 255), 0).astype(np.uint8) for d in ("forward", "reverse")]
T0 = time.time()
for s in sys.argv[4:]:
    if all(os.path.exists(f"{O}/{s}/{n}.npz") for n in sys.argv[3].split(",")): continue
    v = np.load(f"{I}/{s}.npy"); os.makedirs(f"{O}/{s}", exist_ok=True)
    for n in sys.argv[3].split(","):
        o = f"{O}/{s}/{n}.npz"; t = time.time()
        if os.path.exists(o): continue
        if t - T0 > 360: raise SystemExit(3)
        f, r = run(n, v); fm, rm = (np.zeros_like(f),) * 2 if os.environ.get("FLAT") else run(n, np.ascontiguousarray(v[:, :, ::-1])); q = v[8] == 0; M = [np.where(q, 0, m) for m in (f, r, fm[:, ::-1], rm[:, ::-1])]; np.savez_compressed(o, fwd=M[0], rev=M[1], fwdm=M[2], revm=M[3])
        print(s, n, "%.0f s; share over .6:" % (time.time() - t), *("%.4f" % ((m > 153).sum() / max((m > 0).sum(), 1)) for m in M), flush=True)
