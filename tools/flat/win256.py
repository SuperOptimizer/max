"""Studio with windows of 128 and of 256 on the slab bench's layers, by the program and the settings that read the strips (nets.Board: windows whole inside each piece, the papyrus first)"""
import os, sys, time, subprocess, numpy as np
B, O = sys.argv[1:3]; J = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, J); os.environ["STUDIO_TILE"] = "128"; import nets
X, ck, EX = os.environ["INKSDK"], os.environ["W"] + "/studio.safetensors", os.environ.get("STX", "").split(); U = sorted(f[:-3] for f in os.listdir(B) if f.endswith(".vc")); T = {128: [0, 0], 256: [0, 0]}
for u in U:
    S = np.frombuffer(subprocess.run([J + "/dump17", f"{B}/{u}"], stdout=subprocess.PIPE, check=True).stdout, "u1").reshape(-1, 17, 256, 256); L = np.fromfile(f"{B}/{u}.lab", "u1").reshape(-1, 256, 256); assert len(L) == len(S)
    old = np.fromfile(f"{B}/{u}.st.map", "u1").reshape(-1, 256, 256); up = [S[:, k][L > 0].mean() for k in (4, 12)]; s = f"{u}: {len(S)} slabs, grey on the papyrus' side {up[0]:.0f}, on the other {up[1]:.0f}"
    for t in (128, 256):
        nets.TILE = str(t); R = []
        for i in range(0, len(S), 64): b = nets.Board([q for q in S[i:i + 64]], None); t0 = time.time(); o, _ = nets.board(X, ck, b, "f", extra=EX); T[t][0] += time.time() - t0; T[t][1] += len(o); R += o
        R = np.stack(R); R.tofile(f"{B}/{u}.st{t}.map"); m = np.s_[:, 64:192, 64:192]; a, c = R[m], old[m]; k = (a > 0) & (c > 0); s += f" | {t}: middle answered {(a > 0).mean():.3f}, r with the bench's old map {np.corrcoef(a[k], c[k])[0, 1]:.4f}"
    print(s, flush=True)
nets.close(); print("seconds a slab:", {t: round(v[0] / v[1], 4) for t, v in T.items()}, "(the first run of each holds the building of its program)", flush=True)
