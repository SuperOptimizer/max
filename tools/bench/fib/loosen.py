"""loosen.py SRC OUT N: the tracer's sources with its patience made N steps: a line may go N steps without signal (none at all included) and look N steps ahead where the direction is lost; nothing else is changed"""
import sys, os, shutil
S, O, N = sys.argv[1], sys.argv[2], int(sys.argv[3]); shutil.copytree(S, O); p = O + "/avf_spline_generator/core.py"; s = open(p).read()
def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (a, s.count(a)); s = s.replace(a, b)
rep("            if p_new < 52.5 or p_mid < 52.5:\n                break\n", ""); rep("            for look_d in (1.5, 2.2):", f"            for look_d in np.arange(1.5, {max(2.2, .75 * N):.2f} + 0.01, 0.7):"); rep("max_low_steps=3,", f"max_low_steps={N},", 2); open(p, "w").write(s)
p = O + "/avf_spline_generator/tracing.py"; s = open(p).read(); rep("max_low_steps=3,", f"max_low_steps={N},"); open(p, "w").write(s); print(O, "ready")
