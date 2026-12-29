"""the team's registrations (transforms/*/fit/transform.json, thin-plate-spline schema 1.3): points xyz, moving -> fixed, and back"""
import json, numpy as np
class Reg:
    def __init__(s, f):
        t = json.load(open(f)); s.M = np.array(t["transformation_matrix"], float)[:3]; s.d = t.get("deformation"); s.fx = np.array(t["fixed_landmarks"], float); s.mv = np.array(t["moving_landmarks"], float)
    @staticmethod
    def disp(d, x, first):
        c = np.array(d["centre"]); S = d["scale"]; q = (x - c) / S; k = (np.array(d["control_points"]) - c) / S; W = np.array(d["weights"]); A = np.array(d["affine"]); o = np.empty_like(q)
        for i in range(0, len(q), 4096):
            p = q[i:i + 4096]; r = -np.sqrt(((p[:, None] - k[None]) ** 2).sum(2)); one = np.ones((len(p), 1)); o[i:i + 4096] = r @ W + np.hstack([one, p] if first else [p, one]) @ A
        return o
    def fwd(s, x, first=True): return x @ s.M[:, :3].T + s.M[:, 3] + (s.disp(s.d, x, first) if s.d else 0)
    def aff_inv(s, y): return (y - s.M[:, 3]) @ np.linalg.inv(s.M[:, :3]).T
    def inv(s, y, first=True): return s.aff_inv(y) + (s.disp(s.d["inverse"], y, first) if s.d else 0)
if __name__ == "__main__":
    for n in ("0841", "0139", "0814", "0009B", "0500P2", "0343P"):
        r = Reg(f"reg/{n}-transform.json"); rms = lambda e: np.sqrt((e ** 2).sum(1).mean())
        print(n, *["fwd %s %.3f" % (f, rms(r.fwd(r.mv, f) - r.fx)) for f in (True, False)], "affine alone %.3f" % rms(r.mv @ r.M[:, :3].T + r.M[:, 3] - r.fx), *["inv %s %.3f" % (f, rms(r.inv(r.fx, f) - r.mv)) for f in (True, False)], "round trip %.4f" % np.abs(r.fwd(r.inv(r.fx)) - r.fx).max())
