"""the way from Paris 4's 78 keV scan (20260411134726, level 0 voxels, z y x) to its two other scans and back: S["137"], S["1.129"]: (to, from, shape at level 0, um, name). 137 keV: both fitted to the old scan of 2023 (only the numbers of that fit are used, never that scan)"""
import os,sys,numpy as np; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H+"/../max/tools"); from tps import Reg
_A,_B,_H=(Reg(f"{H}/tr/{d}/transform.json") for d in ("20260323153942-to-20230205180739-r1","20260411134726-to-20230205180739-r1","20260608103018-to-20260411134726-r2")); f=lambda p: np.asarray(p,float)[:,::-1]
S={"137":(lambda p:_A.inv(_B.fwd(f(p)))[:,::-1],lambda p:_B.inv(_A.fwd(f(p)))[:,::-1],(6625,8431,8431),2.4,"20260323153942-2.400um-0.2m-137keV-masked"),
"1.129":(lambda p:_H.inv(f(p))[:,::-1],lambda p:_H.fwd(f(p))[:,::-1],(59969,36006,32354),1.129,"20260608103018-1.129um-0.2m-78keV-masked")}
