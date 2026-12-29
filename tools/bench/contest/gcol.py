"""gcol.py SCROLL UM STEP: trusted and likely, then bridged cm2 of the uncut strip in every STEP columns: where to cut it"""
import numpy as np, sys
S,um,st=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); O=f"/root/{S}/lay/s"; h,w=map(int,open(O+".txt").read().split()[:2]); e=".g.u8" 
g=np.memmap(O+e,"u1","r",shape=(h,w)); mm=8*um*1e-3; a=mm*mm/100; print(h,w)
for x in range(0,w,st):
    G=np.asarray(g[:,x:x+st]); n=float((G>=2).sum())*a; b=float((G==1).sum())*a
    if n>.3: print(x, round(x*mm/1000,2),"m", round(n,1), round(b,1), end="; ")
