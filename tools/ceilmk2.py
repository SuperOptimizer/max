import os
exec(open(os.path.expanduser("~/ink/ceil/mk.py")).read().split("L=S+")[0])
L=S+"val-pherc1451-strips.zarr"; C=cells(L); G=[k for k in C if k[0]*128>=13568 and k[0]*128<15000]
P=[k for k in G if k[2]*128<3840]; Q=[k for k in G if k[2]*128>=3840]
def bl(K):
    i=b=0
    for k in K:
        f=f"{L}/"+".".join(map(str,k))
        if os.path.exists(f): v=rd(f); i+=(v==255).sum(); b+=(v==1).sum()
    return len(K),i,b
print("west",bl(P),"east",bl(Q)); fold("1451y",L,"20250521151225-8.640um-1.2m-116keV-masked.zarr",8.64,P,Q)
