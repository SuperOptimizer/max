"""stilljudge.py KK FIRST: still.sh's rule (its words stand there), from the readings of br-KK, br-FIRST, av8-KK and the start in long2/br, un and ann, nine. Lines "STILL .." go to the run's log
stilljudge.py pair NET OTHER ..: one net against others on the same four judges (S60: the start), choosing nothing"""
import re,sys,subprocess as S
k,f=sys.argv[1:3]; A,B,V=f"br-{f}",f"br-{k}",f"av8-{k}"; PAIR=k=="pair"; F=r"([+-][\d.]+) \+- ([\d.]+)"
def sh(*c): return S.run(c,capture_output=True,text=True).stdout
def hand(x,r):
    t=sh("python3","../handjudge.py","sum",x,r,f"../un/{x}.bin","../un/%s.bin"%("start" if r=="S60" else r),f"br/p4-{x}-{r}.txt"); print(t,end=""); g=lambda n: (lambda m: (float(m[1]),float(m[2])) if m else None)(re.search(rf"^{n} .*A less B {F}",t,re.M)); a,b,p=g("0306B"),g("0343"),g("Paris4")
    return ((a[0]+b[0])/2,(a[1]**2+b[1]**2)**.5/2) if a and b else None,p
def clean(x,r):
    n=lambda s: s.replace("-","") if s!="S60" else "start"; t=sh("python3","../cleanlook.py","../ann","../nine",n(r),n(x)); print(t,end=""); g=lambda j: (lambda m: (float(m[1]),float(m[2])) if m else None)(re.search(rf"^CLEAN {j} {n(x)} [\d.]+ less {n(r)} {F}",t,re.M)); return g("lettersF"),g("nineF")
def all4(x,r):
    print(f"== {x} less {r}"); l,n=clean(x,r); h,p=hand(x,r); D={"letters":l,"nine places":n,"hand pair":h,"Paris 4":p}; q=[v for v in D.values() if v]; m=(sum(v[0] for v in q)/len(q),sum(v[1]**2 for v in q)**.5/len(q)) if q else None
    return D,m,", ".join("%s %s"%(j,"%+.3f +- %.3f"%v if v else "not read") for j,v in D.items())+(", mean %+.4f +- %.4f"%m if m else "")
if PAIR:
    for r in sys.argv[3:]: print(f"PAIR {f} less {'the start' if r=='S60' else r}: {all4(f,r)[2]}")
    sys.exit()
D,m,t=all4(B,A); up=[j for j,v in D.items() if v and v[0]>0 and v[0]>=2*v[1]]; dn=[j for j,v in D.items() if v and v[0]<=-2*v[1] and v[0]<0]; no=[j for j,v in D.items() if not v]
w="look at it by hand, the run goes on ("+", ".join(no)+" not read)" if no else "go on" if m[0]>0 and m[0]>=2*m[1] or up and not dn else "WAIT with the save: nothing gained since 75,000"
print(f"STILL {B} less {A}: {t}: {w}")
for x,r in ((V,B),(B,"S60"),(V,"S60")): print(f"STILL (beside it) {x} less {'the start' if r=='S60' else r}: {all4(x,r)[2]}")
