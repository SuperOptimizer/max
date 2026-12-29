"""endlist.py PART.lst ALL.tsv OUT.lst DIR [N 4000] [HAND .35]: a list for the end of the long run, when the rate falls: HAND of the crops with hand labels (kinds hand, p4), the others by the readers, their marks only where all three agree (agree.py; its volumes in DIR; DIR -: the volumes as they are, for first24 --sharp). Taken in the order of PART.lst, so by its shares of papyri; mixed by lot"""
import sys,os,subprocess,numpy as np
H=os.path.dirname(os.path.abspath(__file__)); src,allt,out,D=sys.argv[1:5]; N=int((sys.argv+["4000"])[5]) if len(sys.argv)>5 else 4000; F=float(sys.argv[6]) if len(sys.argv)>6 else .35
K={(t:=l.rstrip("\n").split("\t"))[4]:t[0] for l in open(allt)}; L=[l.rstrip("\n") for l in open(src)]; a=[l for l in L if K.get(l) in ("hand","p4","map")]; b=[l for l in L if K.get(l) in ("mean","rows")]; h=round(N*F); m=N-h; assert len(a)>=h,(len(a),h)
if D=="-": g=b[:m]
else: open(out+".r","w").writelines(l+"\n" for l in b[:int(m*1.25)]); subprocess.check_call([sys.executable,H+"/agree.py",out+".r",out+".a",D]); g=[l.rstrip("\n") for l in open(out+".a")]
r=np.random.default_rng(5); g=[g[i] for i in sorted(r.permutation(len(g))[:m])]; assert len(g)==m,(len(g),m)
q=a[:h]+g; q=[q[i] for i in r.permutation(len(q))]; open(out,"w").writelines(l+"\n" for l in q); [os.remove(out+x) for x in (".r",".a") if D!="-"]; print(f"ENDLIST {len(q)} crops, {h} with hand labels, {len(set(q))} different")
